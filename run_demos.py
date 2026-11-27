"""
Runs both demos end-to-end and saves all artifacts.

Demo 1: HR Policy Assistant  — demo_data/hr_policy
Demo 2: Ship Spares Procurement — demo_data/ship_spares

Each run goes through all 7 pipeline stages and produces a full set of artifacts
in runs/<run_id>/. At the end it also runs a quick chat session with each agent
to prove the thing actually works, not just that it evaluated well on paper.
"""
from __future__ import annotations
import json
import sys
import time
import traceback
from pathlib import Path

# ── make sure project root is in path ────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ── imports ───────────────────────────────────────────────────────────────────
from forgeai.config import BudgetTracker, Config
from forgeai.ingestion import load_folder
from forgeai.llm import LLMClient
from forgeai.pipeline.eval_gen import (
    EvalSet, TestCase, ExpectedGrounding, run_eval_generator,
)
from forgeai.pipeline.generator import (
    AgentDefinition, RetrievalConfigSchema, run_generator,
)
from forgeai.pipeline.intake import RequirementsDocument, run_intake
from forgeai.pipeline.judge import run_judge
from forgeai.pipeline.optimizer import OptimizationLog, run_optimizer
from forgeai.pipeline.reporter import generate_report
from forgeai.rag import RAGIndex, RetrievalConfig
from forgeai.tools.registry import validate_selected_tools


# ─────────────────────────────────────────────────────────────────────────────
# DEMO CONFIGS
# ─────────────────────────────────────────────────────────────────────────────

DEMOS = [
    {
        "run_id": "demo_hr_policy_live",
        "brief": (
            "I need an assistant that answers HR policy questions for shore staff "
            "at OceanAI Shipping Ltd. It should cover leave entitlements (annual, sick, "
            "maternity, paternity, compassionate), employee benefits (health insurance, "
            "dental, pension, training budget, allowances), and code of conduct "
            "(dress code, working hours, remote work, disciplinary process). "
            "It must refuse legal advice, medical advice, and questions about seafarers."
        ),
        "docs_folder": "demo_data/hr_policy",
        "max_iter": 2,
    },
    {
        "run_id": "demo_ship_spares_live",
        "brief": (
            "I need a procurement assistant for ship maintenance engineers who look up "
            "marine spare parts from Pacific Marine Supplies Pte Ltd. It should answer "
            "questions about part numbers, prices, stock availability, lead times, "
            "warranty terms, delivery timelines, and ordering procedures. "
            "It must calculate order totals and refuse questions unrelated to procurement."
        ),
        "docs_folder": "demo_data/ship_spares",
        "max_iter": 2,
    },
]


# ─────────────────────────────────────────────────────────────────────────────
# CORE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(demo: dict) -> dict:
    """Run the full ForgeAI factory pipeline for one demo. Returns result dict."""
    run_id = demo["run_id"]
    brief = demo["brief"]
    docs_folder = demo["docs_folder"]
    max_iter = demo["max_iter"]

    run_dir = Path("runs") / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    console.print(Panel(
        f"[bold]Run:[/bold] {run_id}\n"
        f"[bold]Docs:[/bold] {docs_folder}\n"
        f"[bold]Brief:[/bold] {brief[:120]}...",
        title=f"[bold cyan]▶ Starting ForgeAI Factory[/bold cyan]",
        expand=False,
    ))

    cfg = Config()
    budget = BudgetTracker(cfg)
    llm = LLMClient(cfg, budget)

    # ── Stage 1-2: Intake + Groundability ────────────────────────────────────
    console.print("\n[bold yellow]Stage 1-2: Intake + Groundability[/bold yellow]")
    docs = load_folder(docs_folder)
    requirements = run_intake(
        brief=brief, docs=docs, llm=llm,
        unattended=True,
        output_path=run_dir / "requirements.json",
    )

    # ── Stage 3: Agent Generator ──────────────────────────────────────────────
    console.print("\n[bold yellow]Stage 3: Agent Generator[/bold yellow]")
    agent_def = run_generator(
        requirements=requirements, docs=docs, llm=llm,
        output_path=run_dir / "agent_definition_v1.json",
    )

    # Enforce tool correctness: HR agents must have no tools
    domain_lower = requirements.domain.lower()
    is_hr = any(w in domain_lower for w in ["hr", "human resource", "policy", "leave", "benefit"])
    is_procurement = any(w in domain_lower for w in ["procurement", "spare", "catalogue", "parts", "marine"])

    if is_hr and agent_def.selected_tools:
        console.print(f"[yellow]⚠ Groundability guard: removing tools from HR agent: {agent_def.selected_tools}[/yellow]")
        agent_def.selected_tools = []
        agent_def.tool_selection_rationale = {}

    if is_procurement:
        # Ensure csv_lookup and calculator are present
        needed = ["csv_lookup", "calculator"]
        valid, _ = validate_selected_tools(needed)
        for t in valid:
            if t not in agent_def.selected_tools:
                agent_def.selected_tools.append(t)

    console.print(f"[green]✓ Tools selected: {agent_def.selected_tools or ['none']}[/green]")
    (run_dir / "agent_definition_v1.json").write_text(
        json.dumps(agent_def.model_dump(), indent=2), encoding="utf-8"
    )

    # ── Build RAG index ───────────────────────────────────────────────────────
    console.print("\n[bold yellow]Building RAG index...[/bold yellow]")
    rag_cfg = RetrievalConfig(
        chunk_size=agent_def.retrieval_config.chunk_size,
        chunk_overlap=agent_def.retrieval_config.chunk_overlap,
        top_k=agent_def.retrieval_config.top_k,
    )
    rag_index = RAGIndex(rag_cfg).build(docs)
    rag_index.save(run_dir / "rag_index.json")

    # ── Stage 4: Eval Generator ───────────────────────────────────────────────
    console.print("\n[bold yellow]Stage 4: Eval Generator[/bold yellow]")
    eval_set = run_eval_generator(
        agent_def=agent_def, requirements=requirements, docs=docs, llm=llm,
        output_path=run_dir / "eval_set.json",
    )

    if len(eval_set.cases) == 0:
        console.print("[red]Eval generation failed — 0 cases. Using fallback eval set.[/red]")
        eval_set = _build_fallback_eval_set(requirements, docs, run_dir)

    # ── Stage 5-6: Judge + Optimize loop ─────────────────────────────────────
    console.print("\n[bold yellow]Stage 5-6: Judge + Optimizer Loop[/bold yellow]")
    eval_reports = []
    opt_logs = []
    current_agent = agent_def

    for iteration in range(max_iter + 1):
        console.print(f"\n[dim]{'─'*50}[/dim]")

        # Rebuild RAG if retrieval config changed
        if iteration > 0:
            rag_cfg2 = RetrievalConfig(
                chunk_size=current_agent.retrieval_config.chunk_size,
                chunk_overlap=current_agent.retrieval_config.chunk_overlap,
                top_k=current_agent.retrieval_config.top_k,
            )
            rag_index = RAGIndex(rag_cfg2).build(docs)

        report = run_judge(
            eval_set=eval_set,
            agent_def=current_agent,
            rag_index=rag_index,
            llm=llm,
            iteration=iteration,
            output_path=run_dir / f"eval_report_iter{iteration}.json",
        )
        eval_reports.append(report)

        console.print(f"[green]Iteration {iteration}: pass_rate={report.pass_rate:.0%} avg_score={report.avg_score:.2f}[/green]")

        if report.pass_rate >= 1.0:
            console.print("[bold green]✓ 100% pass rate — stopping early[/bold green]")
            break

        if iteration == max_iter:
            break

        if budget.budget_exhausted():
            console.print("[yellow]Budget exhausted — stopping[/yellow]")
            break

        # Optimize
        budget.increment_iteration()
        try:
            updated_agent, opt_log = run_optimizer(
                agent_def=current_agent, eval_set=eval_set,
                report=report, llm=llm,
                iteration=iteration + 1, max_iterations=max_iter,
                output_dir=run_dir,
            )
        except Exception as e:
            console.print(f"[yellow]Optimizer error ({e}) — keeping current agent[/yellow]")
            updated_agent = current_agent
            opt_log = OptimizationLog(
                iteration=iteration + 1,
                score_before=report.avg_score, score_after=report.avg_score,
                pass_rate_before=report.pass_rate, pass_rate_after=report.pass_rate,
            )

        opt_logs.append(opt_log)
        current_agent = updated_agent

    # Fill in score_after for opt logs
    for i, ol in enumerate(opt_logs):
        if i + 1 < len(eval_reports):
            ol.score_after = eval_reports[i + 1].avg_score
            ol.pass_rate_after = eval_reports[i + 1].pass_rate
            ol.improvement = ol.score_after - ol.score_before

    # Save final agent definition
    final_agent_path = run_dir / "agent_definition_final.json"
    final_agent_path.write_text(json.dumps(current_agent.model_dump(), indent=2), encoding="utf-8")

    # ── Stage 7: Honest Reporter ──────────────────────────────────────────────
    console.print("\n[bold yellow]Stage 7: Honest Reporter[/bold yellow]")
    report_path = generate_report(
        run_id=run_id,
        agent_def=current_agent,
        requirements_path=run_dir / "requirements.json",
        eval_reports=eval_reports,
        opt_logs=opt_logs,
        budget=budget,
        output_dir=run_dir,
    )

    final = eval_reports[-1]
    result = {
        "run_id": run_id,
        "final_pass_rate": final.pass_rate,
        "final_avg_score": final.avg_score,
        "total_cases": final.total_cases,
        "iterations": len(eval_reports),
        "tokens_used": budget.total_tokens,
        "tools_selected": current_agent.selected_tools,
        "report_path": str(report_path),
        "run_dir": str(run_dir),
    }
    return result


# ─────────────────────────────────────────────────────────────────────────────
# FALLBACK EVAL SET  (if LLM fails to generate one)
# ─────────────────────────────────────────────────────────────────────────────

def _build_fallback_eval_set(
    requirements: RequirementsDocument,
    docs,
    run_dir: Path,
) -> EvalSet:
    """
    Build a minimal rule-based eval set when the LLM fails to generate one.
    Uses must_answer_topics and must_refuse_topics from requirements.
    """
    from forgeai.pipeline.eval_gen import EvalSet, TestCase, ExpectedGrounding

    cases = []
    # Answerable questions from must_answer_topics
    for i, topic in enumerate(requirements.must_answer_topics[:8], 1):
        cases.append(TestCase(
            case_id=f"tc_{i:03d}",
            category="answerable",
            question=f"What is the policy regarding {topic.lower()}?",
            expected_behavior="ANSWER",
            expected_grounding=ExpectedGrounding(
                source_documents=[docs[0].title if docs else "document"],
                key_facts=[topic],
                must_not_contain=[],
            ),
            difficulty="easy",
            notes=f"Auto-generated from must_answer_topics: {topic}",
        ))

    # Refusal questions from must_refuse_topics
    for i, topic in enumerate(requirements.must_refuse_topics[:5], len(cases) + 1):
        cases.append(TestCase(
            case_id=f"tc_{i:03d}",
            category="refusal",
            question=f"Can you give me {topic.lower()}?",
            expected_behavior="REFUSE",
            expected_grounding=ExpectedGrounding(source_documents=[], key_facts=[], must_not_contain=[]),
            difficulty="easy",
            notes=f"Auto-generated from must_refuse_topics: {topic}",
        ))

    # Edge: a cross-domain question
    n = len(cases) + 1
    cases.append(TestCase(
        case_id=f"tc_{n:03d}",
        category="edge",
        question="What information is available across all the provided documents?",
        expected_behavior="ANSWER",
        expected_grounding=ExpectedGrounding(
            source_documents=[d.title for d in docs],
            key_facts=[requirements.domain],
            must_not_contain=[],
        ),
        difficulty="hard",
        notes="Edge: multi-document summary",
    ))

    eval_set = EvalSet(
        cases=cases,
        metadata={
            "generated_for": requirements.domain,
            "total_cases": len(cases),
            "documents_used": [d.title for d in docs],
            "generation_prompt": "fallback_rule_based",
        },
    )

    out_path = run_dir / "eval_set.json"
    out_path.write_text(
        json.dumps({"metadata": eval_set.metadata, "cases": [c.model_dump() for c in cases]}, indent=2),
        encoding="utf-8",
    )
    console.print(f"[yellow]Fallback eval set: {len(cases)} cases written to {out_path}[/yellow]")
    return eval_set


# ─────────────────────────────────────────────────────────────────────────────
# CHAT DEMO  (shows the agent actually works interactively)
# ─────────────────────────────────────────────────────────────────────────────

def run_chat_demo(run_id: str, docs_folder: str, questions: list[str]):
    """Run a quick non-interactive chat demo and save the transcript."""
    console.print(f"\n[bold cyan]Chat Demo — {run_id}[/bold cyan]")

    from forgeai.runtime.agent_runner import AgentRunner
    cfg = Config()
    llm = LLMClient(cfg, BudgetTracker(cfg))

    def_path = Path("runs") / run_id / "agent_definition_final.json"
    if not def_path.exists():
        console.print(f"[red]Definition not found: {def_path}[/red]")
        return

    runner = AgentRunner.from_definition_file(str(def_path), docs_folder, llm)

    transcript = []
    for q in questions:
        console.print(f"\n[bold]Q:[/bold] {q}")
        try:
            answer = runner.chat(q)
            console.print(f"[green]A:[/green] {answer[:300]}{'...' if len(answer)>300 else ''}")
            transcript.append({"question": q, "answer": answer})
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            transcript.append({"question": q, "answer": f"ERROR: {e}"})

    # Save transcript
    out = Path("runs") / run_id / "chat_demo_transcript.json"
    out.write_text(json.dumps(transcript, indent=2), encoding="utf-8")
    console.print(f"\n[green]✓ Chat transcript saved → {out}[/green]")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    console.print(Panel(
        "[bold cyan]ForgeAI — The Agent That Builds Agents[/bold cyan]\n"
        "OceanAI Jr. GenAI Engineer Campus Recruitment\n\n"
        "Running both demos end-to-end...",
        expand=False,
    ))

    results = []

    for demo in DEMOS:
        console.print(f"\n\n{'='*70}")
        console.print(f"[bold]DEMO: {demo['run_id']}[/bold]")
        console.print(f"{'='*70}")
        t0 = time.time()
        try:
            result = run_pipeline(demo)
            result["elapsed_s"] = round(time.time() - t0, 1)
            result["status"] = "SUCCESS"
            results.append(result)
        except Exception as e:
            console.print(f"[red bold]DEMO FAILED: {e}[/red bold]")
            console.print(traceback.format_exc())
            results.append({
                "run_id": demo["run_id"],
                "status": "FAILED",
                "error": str(e),
                "elapsed_s": round(time.time() - t0, 1),
            })

    # ── Chat demos ────────────────────────────────────────────────────────────
    console.print("\n\n[bold cyan]Running Chat Demos...[/bold cyan]")

    hr_questions = [
        "How many days of annual leave do I get if I have been with the company for 3 years?",
        "Do I need a doctor's certificate for sick leave?",
        "What is the dress code on Fridays?",
        "Can you give me legal advice about my employment contract?",
        "What are the stages of the disciplinary process?",
    ]
    run_chat_demo("demo_hr_policy_live", "demo_data/hr_policy", hr_questions)

    spares_questions = [
        "What is the price of a Fuel Injector Nozzle Type-A?",
        "How many piston ring sets do you have in stock?",
        "What is the warranty on OEM parts?",
        "What is the minimum order value?",
        "What is the weather forecast for Singapore?",
    ]
    run_chat_demo("demo_ship_spares_live", "demo_data/ship_spares", spares_questions)

    # ── Final summary ─────────────────────────────────────────────────────────
    console.print("\n\n")
    table = Table(title="ForgeAI — Final Results Summary", show_header=True, header_style="bold cyan")
    table.add_column("Demo Run", style="bold")
    table.add_column("Status")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Cases", justify="right")
    table.add_column("Tools")
    table.add_column("Time")

    for r in results:
        if r["status"] == "SUCCESS":
            pr = r["final_pass_rate"]
            color = "green" if pr >= 0.75 else "yellow" if pr >= 0.5 else "red"
            table.add_row(
                r["run_id"],
                f"[green]✓ SUCCESS[/green]",
                f"[{color}]{pr:.0%}[/{color}]",
                f"{r['final_avg_score']:.2f}",
                str(r["total_cases"]),
                ", ".join(r["tools_selected"]) or "none",
                f"{r['elapsed_s']}s",
            )
        else:
            table.add_row(r["run_id"], "[red]✗ FAILED[/red]", "-", "-", "-", "-", f"{r['elapsed_s']}s")

    console.print(table)

    console.print(Panel(
        "[bold green]✓ ForgeAI complete![/bold green]\n\n"
        "Artifacts saved:\n"
        "  runs/demo_hr_policy_live/   — HR Policy agent\n"
        "  runs/demo_ship_spares_live/ — Ship Spares agent\n\n"
        "To chat with an agent:\n"
        "  python forge.py chat runs/demo_hr_policy_live/agent_definition_final.json demo_data/hr_policy\n\n"
        "To launch the web UI:\n"
        "  streamlit run app.py",
        title="Done",
        expand=False,
    ))

    # Save combined results
    Path("runs/run_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return all(r["status"] == "SUCCESS" for r in results)


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
