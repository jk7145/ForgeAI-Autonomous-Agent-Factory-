"""
ForgeAI – Main CLI Entrypoint
Commands:
  build     Run the full factory pipeline (intake → gen → eval → judge → optimize → report)
  chat      Start an interactive chat session with a produced agent
  eval      Re-evaluate an existing agent against an eval set
  regress   Regression mode: re-run old eval set after document update
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.panel import Panel

from forgeai.config import BudgetTracker, cfg
from forgeai.ingestion import load_folder
from forgeai.llm import LLMClient
from forgeai.pipeline.eval_gen import run_eval_generator
from forgeai.pipeline.generator import run_generator
from forgeai.pipeline.intake import run_intake
from forgeai.pipeline.judge import run_judge
from forgeai.pipeline.optimizer import run_optimizer
from forgeai.pipeline.reporter import generate_report
from forgeai.rag import RAGIndex, RetrievalConfig
from forgeai.runtime.agent_runner import AgentRunner, run_interactive_chat

console = Console()


# ─── Banner ──────────────────────────────────────────────────────────────────

BANNER = (
    "\n[bold cyan]"
    " ForgeAI\n"
    "[/bold cyan]"
    "[dim]The Agent That Builds Agents — OceanAI Campus Recruitment[/dim]\n"
)


# ─── CLI ─────────────────────────────────────────────────────────────────────

@click.group()
def cli():
    """ForgeAI: Autonomous agent factory."""
    pass


@cli.command()
@click.argument("brief")
@click.argument("docs_folder")
@click.option("--run-id", default=None, help="Custom run ID (auto-generated if not set)")
@click.option("--unattended", is_flag=True, help="Skip interactive questions")
@click.option("--max-iter", default=None, type=int, help="Override max optimization iterations")
@click.option("--tournament", is_flag=True, help="Enable prompt tournament (stretch goal)")
@click.option("--human-checkpoint", is_flag=True, help="Pause for human review of requirements")
def build(
    brief: str,
    docs_folder: str,
    run_id: Optional[str],
    unattended: bool,
    max_iter: Optional[int],
    tournament: bool,
    human_checkpoint: bool,
):
    """
    Run the full ForgeAI factory pipeline.

    BRIEF: One-paragraph description of the agent to build.
    DOCS_FOLDER: Path to folder containing documents (PDF, CSV, TXT, MD).

    Example:
      python forge.py build "I need an HR policy assistant for shore staff" ./demo_data/hr_policy
    """
    console.print(BANNER)

    run_id = run_id or f"run_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = Path(cfg.runs_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    max_iterations = max_iter or cfg.max_iterations

    console.print(
        Panel(
            f"[bold]Run ID:[/bold] {run_id}\n"
            f"[bold]Brief:[/bold] {brief[:100]}{'...' if len(brief) > 100 else ''}\n"
            f"[bold]Docs:[/bold] {docs_folder}\n"
            f"[bold]Unattended:[/bold] {unattended}\n"
            f"[bold]Max Iterations:[/bold] {max_iterations}",
            title="[bold green]ForgeAI Factory Starting[/bold green]",
            expand=False,
        )
    )

    # Save brief
    (run_dir / "brief.txt").write_text(brief, encoding="utf-8")

    budget = BudgetTracker(cfg)
    llm = LLMClient(cfg, budget)

    # ── Stage 1 & 2: Intake + Groundability ──────────────────────────────────
    try:
        docs = load_folder(docs_folder)
    except FileNotFoundError as e:
        console.print(f"[red]Error: {e}[/red]")
        raise SystemExit(1)

    if not docs:
        console.print("[red]No documents found. Aborting.[/red]")
        raise SystemExit(1)

    requirements = run_intake(
        brief=brief,
        docs=docs,
        llm=llm,
        unattended=unattended,
        output_path=run_dir / "requirements.json",
    )

    # Optional human checkpoint (stretch goal)
    if human_checkpoint and not unattended:
        req_path = run_dir / "requirements.json"
        console.print(
            Panel(
                f"[bold]Requirements saved to:[/bold] {req_path}\n\n"
                "Review and optionally edit the requirements file, then press Enter to continue.",
                title="[bold yellow]Human Checkpoint[/bold yellow]",
                border_style="yellow",
            )
        )
        input("Press Enter when ready to proceed...")
        # Reload in case user edited
        import forgeai.pipeline.intake as _intake_mod
        req_data = json.loads(req_path.read_text(encoding="utf-8"))
        requirements = _intake_mod.RequirementsDocument(**req_data)

    # ── Stage 3: Agent Generator ──────────────────────────────────────────────
    agent_def = run_generator(
        requirements=requirements,
        docs=docs,
        llm=llm,
        output_path=run_dir / "agent_definition_v1.json",
        prompt_tournament=tournament,
    )

    # ── Build RAG Index ───────────────────────────────────────────────────────
    console.print("[blue]→ Building RAG index...[/blue]")
    rag_config = RetrievalConfig(
        chunk_size=agent_def.retrieval_config.chunk_size,
        chunk_overlap=agent_def.retrieval_config.chunk_overlap,
        top_k=agent_def.retrieval_config.top_k,
    )
    rag_index = RAGIndex(rag_config).build(docs)
    rag_index.save(run_dir / "rag_index.json")

    # ── Stage 4: Eval Generator ───────────────────────────────────────────────
    eval_set = run_eval_generator(
        agent_def=agent_def,
        requirements=requirements,
        docs=docs,
        llm=llm,
        output_path=run_dir / "eval_set.json",
    )

    # ── Stage 5 → 6: Judge + Critic-Optimizer Loop ───────────────────────────
    eval_reports = []
    opt_logs = []
    current_agent = agent_def

    for iteration in range(max_iterations + 1):
        console.print(f"\n[bold blue]{'─'*60}[/bold blue]")

        # Rebuild RAG index if retrieval config changed
        if iteration > 0:
            rag_config = RetrievalConfig(
                chunk_size=current_agent.retrieval_config.chunk_size,
                chunk_overlap=current_agent.retrieval_config.chunk_overlap,
                top_k=current_agent.retrieval_config.top_k,
            )
            rag_index = RAGIndex(rag_config).build(docs)

        report = run_judge(
            eval_set=eval_set,
            agent_def=current_agent,
            rag_index=rag_index,
            llm=llm,
            iteration=iteration,
            output_path=run_dir / f"eval_report_iter{iteration}.json",
        )
        eval_reports.append(report)

        # Check if we should stop
        if report.pass_rate >= 1.0:
            console.print("[green bold]✓ 100% pass rate achieved — stopping early[/green bold]")
            break

        if iteration == max_iterations:
            console.print(f"[yellow]Budget exhausted ({max_iterations} iterations)[/yellow]")
            break

        if budget.budget_exhausted():
            console.print("[yellow]Budget limit reached — stopping[/yellow]")
            break

        # Apply optimization
        budget.increment_iteration()
        updated_agent, opt_log = run_optimizer(
            agent_def=current_agent,
            eval_set=eval_set,
            report=report,
            llm=llm,
            iteration=iteration + 1,
            max_iterations=max_iterations,
            output_dir=run_dir,
        )

        # Fill in score_after in opt_log (will be filled by next iteration's report)
        opt_logs.append(opt_log)
        current_agent = updated_agent

    # Update opt_log score_after values
    for i, opt_log in enumerate(opt_logs):
        if i + 1 < len(eval_reports):
            opt_log.score_after = eval_reports[i + 1].avg_score
            opt_log.pass_rate_after = eval_reports[i + 1].pass_rate
            opt_log.improvement = opt_log.score_after - opt_log.score_before

    # ── Stage 7: Honest Reporter ──────────────────────────────────────────────
    generate_report(
        run_id=run_id,
        agent_def=current_agent,
        requirements_path=run_dir / "requirements.json",
        eval_reports=eval_reports,
        opt_logs=opt_logs,
        budget=budget,
        output_dir=run_dir,
    )

    console.print(
        Panel(
            f"[green bold]✓ ForgeAI factory complete![/green bold]\n\n"
            f"All artifacts saved to: [bold]{run_dir}[/bold]\n\n"
            f"To chat with the generated agent:\n"
            f"  python forge.py chat {run_dir}/agent_definition_final.json {docs_folder}",
            title="Done",
            expand=False,
        )
    )


@cli.command()
@click.argument("definition_file")
@click.argument("docs_folder")
def chat(definition_file: str, docs_folder: str):
    """
    Start an interactive chat session with a produced agent.

    DEFINITION_FILE: Path to agent_definition_final.json (or any agent definition JSON).
    DOCS_FOLDER: Path to the document folder used to build the agent.

    Example:
      python forge.py chat runs/my_run/agent_definition_final.json ./demo_data/hr_policy
    """
    console.print(BANNER)

    llm = LLMClient()
    console.print("[blue]→ Loading agent definition and building RAG index...[/blue]")

    try:
        runner = AgentRunner.from_definition_file(definition_file, docs_folder, llm)
    except Exception as e:
        console.print(f"[red]Failed to load agent: {e}[/red]")
        raise SystemExit(1)

    run_interactive_chat(runner)


@cli.command()
@click.argument("definition_file")
@click.argument("eval_set_file")
@click.argument("docs_folder")
@click.option("--output", default=None, help="Output path for eval report JSON")
def eval(definition_file: str, eval_set_file: str, docs_folder: str, output: Optional[str]):
    """
    Re-evaluate an existing agent definition against an eval set.

    Useful for regression testing after document updates.
    """
    console.print(BANNER)

    budget = BudgetTracker(cfg)
    llm = LLMClient(cfg, budget)

    # Load agent
    agent_data = json.loads(Path(definition_file).read_text(encoding="utf-8"))
    from forgeai.pipeline.generator import AgentDefinition
    agent_def = AgentDefinition(**agent_data)

    # Load eval set
    eval_data = json.loads(Path(eval_set_file).read_text(encoding="utf-8"))
    from forgeai.pipeline.eval_gen import EvalSet, TestCase, ExpectedGrounding
    cases = [
        TestCase(
            case_id=c["case_id"],
            category=c.get("category", "answerable"),
            question=c["question"],
            expected_behavior=c.get("expected_behavior", "ANSWER"),
            expected_grounding=ExpectedGrounding(**c.get("expected_grounding", {})),
            difficulty=c.get("difficulty", "medium"),
            notes=c.get("notes", ""),
        )
        for c in eval_data.get("cases", eval_data if isinstance(eval_data, list) else [])
    ]
    eval_set = EvalSet(cases=cases)

    # Build RAG
    docs = load_folder(docs_folder)
    from forgeai.rag import RetrievalConfig
    rag_config = RetrievalConfig(
        chunk_size=agent_def.retrieval_config.chunk_size,
        chunk_overlap=agent_def.retrieval_config.chunk_overlap,
        top_k=agent_def.retrieval_config.top_k,
    )
    rag_index = RAGIndex(rag_config).build(docs)

    output_path = Path(output) if output else None
    report = run_judge(eval_set, agent_def, rag_index, llm, output_path=output_path)

    console.print(f"\nFinal pass rate: {report.pass_rate:.0%}")


@cli.command()
@click.argument("definition_file")
@click.argument("eval_set_file")
@click.argument("new_docs_folder")
@click.option("--output", default="regression_report.json", help="Output path for regression report")
def regress(
    definition_file: str,
    eval_set_file: str,
    new_docs_folder: str,
    output: str,
):
    """
    Regression mode: re-run old eval set against an agent after documents changed.
    Reports what broke.
    """
    console.print(BANNER)
    console.print("[blue]→ Running regression evaluation...[/blue]")

    # This calls the same eval command internally
    from click.testing import CliRunner
    runner = CliRunner()
    result = runner.invoke(
        eval,
        [definition_file, eval_set_file, new_docs_folder, "--output", output],
    )
    console.print(result.output)
    console.print(f"[green]✓ Regression report: {output}[/green]")


if __name__ == "__main__":
    cli()
