"""
Stage 7: Reporter

Writes the quality report. The assignment says a factory that claims 100% is
suspicious — so this report doesn't hide failures. If cases failed across all
three iterations, they get listed with an explanation of why.

The scorecard JSON is for programmatic consumption; the Markdown report is meant
to be read by a human reviewer who wants to understand what the agent can and
can't do before deploying it.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel

from ..config import BudgetTracker
from ..pipeline.generator import AgentDefinition
from ..pipeline.judge import EvalReport
from ..pipeline.optimizer import OptimizationLog

console = Console()


def generate_report(
    run_id: str,
    agent_def: AgentDefinition,
    requirements_path: Optional[Path],
    eval_reports: list[EvalReport],
    opt_logs: list[OptimizationLog],
    budget: BudgetTracker,
    output_dir: Path,
) -> Path:
    """
    Generate the final honest quality report.
    Returns path to the report file.
    """
    console.print(Panel("[bold cyan]Stage 7: Honest Reporter[/bold cyan]", expand=False))

    output_dir.mkdir(parents=True, exist_ok=True)

    # Build per-iteration scorecard
    scorecard = _build_scorecard(eval_reports, opt_logs)

    # Identify persistent failures
    final_report = eval_reports[-1] if eval_reports else None
    persistent_failures = _identify_persistent_failures(eval_reports)

    # Write Markdown report
    report_md = _render_markdown_report(
        run_id=run_id,
        agent_def=agent_def,
        eval_reports=eval_reports,
        opt_logs=opt_logs,
        scorecard=scorecard,
        persistent_failures=persistent_failures,
        budget=budget,
    )

    report_path = output_dir / "quality_report.md"
    report_path.write_text(report_md, encoding="utf-8")

    # Write JSON scorecard
    scorecard_path = output_dir / "scorecard.json"
    scorecard_path.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    # Write final agent definition
    agent_path = output_dir / "agent_definition_final.json"
    agent_path.write_text(json.dumps(agent_def.model_dump(), indent=2), encoding="utf-8")

    # Write budget summary
    budget_path = output_dir / "budget_summary.json"
    budget_path.write_text(json.dumps(budget.summary(), indent=2), encoding="utf-8")

    console.print(f"[green]✓ Report saved → {report_path}[/green]")
    console.print(f"[green]✓ Scorecard saved → {scorecard_path}[/green]")

    # Print final verdict
    _print_final_verdict(final_report, persistent_failures)

    return report_path


def _build_scorecard(
    eval_reports: list[EvalReport],
    opt_logs: list[OptimizationLog],
) -> dict:
    iterations = []
    for i, report in enumerate(eval_reports):
        opt_log = opt_logs[i - 1] if i > 0 and i - 1 < len(opt_logs) else None
        
        changes = []
        if opt_log:
            changes = [
                {
                    "field": c.field,
                    "type": c.change_type,
                    "rationale": c.rationale,
                }
                for c in opt_log.changes_made
            ]

        iterations.append({
            "iteration": report.iteration,
            "total_cases": report.total_cases,
            "pass_rate": round(report.pass_rate, 3),
            "avg_score": round(report.avg_score, 3),
            "scores_by_category": report.scores_by_category,
            "failure_counts": report.failure_category_counts,
            "passing_cases": len(report.passing_cases),
            "failing_cases": len(report.failing_cases),
            "changes_applied": changes,
        })

    # Improvement trajectory
    improvements = []
    for i in range(1, len(iterations)):
        delta = iterations[i]["pass_rate"] - iterations[i - 1]["pass_rate"]
        improvements.append({"iteration": i, "delta_pass_rate": round(delta, 3)})

    return {
        "run_timestamp": datetime.utcnow().isoformat(),
        "iterations": iterations,
        "improvement_trajectory": improvements,
        "final_pass_rate": iterations[-1]["pass_rate"] if iterations else 0.0,
        "final_avg_score": iterations[-1]["avg_score"] if iterations else 0.0,
    }


def _identify_persistent_failures(eval_reports: list[EvalReport]) -> list[dict]:
    """Find cases that failed in ALL iterations (never fixed)."""
    if not eval_reports:
        return []

    # Cases that failed in the last iteration
    final_failing = set(eval_reports[-1].failing_cases)

    # Cases that failed in ALL iterations
    persistent = final_failing.copy()
    for report in eval_reports[:-1]:
        persistent &= set(report.failing_cases)

    # Get details from final report
    final_scores = {s.case_id: s for s in eval_reports[-1].scores}
    result = []
    for case_id in persistent:
        s = final_scores.get(case_id)
        if s:
            result.append({
                "case_id": case_id,
                "question": s.question[:100],
                "category": s.category,
                "failure_category": s.failure_category,
                "final_score": s.overall_score,
                "explanation": s.explanation,
            })

    return sorted(result, key=lambda x: x["final_score"])


def _render_markdown_report(
    run_id: str,
    agent_def: AgentDefinition,
    eval_reports: list[EvalReport],
    opt_logs: list[OptimizationLog],
    scorecard: dict,
    persistent_failures: list[dict],
    budget: BudgetTracker,
) -> str:
    final = eval_reports[-1] if eval_reports else None
    final_pass = final.pass_rate if final else 0.0
    final_score = final.avg_score if final else 0.0
    iterations_run = len(eval_reports)

    lines = [
        f"# ForgeAI Quality Report",
        f"",
        f"**Run ID:** `{run_id}`  ",
        f"**Agent:** {agent_def.agent_name}  ",
        f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"",
        f"---",
        f"",
        f"## Final Verdict",
        f"",
        f"| Metric | Value |",
        f"|--------|-------|",
        f"| Final Pass Rate | **{final_pass:.0%}** ({final.passing_cases.__len__() if final else 0}/{final.total_cases if final else 0} cases) |",
        f"| Avg Score | {final_score:.2f} / 1.00 |",
        f"| Iterations Run | {iterations_run} |",
        f"| Total Tokens Used | {budget.total_tokens:,} |",
        f"| Total Latency | {budget.total_latency:.1f}s |",
        f"",
    ]

    # Verdict blurb
    if final_pass >= 0.9:
        verdict = "✅ **Excellent** — Agent meets quality bar across all categories."
    elif final_pass >= 0.75:
        verdict = "✅ **Good** — Agent is functional with minor gaps noted below."
    elif final_pass >= 0.6:
        verdict = "⚠️ **Partial** — Agent is functional but notable failures remain."
    else:
        verdict = "❌ **Below threshold** — Significant failures persist. Review the diagnostics below."

    lines += [verdict, "", "---", ""]

    # Per-iteration scorecard
    lines += [
        "## Per-Iteration Scorecard",
        "",
        "| Iteration | Pass Rate | Avg Score | Failures |",
        "|-----------|-----------|-----------|----------|",
    ]
    for it in scorecard["iterations"]:
        lines.append(
            f"| {it['iteration']} | {it['pass_rate']:.0%} | {it['avg_score']:.2f} "
            f"| {it['failing_cases']} |"
        )
    lines.append("")

    # Category breakdown from final
    if final:
        lines += [
            "## Scores by Category (Final Iteration)",
            "",
            "| Category | Count | Avg Score | Pass Rate |",
            "|----------|-------|-----------|-----------|",
        ]
        for cat, stats in final.scores_by_category.items():
            lines.append(
                f"| {cat} | {stats['count']} | {stats['avg_score']:.2f} | {stats['pass_rate']:.0%} |"
            )
        lines.append("")

    # Optimization history
    if opt_logs:
        lines += ["## Optimization History", ""]
        for log in opt_logs:
            lines += [
                f"### Iteration {log.iteration} Fixes",
                f"",
                f"- **Score before:** {log.score_before:.2f} → **Score after:** {log.score_after:.2f}",
                f"- **Pass rate before:** {log.pass_rate_before:.0%} → **Pass rate after:** {log.pass_rate_after:.0%}",
                f"- **Failure types addressed:** {log.failure_summary}",
                f"",
                "**Changes made:**",
                "",
            ]
            for change in log.changes_made:
                lines.append(f"- `{change.field}` ({change.change_type}): {change.rationale}")
            lines.append("")

    # Persistent failures (what still fails and WHY)
    lines += [
        "## What Still Fails and Why",
        "",
        "_The factory is honest: these cases did not pass after all iterations._",
        "",
    ]

    if not persistent_failures:
        lines.append("✅ No cases failed persistently across all iterations.")
    else:
        lines += [
            f"**{len(persistent_failures)} case(s) failed in every iteration:**",
            "",
            "| Case ID | Category | Failure Type | Score | Root Cause |",
            "|---------|----------|--------------|-------|------------|",
        ]
        for pf in persistent_failures:
            lines.append(
                f"| {pf['case_id']} | {pf['category']} | {pf['failure_category']} "
                f"| {pf['final_score']:.2f} | {pf['explanation'][:60]}... |"
            )
        lines += [
            "",
            "### Root Cause Analysis",
            "",
        ]

        # Group by failure category
        by_type: dict[str, list] = {}
        for pf in persistent_failures:
            by_type.setdefault(pf["failure_category"], []).append(pf)

        root_cause_explanations = {
            "retrieval_miss": (
                "The RAG index failed to retrieve relevant chunks for these queries. "
                "Possible causes: (a) the question uses different terminology than the documents, "
                "(b) the relevant content spans multiple chunks (requires larger top_k), "
                "(c) the content is in a format that wasn't chunked well (tables, lists)."
            ),
            "hallucination": (
                "The model generated facts not present in the retrieved context. "
                "This typically happens when the system prompt's grounding instructions "
                "are insufficient, or the model's parametric knowledge conflicts with the documents."
            ),
            "wrong_refusal": (
                "The agent refused questions it should have answered. "
                "The refusal behavior in the system prompt may be over-tuned, "
                "or the retrieval returned empty results for groundable questions."
            ),
            "prompt_defect": (
                "The agent misunderstood its role, scope, or output format. "
                "The system prompt instructions may be ambiguous or incomplete for these edge cases."
            ),
            "wrong_answer": (
                "The agent attempted to answer but got key facts wrong. "
                "This may indicate retrieval of wrong chunks or the model misinterpreting the retrieved text."
            ),
        }

        for fc, cases in by_type.items():
            explanation = root_cause_explanations.get(fc, "Unknown failure type.")
            lines += [
                f"**{fc}** ({len(cases)} case(s)):",
                f"> {explanation}",
                "",
            ]

    # Agent definition summary
    lines += [
        "---",
        "",
        "## Final Agent Definition Summary",
        "",
        f"**Name:** {agent_def.agent_name}  ",
        f"**Version:** {agent_def.agent_version}  ",
        f"**Tools:** {', '.join(agent_def.selected_tools) or 'none'}  ",
        f"**Retrieval:** chunk_size={agent_def.retrieval_config.chunk_size}, "
        f"top_k={agent_def.retrieval_config.top_k}  ",
        f"**Output Format:** {agent_def.output_contract.format}  ",
        f"**Citation Required:** {agent_def.output_contract.must_cite_sources}  ",
        "",
        "### System Prompt",
        "",
        "```",
        agent_def.system_prompt,
        "```",
        "",
        "---",
        "",
        "_Report generated by ForgeAI — The Agent That Builds Agents_",
    ]

    return "\n".join(lines)


def _print_final_verdict(
    final_report: Optional[EvalReport],
    persistent_failures: list[dict],
):
    if not final_report:
        return

    color = (
        "green" if final_report.pass_rate >= 0.8
        else "yellow" if final_report.pass_rate >= 0.6
        else "red"
    )

    console.print(
        Panel(
            f"[{color} bold]Pass Rate: {final_report.pass_rate:.0%}[/{color} bold]\n"
            f"Avg Score: {final_report.avg_score:.2f}\n"
            f"Persistent failures: {len(persistent_failures)}\n\n"
            f"{'A factory that explains its failures is an honest factory.' if final_report.pass_rate < 1.0 else 'All cases passing!'}",
            title="[bold]Final Quality Verdict[/bold]",
            border_style=color,
            expand=False,
        )
    )
