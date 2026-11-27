"""
Stage 6: Critic-Optimizer Loop

Takes the failing eval cases, figures out what category of failure they are,
and applies a targeted fix. The goal is surgical — change as little as possible
while addressing the specific problem.

Failure categories:
- retrieval_miss: the right answer was in the docs but the retriever didn't find it
- hallucination: the agent made something up that wasn't in any document
- wrong_refusal: the agent refused a question it should have answered
- prompt_defect: the agent misunderstood its role or constraints
- wrong_answer: retrieved the right content but got the facts wrong

Each category gets a different fix. Retrieval misses get adjusted chunk/top_k params.
Hallucinations get a stronger grounding instruction appended to the system prompt.
If the LLM-generated fix is unusable (small models sometimes return garbage),
we fall back to rule-based patches.

Three iterations max — after that we stop and report honestly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ..ingestion import Document
from ..llm import LLMClient
from ..pipeline.eval_gen import EvalSet
from ..pipeline.generator import AgentDefinition
from ..pipeline.judge import EvalReport
from ..prompts import load_prompt

console = Console()


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------

class ChangeRecord(BaseModel):
    field: str
    change_type: str
    rationale: str
    addresses_cases: list[str] = Field(default_factory=list)


class OptimizationLog(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    pass_rate_before: float
    pass_rate_after: float
    changes_made: list[ChangeRecord] = Field(default_factory=list)
    failure_summary: dict = Field(default_factory=dict)
    improvement: float = 0.0


class _OptimizerResponse(BaseModel):
    changes_made: list[dict] = Field(default_factory=list)
    updated_agent_definition: dict = Field(default_factory=dict)


def _extract_optimizer_json(raw: str, agent_def: "AgentDefinition") -> dict:
    """
    Extract optimizer output from LLM response.
    Small models often return a list of changes instead of the full wrapper dict.
    We handle both cases gracefully.
    """
    from ..llm import LLMClient as _LLM
    extracted = _LLM._extract_json(raw)

    # Case 1: Got the full wrapper dict with updated_agent_definition
    if isinstance(extracted, dict) and "updated_agent_definition" in extracted:
        inner = extracted["updated_agent_definition"]
        if isinstance(inner, dict) and inner.get("agent_name"):
            return inner

    # Case 2: Got just the updated agent definition directly
    if isinstance(extracted, dict) and extracted.get("agent_name"):
        return extracted

    # Case 3: Got a list (small model returned only changes_made array) — fall back to manual
    return {}


# -----------------------------------------------------------------
# Main optimizer
# -----------------------------------------------------------------

def run_optimizer(
    agent_def: AgentDefinition,
    eval_set: EvalSet,
    report: EvalReport,
    llm: LLMClient,
    iteration: int = 1,
    max_iterations: int = 3,
    output_dir: Optional[Path] = None,
) -> tuple[AgentDefinition, OptimizationLog]:
    """
    Analyze failures, apply targeted fixes, return updated agent definition.
    Returns the updated AgentDefinition and an OptimizationLog.
    """
    console.print(
        Panel(
            f"[bold cyan]Stage 6: Critic-Optimizer[/bold cyan] — Iteration {iteration}/{max_iterations}",
            expand=False,
        )
    )

    # Collect failing cases with details
    failing_scores = [s for s in report.scores if s.case_id in report.failing_cases]
    
    if not failing_scores:
        console.print("[green]✓ No failures to fix.[/green]")
        return agent_def, OptimizationLog(
            iteration=iteration,
            score_before=report.avg_score,
            score_after=report.avg_score,
            pass_rate_before=report.pass_rate,
            pass_rate_after=report.pass_rate,
        )

    failure_summary = report.failure_category_counts
    _print_failure_analysis(failing_scores, failure_summary)

    # Prepare context for LLM optimizer
    failing_cases_detail = []
    for s in failing_scores[:10]:  # limit to top 10 for prompt size
        # Find original test case for context
        orig_case = next((c for c in eval_set.cases if c.case_id == s.case_id), None)
        failing_cases_detail.append({
            "case_id": s.case_id,
            "category": s.category,
            "question": s.question,
            "agent_response_snippet": s.agent_response[:300],
            "failure_category": s.failure_category,
            "explanation": s.explanation,
            "score": s.overall_score,
            "expected_behavior": orig_case.expected_behavior if orig_case else "ANSWER",
            "expected_key_facts": orig_case.expected_grounding.key_facts[:3] if orig_case else [],
        })

    prompt_template = load_prompt("optimizer.txt")
    prompt = prompt_template.replace(
        "{{ agent_definition }}", json.dumps(agent_def.model_dump(), indent=2)
    )
    prompt = prompt.replace(
        "{{ failing_cases }}", json.dumps(failing_cases_detail, indent=2)
    )
    prompt = prompt.replace(
        "{{ failure_summary }}", json.dumps(failure_summary, indent=2)
    )
    prompt = prompt.replace("{{ iteration }}", str(iteration))
    prompt = prompt.replace("{{ max_iterations }}", str(max_iterations))

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert AI agent optimizer. "
                "Apply minimal, targeted fixes to the agent definition. "
                "Do NOT rewrite everything — only change what the evidence directly indicates."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    console.print("[blue]→ Analyzing failures and generating targeted fixes...[/blue]")
    updated_def = None
    opt_response = _OptimizerResponse(changes_made=[], updated_agent_definition={})

    try:
        raw = llm.chat(messages, label=f"optimizer_iter{iteration}", temperature=0.2)
        extracted = _extract_optimizer_json(raw, agent_def)

        if extracted and extracted.get("agent_name"):
            # Full updated definition returned
            merged = agent_def.model_dump()
            merged.update(extracted)
            if "retrieval_config" in extracted:
                merged["retrieval_config"] = {
                    **agent_def.retrieval_config.model_dump(),
                    **extracted["retrieval_config"],
                }
            updated_def = AgentDefinition(**merged)
            opt_response = _OptimizerResponse(
                changes_made=extracted.get("changes_made", []),
                updated_agent_definition=extracted,
            )
        else:
            console.print("[yellow]⚠ Optimizer returned no valid definition, applying rule-based patches[/yellow]")
            updated_def = _apply_manual_patches(agent_def, failing_scores, failure_summary)

    except Exception as e:
        console.print(f"[yellow]⚠ LLM optimizer failed ({e}), applying rule-based patches[/yellow]")
        updated_def = _apply_manual_patches(agent_def, failing_scores, failure_summary)

    # Build change records
    changes = [
        ChangeRecord(**c) if isinstance(c, dict) else ChangeRecord(
            field="system_prompt",
            change_type="append",
            rationale=str(c),
            addresses_cases=[],
        )
        for c in (opt_response.changes_made or [])
    ]

    if not changes:
        # Fallback: record what manual patches did
        changes = _describe_manual_changes(agent_def, updated_def, failing_scores)

    # Log the optimization
    opt_log = OptimizationLog(
        iteration=iteration,
        score_before=report.avg_score,
        score_after=0.0,  # filled in by caller after re-eval
        pass_rate_before=report.pass_rate,
        pass_rate_after=0.0,  # filled in by caller
        changes_made=changes,
        failure_summary=failure_summary,
    )

    # Save
    if output_dir:
        log_path = output_dir / f"optimization_iter{iteration}.json"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(json.dumps(opt_log.model_dump(), indent=2), encoding="utf-8")
        agent_path = output_dir / f"agent_definition_iter{iteration}.json"
        agent_path.write_text(json.dumps(updated_def.model_dump(), indent=2), encoding="utf-8")
        console.print(f"[green]✓ Optimization logged → {log_path}[/green]")

    _print_changes(changes)
    return updated_def, opt_log


def _apply_manual_patches(
    agent_def: AgentDefinition,
    failing_scores: list,
    failure_summary: dict,
) -> AgentDefinition:
    """
    Rule-based fallback patches when the LLM optimizer fails.
    Applies targeted fixes based on dominant failure category.
    """
    patched = agent_def.model_dump()
    dominant_failure = max(failure_summary, key=failure_summary.get) if failure_summary else "none"

    if dominant_failure == "retrieval_miss":
        # Increase top_k and chunk overlap
        patched["retrieval_config"]["top_k"] = min(
            patched["retrieval_config"]["top_k"] + 2, 10
        )
        patched["retrieval_config"]["chunk_overlap"] = min(
            patched["retrieval_config"]["chunk_overlap"] + 40, 200
        )

    elif dominant_failure == "hallucination":
        # Add explicit grounding instruction
        patch_text = (
            "\n\nCRITICAL: You MUST ONLY answer based on the provided document context. "
            "If the answer is not in the retrieved context, say so explicitly. "
            "Do NOT invent or infer facts not present in the documents."
        )
        patched["system_prompt"] = patched["system_prompt"] + patch_text

    elif dominant_failure == "wrong_refusal":
        # Clarify what should be answered
        topics = set()
        for s in failing_scores:
            if s.failure_category == "wrong_refusal":
                topics.add(s.category)
        patch_text = (
            f"\n\nIMPORTANT: You should answer questions about the following topics when "
            f"they appear in the retrieved context: {', '.join(list(topics)[:5])}. "
            "Only refuse questions that are truly outside your document scope."
        )
        patched["system_prompt"] = patched["system_prompt"] + patch_text

    elif dominant_failure == "prompt_defect":
        # Add clearer role instructions
        patch_text = (
            "\n\nReminder: Answer questions clearly and directly. "
            "Use the retrieved context to support your answers. "
            "Be specific and factual."
        )
        patched["system_prompt"] = patched["system_prompt"] + patch_text

    return AgentDefinition(**patched)


def _describe_manual_changes(
    original: AgentDefinition,
    updated: AgentDefinition,
    failing_scores: list,
) -> list[ChangeRecord]:
    """Compare original and updated to describe what changed."""
    changes = []

    if original.system_prompt != updated.system_prompt:
        changes.append(ChangeRecord(
            field="system_prompt",
            change_type="append",
            rationale="Added grounding/behavior guidance based on failure analysis",
            addresses_cases=[s.case_id for s in failing_scores[:5]],
        ))

    orig_rc = original.retrieval_config.model_dump()
    upd_rc = updated.retrieval_config.model_dump()
    for key in orig_rc:
        if orig_rc[key] != upd_rc.get(key):
            changes.append(ChangeRecord(
                field=f"retrieval_config.{key}",
                change_type="adjust",
                rationale=f"Adjusted from {orig_rc[key]} to {upd_rc[key]} to improve retrieval",
                addresses_cases=[],
            ))

    return changes


def _print_failure_analysis(failing_scores: list, failure_summary: dict):
    table = Table(title="Failure Analysis", show_header=True)
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("Action")

    actions = {
        "retrieval_miss": "↑ top_k, ↑ chunk_overlap",
        "hallucination": "Add grounding instructions to prompt",
        "wrong_refusal": "Clarify answerable scope in prompt",
        "prompt_defect": "Improve role/behavior instructions",
        "wrong_answer": "Adjust retrieval + add topic guidance",
        "none": "No action needed",
    }

    for cat, count in sorted(failure_summary.items(), key=lambda x: x[1], reverse=True):
        table.add_row(cat, str(count), actions.get(cat, "Review manually"))

    console.print(table)


def _print_changes(changes: list[ChangeRecord]):
    if not changes:
        console.print("[yellow]No changes recorded[/yellow]")
        return

    table = Table(title="Changes Applied", show_header=True)
    table.add_column("Field", style="cyan")
    table.add_column("Type")
    table.add_column("Rationale", max_width=60)
    table.add_column("Cases")

    for c in changes:
        table.add_row(
            c.field,
            c.change_type,
            c.rationale[:80],
            ", ".join(c.addresses_cases[:3]) or "general",
        )

    console.print(table)
