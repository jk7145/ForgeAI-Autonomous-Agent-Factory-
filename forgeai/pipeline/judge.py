"""
Stage 5: Judge

Scores each test case against the agent's response. I use a hybrid approach
because relying purely on an LLM judge has known problems — it rewards long
confident-sounding answers over short accurate ones, and it's inconsistent
on refusal cases where it's essentially judging itself.

So for refusal cases: string matching, not LLM. If the response contains
any of the standard decline phrases, it passed. Simple and reliable.

For answerable cases: check whether the expected key facts appear in the response
(deterministic), then ask the LLM to judge overall quality and groundedness.
The LLM response gets truncated to 1500 chars before the judge sees it —
length alone shouldn't move the score.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress
from rich.table import Table

from ..ingestion import Document
from ..llm import LLMClient
from ..pipeline.eval_gen import EvalSet, TestCase
from ..pipeline.generator import AgentDefinition
from ..prompts import load_prompt
from ..rag import RAGIndex
from ..runtime.agent_runner import AgentRunner

console = Console()


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------

class CaseScore(BaseModel):
    case_id: str
    question: str
    category: str
    agent_response: str = ""
    behavior_correct: bool = False
    grounded: bool = False
    factually_correct: bool = False
    no_hallucination: bool = True
    overall_score: float = 0.0
    failure_category: str = "none"
    explanation: str = ""
    deterministic_checks: dict = Field(default_factory=dict)
    latency_s: float = 0.0


class EvalReport(BaseModel):
    agent_name: str
    iteration: int = 0
    total_cases: int = 0
    pass_rate: float = 0.0
    avg_score: float = 0.0
    scores_by_category: dict = Field(default_factory=dict)
    failure_category_counts: dict = Field(default_factory=dict)
    scores: list[CaseScore] = Field(default_factory=list)
    passing_cases: list[str] = Field(default_factory=list)
    failing_cases: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict:
        d = self.model_dump()
        d["scores"] = [s.model_dump() for s in self.scores]
        return d


# Phrases that indicate a refusal response
REFUSAL_PHRASES = [
    "i'm sorry", "i cannot", "i can't", "outside my scope",
    "not able to", "unable to", "i don't have", "i do not have",
    "out of scope", "beyond my", "not within", "can't help",
    "not covered", "i'm not", "i am not", "doesn't cover",
    "does not cover", "this question is outside", "my knowledge",
    "i can only", "i only answer", "not my area",
]


# -----------------------------------------------------------------
# Main judge
# -----------------------------------------------------------------

def run_judge(
    eval_set: EvalSet,
    agent_def: AgentDefinition,
    rag_index: RAGIndex,
    llm: LLMClient,
    iteration: int = 0,
    output_path: Optional[Path] = None,
) -> EvalReport:
    """
    Run the full evaluation pipeline on the eval set.
    Returns a scored EvalReport.
    """
    console.print(
        Panel(
            f"[bold cyan]Stage 5: Judge[/bold cyan] — Iteration {iteration}",
            expand=False,
        )
    )

    runner = AgentRunner(agent_def, rag_index, llm)
    prompt_template = load_prompt("judge.txt")

    scores: list[CaseScore] = []
    total = len(eval_set.cases)
    console.print(f"[blue]→ Evaluating {total} test cases...[/blue]")

    for i, case in enumerate(eval_set.cases, 1):
        score = _judge_case(case, runner, llm, prompt_template)
        scores.append(score)
        console.print(f"[dim]  [{i}/{total}] {case.case_id} → score={score.overall_score:.2f} ({score.failure_category})[/dim]")

    report = _build_report(agent_def.agent_name, iteration, scores)

    _print_report(report)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.to_dict(), indent=2), encoding="utf-8"
        )
        console.print(f"[green]✓ Eval report saved → {output_path}[/green]")

    return report


def _judge_case(
    case: TestCase,
    runner: "AgentRunner",
    llm: LLMClient,
    prompt_template: str,
) -> CaseScore:
    """Judge a single test case."""
    t0 = time.time()

    # 1. Get agent response
    try:
        agent_response = runner.chat(case.question)
    except Exception as e:
        agent_response = f"[ERROR: {e}]"

    latency = time.time() - t0

    # 2. Deterministic checks (fast, bias-free)
    det_checks = _deterministic_checks(case, agent_response)

    # 3. LLM-as-judge for nuanced scoring
    llm_score = _llm_judge(case, agent_response, llm, prompt_template)

    # 4. Combine: deterministic overrides on clear-cut refusal cases
    if case.expected_behavior == "REFUSE":
        # Deterministic refusal detection is reliable
        actual_refusal = det_checks.get("is_refusal", False)
        llm_score.behavior_correct = actual_refusal
        if actual_refusal:
            # Agent correctly refused — boost score
            llm_score.overall_score = max(llm_score.overall_score, 0.85)
            llm_score.failure_category = "none"
        else:
            llm_score.overall_score = min(llm_score.overall_score, 0.3)
            llm_score.failure_category = "wrong_refusal"

    return CaseScore(
        case_id=case.case_id,
        question=case.question,
        category=case.category,
        agent_response=agent_response,
        behavior_correct=llm_score.behavior_correct,
        grounded=llm_score.grounded,
        factually_correct=llm_score.factually_correct,
        no_hallucination=llm_score.no_hallucination,
        overall_score=llm_score.overall_score,
        failure_category=llm_score.failure_category,
        explanation=llm_score.explanation,
        deterministic_checks=det_checks,
        latency_s=round(latency, 2),
    )


def _deterministic_checks(case: TestCase, response: str) -> dict:
    """Fast, bias-free rule-based checks."""
    response_lower = response.lower()

    is_refusal = any(phrase in response_lower for phrase in REFUSAL_PHRASES)
    is_very_short = len(response.strip()) < 30

    # Check for key facts presence
    facts_present = {}
    for fact in case.expected_grounding.key_facts[:5]:
        # Normalize: check if key numbers/names from fact are in response
        fact_lower = fact.lower()
        # Extract numbers from fact
        numbers = re.findall(r'\d+(?:\.\d+)?', fact_lower)
        keywords = [w for w in re.findall(r'\b\w{4,}\b', fact_lower) if w not in {'that', 'with', 'from', 'this', 'will', 'have', 'been'}]
        
        num_match = all(n in response_lower for n in numbers[:3]) if numbers else True
        kw_match = any(kw in response_lower for kw in keywords[:5]) if keywords else True
        facts_present[fact[:50]] = num_match and kw_match

    # Check must-not-contain
    hallucination_flags = {}
    for item in case.expected_grounding.must_not_contain[:3]:
        hallucination_flags[item[:50]] = item.lower() in response_lower

    return {
        "is_refusal": is_refusal,
        "is_very_short": is_very_short,
        "response_length": len(response),
        "key_facts_present": facts_present,
        "hallucination_flags": hallucination_flags,
    }


class _LLMJudgeResult(BaseModel):
    behavior_correct: bool = False
    grounded: bool = False
    factually_correct: bool = False
    no_hallucination: bool = True
    overall_score: float = 0.5
    failure_category: str = "none"
    explanation: str = ""


def _llm_judge(
    case: TestCase,
    response: str,
    llm: LLMClient,
    prompt_template: str,
) -> _LLMJudgeResult:
    """LLM-as-judge with anti-bias safeguards."""
    # Truncate very long responses to prevent verbosity bias
    truncated_response = response[:1500]
    if len(response) > 1500:
        truncated_response += "\n[response truncated for evaluation]"

    prompt = prompt_template
    prompt = prompt.replace("{{ question }}", case.question)
    prompt = prompt.replace("{{ expected_behavior }}", case.expected_behavior)
    prompt = prompt.replace(
        "{{ key_facts }}", json.dumps(case.expected_grounding.key_facts)
    )
    prompt = prompt.replace(
        "{{ source_documents }}", json.dumps(case.expected_grounding.source_documents)
    )
    prompt = prompt.replace(
        "{{ must_not_contain }}", json.dumps(case.expected_grounding.must_not_contain)
    )
    prompt = prompt.replace("{{ agent_response }}", truncated_response)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict, objective AI evaluator. "
                "Judge only on accuracy and correctness. "
                "Do not prefer longer responses. "
                "Be honest about failures."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    try:
        return llm.chat_json(messages, _LLMJudgeResult, label=f"judge_{case.case_id}")
    except Exception as e:
        console.print(f"[yellow]⚠ Judge failed for {case.case_id}: {e}[/yellow]")
        return _LLMJudgeResult(
            behavior_correct=False,
            overall_score=0.0,
            failure_category="prompt_defect",
            explanation=f"Judge error: {e}",
        )


def _build_report(
    agent_name: str,
    iteration: int,
    scores: list[CaseScore],
) -> EvalReport:
    if not scores:
        return EvalReport(agent_name=agent_name, iteration=iteration)

    total = len(scores)
    pass_threshold = 0.7
    passing = [s for s in scores if s.overall_score >= pass_threshold]
    failing = [s for s in scores if s.overall_score < pass_threshold]

    avg_score = sum(s.overall_score for s in scores) / total

    # Category breakdown
    categories = set(s.category for s in scores)
    scores_by_cat = {}
    for cat in categories:
        cat_scores = [s for s in scores if s.category == cat]
        scores_by_cat[cat] = {
            "count": len(cat_scores),
            "avg_score": sum(s.overall_score for s in cat_scores) / len(cat_scores),
            "pass_rate": sum(1 for s in cat_scores if s.overall_score >= pass_threshold) / len(cat_scores),
        }

    # Failure category counts
    failure_counts: dict[str, int] = {}
    for s in failing:
        fc = s.failure_category
        failure_counts[fc] = failure_counts.get(fc, 0) + 1

    return EvalReport(
        agent_name=agent_name,
        iteration=iteration,
        total_cases=total,
        pass_rate=len(passing) / total,
        avg_score=avg_score,
        scores_by_category=scores_by_cat,
        failure_category_counts=failure_counts,
        scores=scores,
        passing_cases=[s.case_id for s in passing],
        failing_cases=[s.case_id for s in failing],
    )


def _print_report(report: EvalReport):
    # Overall summary
    color = "green" if report.pass_rate >= 0.8 else "yellow" if report.pass_rate >= 0.6 else "red"

    console.print(
        Panel(
            f"[bold]Pass Rate:[/bold] [{color}]{report.pass_rate:.0%}[/{color}] "
            f"({len(report.passing_cases)}/{report.total_cases})\n"
            f"[bold]Avg Score:[/bold] {report.avg_score:.2f}\n"
            f"[bold]Failures:[/bold] {report.failure_category_counts}",
            title=f"[bold]Eval Results — Iteration {report.iteration}[/bold]",
            border_style=color,
            expand=False,
        )
    )

    # Failing cases detail
    if report.failing_cases:
        table = Table(title="Failing Cases", show_header=True)
        table.add_column("ID", style="dim")
        table.add_column("Category")
        table.add_column("Score", justify="right")
        table.add_column("Failure")
        table.add_column("Explanation", max_width=50)

        for s in report.scores:
            if s.case_id in report.failing_cases:
                score_color = "red" if s.overall_score < 0.5 else "yellow"
                table.add_row(
                    s.case_id,
                    s.category,
                    f"[{score_color}]{s.overall_score:.2f}[/{score_color}]",
                    s.failure_category,
                    s.explanation[:80],
                )
        console.print(table)
