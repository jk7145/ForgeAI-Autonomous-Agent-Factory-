"""
Stage 1 & 2: Intake Interviewer + Groundability Guard

The intake stage does two things. First it figures out what the agent needs to
do based on the brief and the documents. Then it checks whether the documents
actually support what the brief is asking for.

The groundability check is the important one. If someone asks for an agent that
explains legal procedures but only provides a one-page policy summary, the factory
should catch that before generating anything — not ship an agent that makes stuff up.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from ..ingestion import Document, summarize_folder
from ..llm import LLMClient
from ..prompts import load_prompt

console = Console()


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------

class GroundabilityAssessment(BaseModel):
    groundable_topics: list[str] = Field(default_factory=list)
    ungroundable_topics: list[str] = Field(default_factory=list)
    groundability_score: float = 0.5
    groundability_verdict: str = "PASS"  # PASS | WARN | FAIL
    groundability_notes: str = ""


class RequirementsDocument(BaseModel):
    scope: str = ""
    audience: str = ""
    tone: str = "professional"
    domain: str = ""
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    groundability_assessment: GroundabilityAssessment = Field(
        default_factory=GroundabilityAssessment
    )
    clarifying_questions: list[str] = Field(default_factory=list)
    document_coverage_notes: str = ""


# -----------------------------------------------------------------
# Main intake function
# -----------------------------------------------------------------

def run_intake(
    brief: str,
    docs: list[Document],
    llm: LLMClient,
    unattended: bool = False,
    output_path: Optional[Path] = None,
) -> RequirementsDocument:
    """
    Run the full intake pipeline:
    1. Analyze brief + docs with LLM
    2. Ask clarifying questions (interactive) or skip (unattended)
    3. Check groundability
    4. Return structured RequirementsDocument
    """
    console.print(Panel("[bold cyan]Stage 1: Intake Interviewer[/bold cyan]", expand=False))

    doc_summary = summarize_folder(docs)
    
    # Prepare document excerpts for prompt
    excerpts = []
    for doc in docs[:5]:  # limit to 5 docs for prompt size
        excerpt = doc.content[:500].replace("\n", " ").strip()
        excerpts.append(f"[{doc.title}]: {excerpt}...")
    doc_excerpts = "\n".join(excerpts)

    # Step 1: Initial requirements draft
    console.print("[blue]→ Analyzing brief and documents...[/blue]")

    prompt_template = load_prompt("intake.txt")
    prompt_text = prompt_template.replace("{{ brief }}", brief)
    prompt_text = prompt_text.replace("{{ document_summary }}", doc_summary)

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert AI systems analyst. "
                "Analyze the brief and documents carefully to produce a structured requirements document."
            ),
        },
        {"role": "user", "content": prompt_text},
    ]

    requirements = llm.chat_json(messages, RequirementsDocument, label="intake_analysis")
    console.print(f"[green]✓ Initial requirements drafted[/green]")

    # Step 2: Groundability check
    _report_groundability(requirements.groundability_assessment)

    if requirements.groundability_assessment.groundability_verdict == "FAIL":
        console.print(
            Panel(
                "[red bold]⚠ GROUNDABILITY FAIL[/red bold]\n\n"
                "The brief requests topics the documents cannot support.\n"
                f"Ungroundable topics: {requirements.groundability_assessment.ungroundable_topics}\n\n"
                "The factory will NOT generate an agent that would hallucinate these gaps.\n"
                "Consider: (a) add relevant documents, or (b) narrow the brief scope.",
                title="Groundability Guard",
                border_style="red",
            )
        )
        if not unattended:
            choice = Prompt.ask(
                "Proceed with restricted scope? (yes/no)", default="no"
            ).strip().lower()
            if choice != "yes":
                raise RuntimeError("Intake aborted: groundability failure")
        else:
            console.print("[yellow]Unattended mode: proceeding with groundability warnings flagged.[/yellow]")

    # Step 3: Clarifying questions (skip in unattended mode)
    if requirements.clarifying_questions and not unattended:
        requirements = _ask_clarifying_questions(requirements, brief, doc_summary, llm)
    elif requirements.clarifying_questions and unattended:
        console.print(
            f"[yellow]Unattended mode: skipping {len(requirements.clarifying_questions)} "
            f"clarifying questions[/yellow]"
        )
        requirements.clarifying_questions = []

    # Step 4: Save requirements document
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(requirements.model_dump(), indent=2), encoding="utf-8"
        )
        console.print(f"[green]✓ Requirements saved → {output_path}[/green]")

    console.print(
        Panel(
            f"[bold]Scope:[/bold] {requirements.scope}\n"
            f"[bold]Audience:[/bold] {requirements.audience}\n"
            f"[bold]Domain:[/bold] {requirements.domain}\n"
            f"[bold]Must-Answer Topics:[/bold] {len(requirements.must_answer_topics)}\n"
            f"[bold]Must-Refuse Topics:[/bold] {len(requirements.must_refuse_topics)}\n"
            f"[bold]Groundability:[/bold] {requirements.groundability_assessment.groundability_verdict} "
            f"({requirements.groundability_assessment.groundability_score:.0%})",
            title="[green]✓ Requirements Complete[/green]",
            expand=False,
        )
    )

    return requirements


def _report_groundability(assessment: GroundabilityAssessment):
    color = {"PASS": "green", "WARN": "yellow", "FAIL": "red"}.get(
        assessment.groundability_verdict, "white"
    )
    console.print(
        Panel(
            f"[bold]Score:[/bold] {assessment.groundability_score:.0%} "
            f"→ [{color}]{assessment.groundability_verdict}[/{color}]\n"
            f"[bold]Notes:[/bold] {assessment.groundability_notes}\n"
            f"[bold]Groundable:[/bold] {', '.join(assessment.groundable_topics[:3]) or 'None listed'}\n"
            f"[bold]Ungroundable:[/bold] {', '.join(assessment.ungroundable_topics) or 'None'}",
            title="Stage 2: Groundability Guard",
            border_style=color,
            expand=False,
        )
    )


def _ask_clarifying_questions(
    requirements: RequirementsDocument,
    brief: str,
    doc_summary: str,
    llm: LLMClient,
) -> RequirementsDocument:
    """Interactive CLI dialogue: show questions, collect answers, update requirements."""
    console.print(
        Panel(
            "[bold]I have a few clarifying questions before proceeding.[/bold]\n"
            "Press Enter to skip any question.",
            title="Clarifying Questions",
            border_style="cyan",
            expand=False,
        )
    )

    qa_pairs = []
    for i, question in enumerate(requirements.clarifying_questions[:5], 1):
        console.print(f"\n[cyan]Q{i}:[/cyan] {question}")
        answer = Prompt.ask("[bold]Your answer[/bold]", default="(no answer)").strip()
        if answer and answer != "(no answer)":
            qa_pairs.append({"question": question, "answer": answer})

    if not qa_pairs:
        requirements.clarifying_questions = []
        return requirements

    # Update requirements with answers
    qa_text = "\n".join(
        f"Q: {qa['question']}\nA: {qa['answer']}" for qa in qa_pairs
    )
    prompt_template = load_prompt("clarification.txt")
    prompt_text = prompt_template.replace("{{ brief }}", brief)
    prompt_text = prompt_text.replace("{{ qa_pairs }}", qa_text)
    prompt_text = prompt_text.replace(
        "{{ previous_requirements }}",
        json.dumps(requirements.model_dump(), indent=2),
    )

    messages = [
        {
            "role": "system",
            "content": "You are an expert AI systems analyst updating requirements based on user answers.",
        },
        {"role": "user", "content": prompt_text},
    ]

    updated = llm.chat_json(messages, RequirementsDocument, label="intake_clarification")
    console.print("[green]✓ Requirements updated with your answers[/green]")
    return updated
