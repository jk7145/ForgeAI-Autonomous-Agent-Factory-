"""
ForgeAI Pipeline – Stage 4: Eval Generator
Auto-creates ≥20 test cases from documents:
- Answerable questions (with grounding: source doc + key facts)
- Refusal questions (out-of-scope)
- Edge cases (ambiguous, multi-doc, numerical)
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
from ..pipeline.generator import AgentDefinition
from ..pipeline.intake import RequirementsDocument
from ..prompts import load_prompt

console = Console()


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------

class ExpectedGrounding(BaseModel):
    source_documents: list[str] = Field(default_factory=list)
    key_facts: list[str] = Field(default_factory=list)
    must_not_contain: list[str] = Field(default_factory=list)


class TestCase(BaseModel):
    case_id: str
    category: str = "answerable"      # answerable | refusal | edge
    question: str
    expected_behavior: str = "ANSWER"  # ANSWER | REFUSE
    expected_grounding: ExpectedGrounding = Field(default_factory=ExpectedGrounding)
    difficulty: str = "medium"         # easy | medium | hard
    notes: str = ""


class EvalSet(BaseModel):
    cases: list[TestCase] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    def by_category(self, category: str) -> list[TestCase]:
        return [c for c in self.cases if c.category == category]

    def summary(self) -> dict:
        return {
            "total": len(self.cases),
            "answerable": len(self.by_category("answerable")),
            "refusal": len(self.by_category("refusal")),
            "edge": len(self.by_category("edge")),
        }


# -----------------------------------------------------------------
# Main eval generator
# -----------------------------------------------------------------

def run_eval_generator(
    agent_def: AgentDefinition,
    requirements: RequirementsDocument,
    docs: list[Document],
    llm: LLMClient,
    output_path: Optional[Path] = None,
    min_cases: int = 20,
) -> EvalSet:
    """
    Generate a comprehensive evaluation test set from the documents.
    """
    console.print(Panel("[bold cyan]Stage 4: Eval Generator[/bold cyan]", expand=False))

    # Build full corpus for LLM (truncate to keep prompts manageable for small models)
    corpus_parts = []
    per_doc_limit = 1500  # keep total corpus under ~9000 chars for 6 docs
    for doc in docs:
        content = doc.content[:per_doc_limit]
        if len(doc.content) > per_doc_limit:
            content += f"\n... [truncated, {len(doc.content)} total chars]"
        corpus_parts.append(f"=== Document: {doc.title} ({doc.doc_type}) ===\n{content}")
    full_corpus = "\n\n".join(corpus_parts)

    # Build slim prompt variables (small-model friendly — no full JSON dumps)
    requirements_summary = (
        f"Domain: {requirements.domain}\n"
        f"Must answer: {', '.join(requirements.must_answer_topics[:8])}\n"
        f"Must refuse: {', '.join(requirements.must_refuse_topics[:5])}\n"
        f"Audience: {requirements.audience}\n"
        f"Tone: {requirements.tone}"
    )

    prompt_template = load_prompt("eval_generator.txt")
    prompt_text = prompt_template.replace("{{ agent_name }}", agent_def.agent_name)
    prompt_text = prompt_text.replace("{{ agent_domain }}", requirements.domain)
    prompt_text = prompt_text.replace("{{ requirements_summary }}", requirements_summary)
    prompt_text = prompt_text.replace("{{ full_corpus }}", full_corpus)

    console.print(f"[blue]→ Generating ≥{min_cases} test cases from {len(docs)} documents...[/blue]")

    messages = [
        {
            "role": "system",
            "content": (
                "You are a QA engineer. Generate test cases as a JSON array. "
                "Output ONLY valid JSON — no markdown fences, no explanations, just the array."
            ),
        },
        {"role": "user", "content": prompt_text},
    ]

    # The LLM returns a list, not a dict — handle both
    raw = llm.chat(messages, label="eval_generation", temperature=0.3, max_tokens=3000)
    cases_data = _parse_cases_response(raw)

    if not cases_data:
        console.print("[yellow]⚠ Primary eval generation returned no cases, retrying with simplified prompt...[/yellow]")
        cases_data = _retry_simplified(agent_def, requirements, docs, llm)

    # Build EvalSet
    cases = []
    for i, case_data in enumerate(cases_data):
        try:
            # Ensure case_id
            if not case_data.get("case_id"):
                case_data["case_id"] = f"tc_{i+1:03d}"
            # Ensure expected_grounding is a dict
            if isinstance(case_data.get("expected_grounding"), dict):
                eg = ExpectedGrounding(**case_data["expected_grounding"])
            else:
                eg = ExpectedGrounding()
            cases.append(TestCase(
                case_id=case_data.get("case_id", f"tc_{i+1:03d}"),
                category=case_data.get("category", "answerable"),
                question=case_data.get("question", ""),
                expected_behavior=case_data.get("expected_behavior", "ANSWER"),
                expected_grounding=eg,
                difficulty=case_data.get("difficulty", "medium"),
                notes=case_data.get("notes", ""),
            ))
        except Exception as e:
            console.print(f"[yellow]⚠ Skipped malformed case: {e}[/yellow]")

    # Warn if below minimum
    if len(cases) < min_cases:
        console.print(
            f"[yellow]⚠ Generated {len(cases)} cases (target: {min_cases}). "
            "Consider adding more documents for better coverage.[/yellow]"
        )

    eval_set = EvalSet(
        cases=cases,
        metadata={
            "generated_for": agent_def.agent_name,
            "total_cases": len(cases),
            "documents_used": [d.title for d in docs],
            "generation_prompt": "eval_generator.txt",
        },
    )

    _report_eval_set(eval_set)

    # Save
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                {"metadata": eval_set.metadata, "cases": [c.model_dump() for c in eval_set.cases]},
                indent=2,
            ),
            encoding="utf-8",
        )
        console.print(f"[green]✓ Eval set saved → {output_path}[/green]")

    return eval_set


def _parse_cases_response(raw: str) -> list[dict]:
    """Extract a list of test case dicts from the LLM response."""
    from ..llm import LLMClient
    extracted = LLMClient._extract_json(raw)
    if isinstance(extracted, list):
        return extracted
    if isinstance(extracted, dict) and "cases" in extracted:
        return extracted["cases"]
    return []


def _retry_simplified(
    agent_def: AgentDefinition,
    requirements: RequirementsDocument,
    docs: list[Document],
    llm: LLMClient,
) -> list[dict]:
    """Fallback: generate fewer cases with a compact few-shot prompt."""
    topics = requirements.must_answer_topics[:5]
    refuse_topics = requirements.must_refuse_topics[:3]
    doc_names = [d.title for d in docs]

    # Compact corpus
    corpus_parts = []
    for doc in docs:
        snippet = doc.content[:800]
        corpus_parts.append(f"[{doc.title}]: {snippet}")
    corpus = "\n".join(corpus_parts)

    simplified = (
        f"Generate 20 test cases for a '{requirements.domain}' AI agent as a JSON array.\n"
        f"Documents: {', '.join(doc_names)}\n"
        f"Must-answer topics: {', '.join(topics)}\n"
        f"Must-refuse topics: {', '.join(refuse_topics)}\n\n"
        f"Key document content:\n{corpus[:3000]}\n\n"
        "Return ONLY a JSON array. Use this exact format for each item:\n"
        '{"case_id":"tc_001","category":"answerable","question":"...","expected_behavior":"ANSWER",'
        '"expected_grounding":{"source_documents":["doc_name"],"key_facts":["fact"],"must_not_contain":[]},'
        '"difficulty":"easy","notes":""}\n\n'
        "Include: 12 answerable, 5 refusal, 3 edge cases.\n"
        "Output ONLY the JSON array, no other text."
    )
    messages = [
        {"role": "system", "content": "Output ONLY a JSON array of test cases. No markdown. No explanations."},
        {"role": "user", "content": simplified},
    ]
    raw = llm.chat(messages, label="eval_generation_retry", temperature=0.3, max_tokens=3000)
    return _parse_cases_response(raw)


def _report_eval_set(eval_set: EvalSet):
    summary = eval_set.summary()
    table = Table(title="Eval Set Summary", show_header=True)
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right")

    table.add_row("Answerable", str(summary["answerable"]))
    table.add_row("Refusal", str(summary["refusal"]))
    table.add_row("Edge Cases", str(summary["edge"]))
    table.add_row("[bold]Total[/bold]", f"[bold]{summary['total']}[/bold]")

    console.print(table)
    console.print(f"[green]✓ Eval set generated: {summary['total']} cases[/green]")
