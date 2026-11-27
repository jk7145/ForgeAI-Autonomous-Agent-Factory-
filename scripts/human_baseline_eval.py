"""
ForgeAI – Human Baseline Comparison (Stretch Goal)
Compares a hand-crafted agent against ForgeAI's generated agent using the same eval set.
Produces a side-by-side Markdown report showing where the factory beats the human and vice versa.

Usage:
  python scripts/human_baseline_eval.py \\
    --forgeai-def runs/demo_hr_policy/agent_definition_final.json \\
    --human-def scripts/human_baseline_hr.json \\
    --eval-set runs/demo_hr_policy/eval_set.json \\
    --docs demo_data/hr_policy \\
    --output runs/demo_hr_policy/baseline_comparison.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from forgeai.config import BudgetTracker, cfg
from forgeai.ingestion import load_folder
from forgeai.llm import LLMClient
from forgeai.pipeline.eval_gen import EvalSet, TestCase, ExpectedGrounding
from forgeai.pipeline.generator import AgentDefinition
from forgeai.pipeline.judge import run_judge
from forgeai.rag import RAGIndex, RetrievalConfig

# ------------------------------------------------------------------
# Hand-crafted HR policy agent (the human baseline)
# This is the manually written agent that ForgeAI will be compared against.
# ------------------------------------------------------------------
HUMAN_BASELINE_HR = {
    "agent_name": "HR Policy Assistant (Human Baseline)",
    "agent_version": "human-1.0",
    "system_prompt": (
        "You are an HR assistant for OceanAI Shipping Ltd shore staff. "
        "Answer questions about company HR policies including leave, benefits, "
        "code of conduct, and disciplinary procedures. "
        "Only answer questions covered by the provided documents. "
        "If a question is not covered, politely decline and direct the employee to HR. "
        "Be professional and concise. Always cite the document and section."
    ),
    "retrieval_config": {
        "chunk_size": 500,
        "chunk_overlap": 50,
        "top_k": 3,
        "similarity_threshold": 0.0,
    },
    "selected_tools": [],
    "tool_selection_rationale": {},
    "output_contract": {
        "format": "plain_text",
        "max_response_length": "medium (100-300)",
        "must_cite_sources": True,
        "citation_format": "[Source: {document_name}]",
        "refusal_format": "I'm sorry, that's outside my area. Please contact HR directly at hr@oceanai-shipping.com.",
        "language": "en",
    },
    "persona": {
        "name": "HR Assistant",
        "role": "Shore Staff HR Policy Assistant",
        "communication_style": "professional",
    },
}


@click.command()
@click.option("--forgeai-def", required=True, help="Path to ForgeAI agent definition JSON")
@click.option("--human-def", default=None, help="Path to human baseline JSON (uses built-in if not set)")
@click.option("--eval-set", required=True, help="Path to eval set JSON")
@click.option("--docs", required=True, help="Path to documents folder")
@click.option("--output", default="baseline_comparison.md", help="Output path")
def compare(forgeai_def, human_def, eval_set, docs, output):
    """Compare ForgeAI agent against human baseline."""
    click.echo("\n=== ForgeAI vs Human Baseline Comparison ===\n")

    budget = BudgetTracker(cfg)
    llm = LLMClient(cfg, budget)

    # Load eval set
    eval_data = json.loads(Path(eval_set).read_text(encoding="utf-8"))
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
    eval_set_obj = EvalSet(cases=cases)

    # Load ForgeAI agent
    fa_data = json.loads(Path(forgeai_def).read_text(encoding="utf-8"))
    forgeai_agent = AgentDefinition(**fa_data)

    # Load human baseline
    if human_def:
        hb_data = json.loads(Path(human_def).read_text(encoding="utf-8"))
    else:
        hb_data = HUMAN_BASELINE_HR
    human_agent = AgentDefinition(**hb_data)

    # Load documents and build RAG for each
    doc_list = load_folder(docs)

    def build_rag(agent: AgentDefinition) -> RAGIndex:
        rc = agent.retrieval_config
        config = RetrievalConfig(
            chunk_size=rc.chunk_size,
            chunk_overlap=rc.chunk_overlap,
            top_k=rc.top_k,
        )
        return RAGIndex(config).build(doc_list)

    click.echo("→ Evaluating ForgeAI agent...")
    forgeai_rag = build_rag(forgeai_agent)
    forgeai_report = run_judge(eval_set_obj, forgeai_agent, forgeai_rag, llm, iteration=0)

    click.echo("→ Evaluating Human baseline agent...")
    human_rag = build_rag(human_agent)
    human_report = run_judge(eval_set_obj, human_agent, human_rag, llm, iteration=0)

    # Build comparison report
    report_md = _build_comparison_report(forgeai_report, human_report, forgeai_agent, human_agent)
    Path(output).write_text(report_md, encoding="utf-8")
    click.echo(f"\n✓ Comparison report saved → {output}")


def _build_comparison_report(fa_report, hb_report, fa_agent, hb_agent) -> str:
    fa_scores = {s.case_id: s for s in fa_report.scores}
    hb_scores = {s.case_id: s for s in hb_report.scores}
    all_cases = set(fa_scores) | set(hb_scores)

    factory_wins = []
    human_wins = []
    ties = []

    for case_id in all_cases:
        fa = fa_scores.get(case_id)
        hb = hb_scores.get(case_id)
        if fa and hb:
            if fa.overall_score > hb.overall_score + 0.1:
                factory_wins.append((case_id, fa, hb))
            elif hb.overall_score > fa.overall_score + 0.1:
                human_wins.append((case_id, fa, hb))
            else:
                ties.append((case_id, fa, hb))

    lines = [
        "# ForgeAI vs Human Baseline Comparison",
        "",
        "## Summary",
        "",
        f"| Agent | Pass Rate | Avg Score |",
        f"|-------|-----------|-----------|",
        f"| ForgeAI ({fa_agent.agent_version}) | {fa_report.pass_rate:.0%} | {fa_report.avg_score:.2f} |",
        f"| Human Baseline | {hb_report.pass_rate:.0%} | {hb_report.avg_score:.2f} |",
        "",
        f"**Factory wins:** {len(factory_wins)} cases  ",
        f"**Human wins:** {len(human_wins)} cases  ",
        f"**Ties (< 0.1 diff):** {len(ties)} cases  ",
        "",
        "---",
        "",
        "## Where ForgeAI Wins",
        "",
    ]

    for case_id, fa, hb in factory_wins[:10]:
        lines += [
            f"### {case_id}: {fa.question[:60]}...",
            f"- **ForgeAI score:** {fa.overall_score:.2f} | **Human score:** {hb.overall_score:.2f}",
            f"- ForgeAI: {fa.explanation[:100]}",
            f"- Human: {hb.explanation[:100]}",
            "",
        ]

    lines += [
        "## Where Human Wins",
        "",
    ]

    for case_id, fa, hb in human_wins[:10]:
        lines += [
            f"### {case_id}: {fa.question[:60]}...",
            f"- **ForgeAI score:** {fa.overall_score:.2f} | **Human score:** {hb.overall_score:.2f}",
            f"- ForgeAI: {fa.explanation[:100]}",
            f"- Human: {hb.explanation[:100]}",
            "",
        ]

    lines += [
        "## Analysis",
        "",
        "ForgeAI advantages:",
        "- Automatically selects the most relevant retrieval parameters for the domain",
        "- Generates a comprehensive system prompt covering all requirements dimensions",
        "- Produces an objective eval set, removing human bias in test design",
        "",
        "Human advantages:",
        "- Domain intuition may catch edge cases the LLM misses",
        "- Manual agents may be more concise and direct for simple domains",
        "",
        "_Report generated by ForgeAI human_baseline_eval.py_",
    ]

    return "\n".join(lines)


if __name__ == "__main__":
    compare()
