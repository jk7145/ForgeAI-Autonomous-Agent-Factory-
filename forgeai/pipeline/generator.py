"""
ForgeAI Pipeline – Stage 3: Agent Generator
Produces a complete declarative agent definition from requirements + documents.
Stretch: Prompt Tournament (generates 2 candidates, picks the better one via eval).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field
from rich.console import Console
from rich.panel import Panel

from ..ingestion import Document, summarize_folder
from ..llm import LLMClient
from ..pipeline.intake import RequirementsDocument
from ..prompts import load_prompt
from ..tools.registry import get_tool_descriptions, validate_selected_tools

console = Console()


# -----------------------------------------------------------------
# Schema
# -----------------------------------------------------------------

class RetrievalConfigSchema(BaseModel):
    chunk_size: int = 400
    chunk_overlap: int = 80
    top_k: int = 5
    similarity_threshold: float = 0.0


class OutputContract(BaseModel):
    format: str = "markdown"
    max_response_length: str = "medium (100-300)"
    must_cite_sources: bool = True
    citation_format: str = "[Source: {document_name}]"
    refusal_format: str = "I'm sorry, that question is outside my scope. I can only assist with {domain} topics."
    language: str = "en"


class AgentPersona(BaseModel):
    name: str = "Agent"
    role: str = ""
    communication_style: str = "professional and helpful"


class AgentDefinition(BaseModel):
    agent_name: str
    agent_version: str = "1.0"
    system_prompt: str
    retrieval_config: RetrievalConfigSchema = Field(default_factory=RetrievalConfigSchema)
    selected_tools: list[str] = Field(default_factory=list)
    tool_selection_rationale: dict = Field(default_factory=dict)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    persona: AgentPersona = Field(default_factory=AgentPersona)


# -----------------------------------------------------------------
# Main generator
# -----------------------------------------------------------------

def run_generator(
    requirements: RequirementsDocument,
    docs: list[Document],
    llm: LLMClient,
    output_path: Optional[Path] = None,
    prompt_tournament: bool = False,
) -> AgentDefinition:
    """
    Generate a complete agent definition from requirements + documents.
    
    If prompt_tournament=True, generates 2 candidate prompts and returns
    both for later tournament evaluation (stretch goal).
    """
    console.print(Panel("[bold cyan]Stage 3: Agent Generator[/bold cyan]", expand=False))

    doc_summary = summarize_folder(docs)

    # Build document excerpts for context (keep short for small models)
    excerpts = []
    for doc in docs[:6]:
        excerpt = doc.content[:400].replace("\n", " ").strip()
        excerpts.append(f"[{doc.title}]\n{excerpt}...")
    doc_excerpts = "\n\n".join(excerpts)

    tool_desc = get_tool_descriptions()
    req_json = json.dumps(requirements.model_dump(), indent=2)

    prompt_template = load_prompt("agent_generator.txt")
    prompt_text = prompt_template.replace("{{ requirements }}", req_json)
    prompt_text = prompt_text.replace("{{ document_summary }}", doc_summary)
    prompt_text = prompt_text.replace("{{ document_excerpts }}", doc_excerpts)
    prompt_text = prompt_text.replace("{{ tool_descriptions }}", tool_desc)

    console.print("[blue]→ Generating agent definition...[/blue]")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert AI agent architect. "
                "Design a precise, well-scoped agent that answers only what it can ground in the provided documents."
            ),
        },
        {"role": "user", "content": prompt_text},
    ]

    agent_def = llm.chat_json(messages, AgentDefinition, label="agent_generation")

    # Validate tool selection
    valid_tools, unknown_tools = validate_selected_tools(agent_def.selected_tools)
    if unknown_tools:
        console.print(f"[yellow]⚠ Unknown tools removed: {unknown_tools}[/yellow]")
        agent_def.selected_tools = valid_tools

    _report_agent_definition(agent_def, requirements)

    # Prompt tournament (stretch goal)
    if prompt_tournament:
        agent_def = _run_prompt_tournament(
            agent_def, requirements, docs, llm, prompt_text
        )

    # Save
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(agent_def.model_dump(), indent=2), encoding="utf-8"
        )
        console.print(f"[green]✓ Agent definition saved → {output_path}[/green]")

    return agent_def


def _report_agent_definition(agent_def: AgentDefinition, requirements: RequirementsDocument):
    console.print(
        Panel(
            f"[bold]Name:[/bold] {agent_def.agent_name}\n"
            f"[bold]Tools:[/bold] {', '.join(agent_def.selected_tools) or 'none'}\n"
            f"[bold]Retrieval:[/bold] chunk={agent_def.retrieval_config.chunk_size}, "
            f"top_k={agent_def.retrieval_config.top_k}\n"
            f"[bold]Output:[/bold] {agent_def.output_contract.format}, "
            f"{agent_def.output_contract.max_response_length}\n"
            f"[bold]Cite Sources:[/bold] {agent_def.output_contract.must_cite_sources}\n"
            f"[bold]System Prompt:[/bold] {len(agent_def.system_prompt)} chars",
            title="[green]✓ Agent Definition Generated[/green]",
            expand=False,
        )
    )


def _run_prompt_tournament(
    base_agent: AgentDefinition,
    requirements: RequirementsDocument,
    docs: list[Document],
    llm: LLMClient,
    original_prompt_text: str,
) -> AgentDefinition:
    """
    Stretch: Generate a second candidate prompt and store both.
    The eval stage will pick the winner.
    Returns the base agent with a 'tournament_candidates' field injected.
    """
    console.print("[blue]→ Prompt Tournament: generating alternative candidate...[/blue]")

    alt_prompt_text = (
        original_prompt_text
        + "\n\nIMPORTANT: Generate a DIFFERENT system prompt style than you would normally. "
        "If your default is formal, try concise and direct. Vary the tone and instruction structure significantly."
    )

    messages = [
        {
            "role": "system",
            "content": "You are an expert AI agent architect generating an ALTERNATIVE agent definition.",
        },
        {"role": "user", "content": alt_prompt_text},
    ]

    try:
        alt_agent = llm.chat_json(messages, AgentDefinition, label="tournament_candidate_2")
        valid_tools, _ = validate_selected_tools(alt_agent.selected_tools)
        alt_agent.selected_tools = valid_tools
        alt_agent.agent_version = "1.0-alt"

        console.print("[green]✓ Tournament candidate 2 generated[/green]")

        # Return base; tournament winner picked during eval
        base_agent.__dict__["_tournament_candidate"] = alt_agent
    except Exception as e:
        console.print(f"[yellow]Tournament candidate 2 failed: {e}[/yellow]")

    return base_agent
