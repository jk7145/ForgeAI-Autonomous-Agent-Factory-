"""
ForgeAI – Generic Agent Runner (Requirement 8)
Loads any agent_definition.json and runs it as a conversational agent.
Handles:
- RAG retrieval + context injection
- Tool dispatch (from selected_tools)
- Multi-turn conversation history
- Output contract enforcement
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from rich.console import Console

from ..llm import LLMClient
from ..pipeline.generator import AgentDefinition
from ..rag import RAGIndex
from ..tools.registry import dispatch_tool

console = Console()


class AgentRunner:
    """
    Generic runtime for any ForgeAI-produced agent definition.
    Supports single-turn (eval) and multi-turn (interactive chat) modes.
    """

    def __init__(
        self,
        agent_def: AgentDefinition,
        rag_index: RAGIndex,
        llm: LLMClient,
    ):
        self.agent_def = agent_def
        self.rag_index = rag_index
        self.llm = llm
        self._history: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, user_message: str, reset_history: bool = False) -> str:
        """
        Single-turn or multi-turn chat with the agent.
        Returns the agent's response as a string.
        """
        if reset_history:
            self._history = []

        # 1. Retrieve relevant chunks
        context_chunks = self.rag_index.retrieve(
            user_message, top_k=self.agent_def.retrieval_config.top_k
        )
        context = self._format_context(context_chunks)

        # 2. Build messages
        messages = self._build_messages(user_message, context)

        # 3. Check if tools are needed (simple keyword-based tool trigger)
        tool_result = self._maybe_invoke_tool(user_message)

        if tool_result:
            # Inject tool result into context
            tool_msg = f"\n\n[Tool Result]\n{json.dumps(tool_result, indent=2)}"
            messages[-1]["content"] += tool_msg

        # 4. Call LLM
        response = self.llm.chat(
            messages,
            label=f"agent_chat",
            temperature=0.3,
        )

        # 5. Update history
        self._history.append({"role": "user", "content": user_message})
        self._history.append({"role": "assistant", "content": response})

        return response

    def reset(self):
        """Clear conversation history."""
        self._history = []

    # ------------------------------------------------------------------
    # Static loader
    # ------------------------------------------------------------------

    @classmethod
    def from_definition_file(
        cls,
        definition_path: str | Path,
        docs_folder: str | Path,
        llm: Optional[LLMClient] = None,
    ) -> "AgentRunner":
        """
        Load an agent from a saved definition file and document folder.
        Rebuilds the RAG index automatically.
        """
        from ..ingestion import load_folder
        from ..rag import RAGIndex, RetrievalConfig
        from ..config import cfg
        from ..llm import LLMClient as _LLMClient

        path = Path(definition_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        agent_def = AgentDefinition(**data)

        rc = agent_def.retrieval_config
        rag_config = RetrievalConfig(
            chunk_size=rc.chunk_size,
            chunk_overlap=rc.chunk_overlap,
            top_k=rc.top_k,
        )

        docs = load_folder(docs_folder)
        rag_index = RAGIndex(rag_config).build(docs)

        if llm is None:
            llm = _LLMClient()

        return cls(agent_def, rag_index, llm)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_messages(self, user_message: str, context: str) -> list[dict]:
        """Construct the messages list with system prompt, context, and history."""
        output_contract = self.agent_def.output_contract
        
        # Build enriched system prompt with context
        system_content = self.agent_def.system_prompt

        if context:
            system_content += (
                f"\n\n---\n"
                f"RETRIEVED CONTEXT (use this to answer the user's question):\n\n"
                f"{context}\n"
                f"---\n\n"
                f"Answer ONLY based on the retrieved context above. "
                f"If the context does not contain the answer, say so explicitly."
            )

        if output_contract.must_cite_sources:
            system_content += (
                f"\n\nCITATION REQUIREMENT: Always cite your sources using the format: "
                f"{output_contract.citation_format}"
            )

        messages = [{"role": "system", "content": system_content}]

        # Add recent conversation history (last 6 turns max to keep context manageable)
        for msg in self._history[-6:]:
            messages.append(msg)

        messages.append({"role": "user", "content": user_message})
        return messages

    def _format_context(self, chunks) -> str:
        """Format retrieved chunks for injection into the system prompt."""
        if not chunks:
            return ""

        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[{i}] Source: {chunk.source_doc}\n{chunk.text}"
            )
        return "\n\n".join(parts)

    def _maybe_invoke_tool(self, user_message: str) -> Optional[dict]:
        """
        Simple keyword-based tool detection and invocation.
        Only invokes tools that are in the agent's selected_tools list.
        """
        if not self.agent_def.selected_tools:
            return None

        message_lower = user_message.lower()

        # Date tool
        if "current_date" in self.agent_def.selected_tools:
            if any(kw in message_lower for kw in ["today", "date", "day", "what day", "current date"]):
                try:
                    return dispatch_tool("current_date", {})
                except Exception:
                    pass

        # Calculator
        if "calculator" in self.agent_def.selected_tools:
            import re
            if any(kw in message_lower for kw in ["calculate", "compute", "how much", "total", "price", "cost"]):
                # Try to extract a math expression
                expr_match = re.search(r'[\d\s\+\-\*\/\(\)\.]+', user_message)
                if expr_match:
                    expr = expr_match.group(0).strip()
                    if len(expr) > 2 and any(op in expr for op in ['+', '-', '*', '/']):
                        try:
                            return dispatch_tool("calculator", {"expression": expr})
                        except Exception:
                            pass

        # Weather (only if explicitly requested)
        if "weather_api" in self.agent_def.selected_tools:
            if any(kw in message_lower for kw in ["weather", "temperature", "forecast", "rain", "wind"]):
                # Try to extract city name
                import re
                city_match = re.search(r'(?:weather|temperature|forecast)\s+(?:in|at|for)?\s+([A-Za-z\s]+)', 
                                       user_message, re.IGNORECASE)
                if city_match:
                    city = city_match.group(1).strip()
                    try:
                        return dispatch_tool("weather_api", {"city": city})
                    except Exception:
                        pass

        # CSV lookup — handled contextually (the retrieval already covers CSV content)
        # Direct tool call not needed for most CSV cases

        return None


# ------------------------------------------------------------------
# Interactive CLI chat loop
# ------------------------------------------------------------------

def run_interactive_chat(runner: AgentRunner):
    """
    Run an interactive CLI chat session with the agent.
    Type 'quit', 'exit', or 'bye' to end the session.
    """
    console.print(
        f"\n[bold green]{'='*60}[/bold green]\n"
        f"[bold]{runner.agent_def.agent_name}[/bold]\n"
        f"[dim]{runner.agent_def.persona.role}[/dim]\n"
        f"[bold green]{'='*60}[/bold green]"
    )
    console.print("[dim]Type 'quit' to exit, 'reset' to clear history[/dim]\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in {"quit", "exit", "bye", "q"}:
            console.print("[dim]Goodbye![/dim]")
            break

        if user_input.lower() == "reset":
            runner.reset()
            console.print("[dim]Conversation history cleared.[/dim]")
            continue

        try:
            response = runner.chat(user_input)
            console.print(f"\n[bold cyan]{runner.agent_def.persona.name}:[/bold cyan] {response}\n")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
