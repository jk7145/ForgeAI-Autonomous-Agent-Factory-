"""
ForgeAI – Tool Registry
Defines the full tool catalog and provides:
- Descriptions for LLM-based tool selection
- Safe dispatch: look up and call a tool handler by name
"""
from __future__ import annotations

from typing import Any

from .calculator import TOOL_SCHEMA as CALCULATOR
from .csv_lookup import TOOL_SCHEMA as CSV_LOOKUP
from .current_date import TOOL_SCHEMA as CURRENT_DATE
from .weather_api import TOOL_SCHEMA as WEATHER_API

# -----------------------------------------------------------------
# Full tool registry: each entry is a schema dict with a 'handler'
# key pointing to the Python function.
# -----------------------------------------------------------------
ALL_TOOLS: dict[str, dict] = {
    "current_date": CURRENT_DATE,
    "calculator": CALCULATOR,
    "csv_lookup": CSV_LOOKUP,
    "weather_api": WEATHER_API,
}


def get_tool_descriptions() -> str:
    """
    Returns a formatted string listing all available tools and their descriptions.
    Used in LLM prompts for tool selection.
    """
    lines = ["Available tools in the registry:\n"]
    for name, schema in ALL_TOOLS.items():
        lines.append(f"  - **{name}**: {schema['description']}")
    return "\n".join(lines)


def get_tool_schemas_for_prompt() -> str:
    """
    Returns a JSON-schema-like description of each tool for use in
    system prompts when asking the model to select tools.
    """
    import json
    schemas = []
    for name, schema in ALL_TOOLS.items():
        schemas.append({
            "name": name,
            "description": schema["description"],
            "parameters": schema.get("parameters", {}),
        })
    return json.dumps(schemas, indent=2)


def dispatch_tool(tool_name: str, arguments: dict) -> Any:
    """
    Safely dispatch a tool call by name.
    
    Args:
        tool_name: Name of the registered tool
        arguments: Dict of arguments to pass to the handler

    Returns:
        Tool result (dict or scalar)

    Raises:
        ValueError if tool_name is not in registry
        Exception propagated from handler (caller should handle)
    """
    if tool_name not in ALL_TOOLS:
        raise ValueError(
            f"Unknown tool: {tool_name!r}. "
            f"Available: {', '.join(ALL_TOOLS.keys())}"
        )
    handler = ALL_TOOLS[tool_name]["handler"]
    return handler(**arguments)


def validate_selected_tools(tool_names: list[str]) -> tuple[list[str], list[str]]:
    """
    Validates a list of selected tool names against the registry.
    Returns (valid_tools, unknown_tools).
    """
    valid = [t for t in tool_names if t in ALL_TOOLS]
    unknown = [t for t in tool_names if t not in ALL_TOOLS]
    return valid, unknown
