"""
ForgeAI Tool: CSV Lookup
Query and filter tabular CSV files in the knowledge folder.
Supports column filtering, keyword search, and simple aggregation.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Optional


_csv_cache: dict[str, list[dict]] = {}


def _load_csv(filepath: str) -> list[dict]:
    """Load and cache CSV rows."""
    if filepath in _csv_cache:
        return _csv_cache[filepath]
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {filepath}")
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    _csv_cache[filepath] = rows
    return rows


def csv_lookup(
    filepath: str,
    query: str = "",
    column_filter: Optional[str] = None,
    value_filter: Optional[str] = None,
    max_results: int = 20,
    aggregation: Optional[str] = None,
    aggregation_column: Optional[str] = None,
) -> dict:
    """
    Query a CSV file by keyword search or column value filter.

    Args:
        filepath: Absolute or relative path to the CSV file
        query: Free-text keyword to search across all columns
        column_filter: Specific column name to filter on
        value_filter: Value to match in column_filter (supports partial match)
        max_results: Maximum rows to return (default 20)
        aggregation: Optional aggregation: "count", "sum", "avg", "min", "max"
        aggregation_column: Column to aggregate on

    Returns:
        dict with 'rows', 'total_matches', 'columns', and optional 'aggregation_result'
    """
    try:
        rows = _load_csv(filepath)
    except Exception as e:
        return {"error": str(e)}

    if not rows:
        return {"rows": [], "total_matches": 0, "columns": [], "note": "CSV is empty"}

    columns = list(rows[0].keys())

    # Apply column+value filter
    filtered = rows
    if column_filter and value_filter:
        col = column_filter.strip()
        val = value_filter.strip().lower()
        if col in columns:
            filtered = [
                r for r in filtered
                if val in str(r.get(col, "")).lower()
            ]
        else:
            return {
                "error": f"Column '{col}' not found. Available columns: {', '.join(columns)}"
            }

    # Apply free-text search
    if query:
        q_terms = set(query.lower().split())
        def row_matches(row):
            row_text = " ".join(str(v) for v in row.values()).lower()
            return any(term in row_text for term in q_terms)
        filtered = [r for r in filtered if row_matches(r)]

    total = len(filtered)
    result_rows = filtered[:max_results]

    response = {
        "columns": columns,
        "total_matches": total,
        "returned": len(result_rows),
        "rows": result_rows,
    }

    # Optional aggregation
    if aggregation and aggregation_column:
        agg_col = aggregation_column.strip()
        if agg_col not in columns:
            response["aggregation_error"] = f"Column '{agg_col}' not found"
        else:
            try:
                values = []
                for row in filtered:
                    raw = str(row.get(agg_col, "")).strip().replace(",", "")
                    try:
                        values.append(float(raw))
                    except ValueError:
                        pass

                if not values:
                    response["aggregation_result"] = "No numeric values found"
                elif aggregation == "count":
                    response["aggregation_result"] = total
                elif aggregation == "sum":
                    response["aggregation_result"] = sum(values)
                elif aggregation == "avg":
                    response["aggregation_result"] = sum(values) / len(values)
                elif aggregation == "min":
                    response["aggregation_result"] = min(values)
                elif aggregation == "max":
                    response["aggregation_result"] = max(values)
            except Exception as e:
                response["aggregation_error"] = str(e)

    return response


TOOL_SCHEMA = {
    "name": "csv_lookup",
    "description": (
        "Searches and filters rows in a CSV file from the knowledge folder. "
        "Use for looking up part numbers, prices, supplier details, catalogue entries, "
        "or any structured tabular data. Supports keyword search, column filtering, and "
        "basic aggregation (count, sum, avg, min, max)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "filepath": {
                "type": "string",
                "description": "Path to the CSV file (will be provided by the system)",
            },
            "query": {
                "type": "string",
                "description": "Free-text search across all columns",
            },
            "column_filter": {
                "type": "string",
                "description": "Column name to filter on",
            },
            "value_filter": {
                "type": "string",
                "description": "Value to match in the specified column",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of rows to return (default 20)",
            },
            "aggregation": {
                "type": "string",
                "enum": ["count", "sum", "avg", "min", "max"],
                "description": "Optional aggregation to perform",
            },
            "aggregation_column": {
                "type": "string",
                "description": "Column to aggregate on",
            },
        },
        "required": ["filepath"],
    },
    "handler": csv_lookup,
}
