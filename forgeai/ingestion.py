"""
ForgeAI – Document Ingestion
Loads PDF, CSV, TXT, MD from a folder with per-document metadata.
Returns a list of Document objects ready for chunking.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()


@dataclass
class Document:
    """A single loaded document with metadata."""
    source: str          # original file path (string)
    doc_type: str        # pdf | csv | txt | md
    title: str           # filename stem
    content: str         # full text content
    metadata: dict = field(default_factory=dict)

    def __repr__(self):
        snippet = self.content[:80].replace("\n", " ")
        return f"Document({self.title!r}, {self.doc_type}, {len(self.content)} chars, '{snippet}...')"


def load_folder(folder: str | Path) -> list[Document]:
    """
    Recursively load all supported files from `folder`.
    Returns a list of Document objects.
    Supported: .pdf, .csv, .txt, .md
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")

    docs: list[Document] = []
    supported = {".pdf", ".csv", ".txt", ".md"}

    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in supported:
            try:
                doc = _load_file(path)
                if doc:
                    docs.append(doc)
                    console.print(f"[green]✓[/green] Loaded {path.name} ({doc.doc_type}, {len(doc.content)} chars)")
            except Exception as e:
                console.print(f"[red]✗ Failed to load {path.name}: {e}[/red]")

    if not docs:
        console.print(f"[yellow]⚠ No supported documents found in {folder}[/yellow]")

    return docs


def _load_file(path: Path) -> Optional[Document]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _load_pdf(path)
    elif ext == ".csv":
        return _load_csv(path)
    elif ext in (".txt", ".md"):
        return _load_text(path)
    return None


def _load_pdf(path: Path) -> Document:
    """Load PDF using pdfplumber with pypdf fallback."""
    text = ""
    try:
        import pdfplumber
        with pdfplumber.open(str(path)) as pdf:
            pages = []
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[Page {i+1}]\n{page_text}")
            text = "\n\n".join(pages)
    except Exception:
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = []
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    pages.append(f"[Page {i+1}]\n{page_text}")
            text = "\n\n".join(pages)
        except Exception as e:
            raise RuntimeError(f"PDF load failed for {path.name}: {e}")

    return Document(
        source=str(path),
        doc_type="pdf",
        title=path.stem,
        content=text,
        metadata={"page_count": text.count("[Page ")},
    )


def _load_csv(path: Path) -> Document:
    """Load CSV and represent it as structured text + raw JSON for tools."""
    rows = []
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            headers = reader.fieldnames or []
    except Exception as e:
        raise RuntimeError(f"CSV load failed for {path.name}: {e}")

    # Build a human-readable text representation
    lines = [f"CSV file: {path.name}", f"Columns: {', '.join(headers or [])}",
             f"Row count: {len(rows)}", ""]

    # Include first 100 rows in text; full data stored in metadata for the csv_lookup tool
    for row in rows[:100]:
        lines.append(" | ".join(f"{k}: {v}" for k, v in row.items()))
    if len(rows) > 100:
        lines.append(f"... ({len(rows) - 100} more rows)")

    return Document(
        source=str(path),
        doc_type="csv",
        title=path.stem,
        content="\n".join(lines),
        metadata={"headers": headers, "rows": rows, "row_count": len(rows)},
    )


def _load_text(path: Path) -> Document:
    """Load plain text or Markdown files."""
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        content = path.read_text(encoding="latin-1")

    return Document(
        source=str(path),
        doc_type=path.suffix.lower().lstrip("."),
        title=path.stem,
        content=content,
        metadata={},
    )


def summarize_folder(docs: list[Document]) -> str:
    """
    Returns a human-readable summary of the loaded document folder
    for use in LLM prompts (intake, groundability, etc.)
    """
    if not docs:
        return "No documents loaded."

    lines = [f"Document folder contains {len(docs)} file(s):"]
    for doc in docs:
        char_count = len(doc.content)
        snippet = doc.content[:200].replace("\n", " ").strip()
        lines.append(
            f"  - [{doc.doc_type.upper()}] {doc.title} "
            f"({char_count} chars) | First 200 chars: \"{snippet}...\""
        )
    return "\n".join(lines)
