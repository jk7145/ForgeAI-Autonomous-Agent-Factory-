"""
ForgeAI – Configurable RAG (Chunking + Embeddings + Retrieval)
Uses sentence-transformers for embeddings and FAISS for vector search.
Falls back to simple keyword search if embeddings unavailable.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from rich.console import Console

from .ingestion import Document

console = Console()


@dataclass
class Chunk:
    """A single retrievable chunk."""
    chunk_id: str
    source_doc: str       # Document.title
    source_file: str      # Document.source (path)
    text: str
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "source_doc": self.source_doc,
            "source_file": self.source_file,
            "text": self.text,
            "metadata": self.metadata,
        }


@dataclass
class RetrievalConfig:
    """Configurable retrieval parameters produced by the agent generator."""
    chunk_size: int = 400          # characters per chunk
    chunk_overlap: int = 80        # overlap between adjacent chunks
    top_k: int = 5                 # number of chunks to retrieve
    similarity_threshold: float = 0.0  # min similarity score (0 = disabled)


class RAGIndex:
    """
    Build a vector index from documents and retrieve relevant chunks.
    Uses sentence-transformers + FAISS when available; falls back to BM25-style keyword search.
    """

    def __init__(self, config: RetrievalConfig = None):
        self.config = config or RetrievalConfig()
        self.chunks: list[Chunk] = []
        self._embeddings = None   # numpy array, shape (N, D)
        self._faiss_index = None
        self._embedding_model = None
        self._use_vector = False

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, docs: list[Document]) -> "RAGIndex":
        """Chunk all documents and build the search index."""
        self.chunks = []
        for doc in docs:
            doc_chunks = self._chunk_document(doc)
            self.chunks.extend(doc_chunks)

        console.print(f"[blue]RAG:[/blue] Built {len(self.chunks)} chunks from {len(docs)} documents")

        # Try to build vector index
        self._use_vector = self._try_build_vector_index()
        if not self._use_vector:
            console.print("[yellow]RAG: Vector index unavailable, using keyword search fallback[/yellow]")

        return self

    def _chunk_document(self, doc: Document) -> list[Chunk]:
        """Split document content into overlapping chunks."""
        text = doc.content
        size = self.config.chunk_size
        overlap = self.config.chunk_overlap
        chunks = []

        # Split by paragraphs first, then by size
        paragraphs = re.split(r"\n\n+", text)
        buffer = ""
        para_idx = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # If adding this paragraph would exceed chunk size, flush buffer
            if buffer and len(buffer) + len(para) + 2 > size:
                chunk_text = buffer.strip()
                if chunk_text:
                    chunks.append(self._make_chunk(chunk_text, doc, len(chunks)))
                # Keep overlap
                words = buffer.split()
                overlap_words = words[-max(1, int(overlap / 6)):]
                buffer = " ".join(overlap_words) + "\n\n" + para
            else:
                buffer = (buffer + "\n\n" + para).strip() if buffer else para

            # If single paragraph is too long, force-split it
            while len(buffer) > size * 1.5:
                chunk_text = buffer[:size]
                # Try to cut at a sentence boundary
                cut = max(
                    chunk_text.rfind(". "),
                    chunk_text.rfind(".\n"),
                )
                if cut > size // 2:
                    chunk_text = buffer[:cut + 1]
                chunks.append(self._make_chunk(chunk_text.strip(), doc, len(chunks)))
                buffer = buffer[len(chunk_text) - overlap:]

        if buffer.strip():
            chunks.append(self._make_chunk(buffer.strip(), doc, len(chunks)))

        return chunks

    def _make_chunk(self, text: str, doc: Document, idx: int) -> Chunk:
        raw_id = f"{doc.title}_{idx}_{text[:30]}"
        chunk_id = hashlib.md5(raw_id.encode()).hexdigest()[:12]
        return Chunk(
            chunk_id=chunk_id,
            source_doc=doc.title,
            source_file=doc.source,
            text=text,
            metadata={"doc_type": doc.doc_type, "chunk_index": idx},
        )

    def _try_build_vector_index(self) -> bool:
        """Attempt to build a FAISS vector index. Returns True on success."""
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
            import numpy as np

            console.print("[blue]RAG:[/blue] Building vector embeddings...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
            texts = [c.text for c in self.chunks]
            embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            embeddings = embeddings.astype("float32")

            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)  # Inner product = cosine similarity (normalized)
            index.add(embeddings)

            self._embedding_model = model
            self._embeddings = embeddings
            self._faiss_index = index
            self._use_vector = True
            console.print(f"[green]RAG: Vector index ready ({len(self.chunks)} vectors, dim={dim})[/green]")
            return True

        except ImportError as e:
            console.print(f"[yellow]RAG: {e} – falling back to keyword search[/yellow]")
            return False
        except Exception as e:
            console.print(f"[yellow]RAG: Vector index build failed ({e}) – using keyword search[/yellow]")
            return False

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: Optional[int] = None) -> list[Chunk]:
        """Retrieve top-k most relevant chunks for a query."""
        k = top_k or self.config.top_k
        if not self.chunks:
            return []

        if self._use_vector and self._faiss_index is not None:
            return self._vector_retrieve(query, k)
        else:
            return self._keyword_retrieve(query, k)

    def _vector_retrieve(self, query: str, k: int) -> list[Chunk]:
        import numpy as np

        q_emb = self._embedding_model.encode([query], normalize_embeddings=True).astype("float32")
        k = min(k, len(self.chunks))
        scores, indices = self._faiss_index.search(q_emb, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if self.config.similarity_threshold > 0 and score < self.config.similarity_threshold:
                continue
            results.append(self.chunks[idx])
        return results

    def _keyword_retrieve(self, query: str, k: int) -> list[Chunk]:
        """BM25-style keyword overlap scoring."""
        query_terms = set(re.findall(r"\w+", query.lower()))
        scored = []
        for chunk in self.chunks:
            chunk_terms = set(re.findall(r"\w+", chunk.text.lower()))
            overlap = len(query_terms & chunk_terms)
            if overlap > 0:
                scored.append((overlap, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, c in scored[:k]]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def save(self, path: str | Path):
        """Save chunks (not embeddings) for reproducibility."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "config": {
                "chunk_size": self.config.chunk_size,
                "chunk_overlap": self.config.chunk_overlap,
                "top_k": self.config.top_k,
            },
            "chunks": [c.to_dict() for c in self.chunks],
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "RAGIndex":
        """Load a saved RAG index (rebuilds vectors if needed)."""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        config = RetrievalConfig(**data["config"])
        idx = cls(config)
        idx.chunks = [
            Chunk(
                chunk_id=c["chunk_id"],
                source_doc=c["source_doc"],
                source_file=c["source_file"],
                text=c["text"],
                metadata=c.get("metadata", {}),
            )
            for c in data["chunks"]
        ]
        idx._use_vector = idx._try_build_vector_index()
        return idx
