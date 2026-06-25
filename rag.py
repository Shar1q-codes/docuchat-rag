"""
rag.py — Retrieval-Augmented Generation core.

Pipeline:
  1. Load and chunk documents from a knowledge-base folder (section-level chunks).
  2. Build a retrieval index over the chunks.
  3. Retrieve the most relevant chunks for a user query.
  4. Generate an answer grounded in those chunks, with sources.

Retrieval uses a zero-dependency TF-IDF index (with bigrams and heading weighting),
so the project runs fully offline. Generation uses an LLM (OpenAI) when an API key is
available, and otherwise falls back to a grounded extractive answer. Both paths share
the same interface, so swapping the TF-IDF retriever for embeddings, or the extractive
generator for an LLM, is a drop-in change — the rest of the system is unaffected.
"""

from __future__ import annotations

import os
import glob
from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Chunk:
    text: str          # clean text shown to the user
    index_text: str    # heading-weighted text used for retrieval only
    source: str        # file the chunk came from
    heading: str       # nearest markdown heading, used for citations


def _split_into_chunks(raw: str, source: str) -> list[Chunk]:
    """Split a markdown document into section-level chunks.

    Each `##` heading starts a new chunk holding that whole section. Section-level
    chunks retrieve far better than tiny paragraph fragments: a pricing question pulls
    the entire pricing section instead of one stray bullet. The heading is duplicated
    into `index_text` (retrieval only) to give section titles extra weight, while the
    user-facing `text` stays clean.
    """
    chunks: list[Chunk] = []
    heading = source
    body: list[str] = []

    def flush() -> None:
        if body:
            disp = " ".join(body).strip()
            if disp:
                chunks.append(Chunk(
                    text=disp,
                    index_text=f"{heading}. {heading}. {disp}",
                    source=source,
                    heading=heading,
                ))
            body.clear()

    for line in raw.splitlines():
        s = line.strip()
        if s.startswith("## "):            # section boundary
            flush()
            heading = s.lstrip("# ").strip()
        elif s.startswith("# "):           # document title
            heading = s.lstrip("# ").strip()
        elif s.startswith(("-", "*")):     # list item
            body.append(s.lstrip("-* ").strip())
        elif s == "":
            continue
        else:
            body.append(s)
    flush()
    return chunks


class KnowledgeBase:
    """Loads documents, indexes them, and retrieves relevant chunks."""

    def __init__(self, folder: str):
        self.folder = folder
        self.chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._load()
        self._index()

    def _load(self) -> None:
        paths = sorted(glob.glob(os.path.join(self.folder, "*.md")) +
                       glob.glob(os.path.join(self.folder, "*.txt")))
        if not paths:
            raise FileNotFoundError(f"No .md or .txt files found in {self.folder!r}")
        for path in paths:
            with open(path, encoding="utf-8") as fh:
                self.chunks.extend(_split_into_chunks(fh.read(), os.path.basename(path)))

    def _index(self) -> None:
        # Unigrams + bigrams catch phrases like "single sign-on" and "rate limit".
        self._vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True,
        )
        self._matrix = self._vectorizer.fit_transform(c.index_text for c in self.chunks)

    def retrieve(self, query: str, k: int = 2, min_score: float = 0.18):
        """Return up to k (Chunk, score) pairs above min_score, ranked by relevance.

        The min_score floor is what lets the assistant say "I don't know" instead of
        forcing an answer out of weakly-related text.
        """
        q_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self._matrix)[0]
        ranked = sorted(zip(self.chunks, scores), key=lambda x: x[1], reverse=True)
        return [(c, float(s)) for c, s in ranked[:k] if s >= min_score]


# --------------------------------------------------------------------------- #
# Generation layer
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = (
    "You are a helpful product support assistant. Answer the user's question using "
    "ONLY the provided context. If the context does not contain the answer, say you "
    "don't have that information. Be concise and cite the source sections you used."
)


def _extractive_answer(query: str, retrieved) -> str:
    """Grounded fallback used when no LLM API key is configured.

    Returns the top retrieved section verbatim. It keeps the demo runnable offline
    while still proving the answer is sourced from the knowledge base, not invented.
    """
    if not retrieved:
        return "I don't have that information in the knowledge base."
    return f"Based on the documentation: {retrieved[0][0].text}"


def _llm_answer(query: str, retrieved) -> str:
    """Generate an answer with OpenAI. Requires OPENAI_API_KEY and the openai package."""
    from openai import OpenAI  # imported lazily so the demo runs without the package

    client = OpenAI()
    context = "\n\n".join(
        f"[{i}] (source: {c.source} — {c.heading})\n{c.text}"
        for i, (c, _score) in enumerate(retrieved, 1)
    )
    prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
    response = client.chat.completions.create(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content.strip()


def answer(query: str, kb: KnowledgeBase, k: int = 2) -> dict:
    """Full RAG step: retrieve, then generate. Returns answer text, mode, and sources."""
    retrieved = kb.retrieve(query, k=k)
    use_llm = bool(os.getenv("OPENAI_API_KEY"))
    try:
        text = _llm_answer(query, retrieved) if use_llm else _extractive_answer(query, retrieved)
        mode = "llm" if use_llm else "extractive"
    except Exception as exc:  # network/key/package issues -> graceful fallback
        text = _extractive_answer(query, retrieved)
        mode = f"extractive (llm unavailable: {exc.__class__.__name__})"
    return {
        "answer": text,
        "mode": mode,
        "sources": [{"source": c.source, "heading": c.heading, "score": round(s, 3)}
                    for c, s in retrieved],
    }
