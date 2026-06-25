"""
agent.py — A small agentic router on top of the RAG core.

A pure RAG pipeline always does the same thing: retrieve, then generate. A real
assistant needs to *decide* what to do. This module adds a lightweight agent that
inspects each user message and routes it to the right tool:

  - calculator   -> for arithmetic questions ("what is 99 * 12?")
  - doc_search   -> the RAG pipeline, for anything about the product/knowledge base
  - smalltalk    -> greetings and thanks, handled without a retrieval call

The routing here is rule-based so the demo runs offline and deterministically. In a
production build the same interface is swapped for an LLM "tool-calling" decision —
the router signature stays identical, which is the point: the agent layer is
decoupled from how the decision is made.
"""

from __future__ import annotations

import re

from rag import KnowledgeBase, answer


SMALLTALK_PATTERNS = re.compile(
    r"\b(hi|hello|hey|thanks|thank you|good (morning|evening|afternoon)|bye)\b",
    re.IGNORECASE,
)
# Matches a simple arithmetic expression like "12 * (3 + 4)" or "what is 99*12"
MATH_PATTERN = re.compile(r"[-+*/()\d\s.]{3,}")


def _looks_like_math(text: str) -> bool:
    candidate = text.lower().replace("what is", "").replace("calculate", "").strip().rstrip("?")
    if not candidate:
        return False
    # Must contain a digit and an operator, and be made only of math characters.
    return bool(re.search(r"\d", candidate)
                and re.search(r"[-+*/]", candidate)
                and MATH_PATTERN.fullmatch(candidate))


def _calculate(text: str) -> str:
    expr = text.lower().replace("what is", "").replace("calculate", "").strip().rstrip("?")
    # Safe eval: only arithmetic characters are allowed through.
    if not re.fullmatch(r"[-+*/()\d\s.]+", expr):
        return "I can only evaluate basic arithmetic."
    try:
        result = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - input is whitelisted above
        return f"{expr.strip()} = {result}"
    except Exception:
        return "That doesn't look like a valid arithmetic expression."


def route(message: str, kb: KnowledgeBase) -> dict:
    """Decide which tool handles the message and return a structured result."""
    if SMALLTALK_PATTERNS.search(message) and len(message.split()) <= 4:
        return {"tool": "smalltalk",
                "answer": "Hi! Ask me anything about the product and I'll answer from the docs.",
                "sources": []}

    if _looks_like_math(message):
        return {"tool": "calculator", "answer": _calculate(message), "sources": []}

    result = answer(message, kb)
    result["tool"] = "doc_search"
    return result
