"""
app.py — Command-line interface for the DocuChat RAG agent.

Usage:
    python app.py             # interactive chat
    python app.py --demo      # run a fixed set of questions and print a transcript

Set OPENAI_API_KEY in your environment to use real LLM generation; without it, the
app falls back to grounded extractive answers so it still runs end-to-end.
"""

from __future__ import annotations

import sys
import os

from rag import KnowledgeBase
from agent import route

KB_FOLDER = os.path.join(os.path.dirname(__file__), "knowledge_base")

DEMO_QUESTIONS = [
    "Hi there!",                                            # -> smalltalk tool
    "How much does the Pro plan cost?",                     # -> doc_search (pricing)
    "Is my data encrypted and are you GDPR compliant?",     # -> doc_search (security)
    "What is the API rate limit on the Business plan?",     # -> doc_search (api)
    "What is 299 + 4 * 12?",                                # -> calculator tool
    "Do you support single sign-on?",                       # -> doc_search (security/pricing)
    "Does Northwind offer a mobile app?",                   # not in KB -> honest "I don't know"
]


def _format(result: dict) -> str:
    mode = f" | mode: {result['mode']}" if result.get("mode") else ""
    lines = [f"  [tool: {result.get('tool')}{mode}]"]
    lines.append(f"  {result['answer'].strip()}")
    if result.get("sources"):
        srcs = "; ".join(f"{s['source']} ({s['heading']}) score={s['score']}"
                         for s in result["sources"])
        lines.append(f"  retrieved: {srcs}")
    return "\n".join(lines)


def run_demo() -> None:
    kb = KnowledgeBase(KB_FOLDER)
    print("=" * 78)
    print("DocuChat - RAG Agentic Chatbot - Demo Transcript")
    print("=" * 78)
    for q in DEMO_QUESTIONS:
        print(f"\nUser: {q}")
        print(_format(route(q, kb)))
    print("\n" + "=" * 78)


def interactive() -> None:
    kb = KnowledgeBase(KB_FOLDER)
    print("DocuChat ready. Ask about the product (type 'exit' to quit).")
    exits = ("exit", "quit")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in exits:
            break
        if q:
            print(_format(route(q, kb)))


if __name__ == "__main__":
    if "--demo" in sys.argv:
        run_demo()
    else:
        interactive()
