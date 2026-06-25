# DocuChat — RAG Agentic Chatbot

**🔗 Live demo:** https://huggingface.co/spaces/ShariqCodes/docuchat-rag — try it in your browser, no setup.

A document question-answering chatbot built in Python. It answers questions about a
set of documents using **Retrieval-Augmented Generation (RAG)** — it retrieves the
most relevant passages from a knowledge base and generates an answer grounded in them,
with source citations. A lightweight **agent router** decides, per message, whether to
search the docs, run a calculation, or handle small talk.

Built to run **fully offline** (no API key or internet required), with an optional
OpenAI path for natural-language generation.

## What it demonstrates
- **RAG pipeline**: section-level document chunking, TF-IDF + bigram retrieval, cosine-similarity ranking, and grounded answer generation.
- **Agentic tool routing**: a single entry point that routes each query to the right tool.
- **No hallucination by design**: a confidence threshold on retrieval scores makes the bot say *"I don't have that information"* instead of inventing an answer.
- **Pluggable**: the retriever (TF-IDF) and generator (extractive) share clean interfaces, so they can be swapped for embeddings or an LLM without touching the rest of the system.

## Project structure
```
docuchat-rag/
├── app.py             # CLI: interactive chat + --demo mode
├── agent.py           # agent router (smalltalk / calculator / doc_search)
├── rag.py             # chunking, retrieval, and answer generation
├── knowledge_base/    # the documents the bot answers from (markdown)
├── demo_transcript.txt# sample run output
├── architecture.svg   # architecture diagram
└── requirements.txt
```

## Quick start

Requires **Python 3.10+**.

```bash
pip install -r requirements.txt

# Run the scripted demo (offline, no key needed):
python app.py --demo

# Or chat interactively:
python app.py
```

## Optional: real LLM answers
Set an OpenAI key and the same retrieved context is rephrased naturally by the model.
Copy `.env.example` to `.env` and add your key, or set it in your shell:
```bash
export OPENAI_API_KEY=sk-...      # Windows: set OPENAI_API_KEY=sk-...
python app.py
```
Without a key, the app returns the grounded source text instead — it always runs.

## Use it on your own documents
Drop your own `.md` or `.txt` files into `knowledge_base/` and run again. The bot will
answer from whatever is in that folder.

## How it works (one line)
`question → agent router → (retriever → knowledge base → generator) → answer + sources`

See `architecture.svg` for the full diagram.
