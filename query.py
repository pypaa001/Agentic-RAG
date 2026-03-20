"""
query.py — RAG Q&A with OpenAI Swarm agents.

Context is retrieved at handoff time and injected into the specialist's
system prompt, so specialists have NO tools and answer directly in one turn.
This prevents the double-tool-call loop.

Langfuse tracing is optional. Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY,
and LANGFUSE_HOST in .env to enable it.

"""

import argparse
import os
from pathlib import Path
from dotenv import load_dotenv
import yaml

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from openai import OpenAI
from swarm import Swarm, Agent

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def agent_cfg(cfg: dict, key: str) -> dict:
    """Return agent-level config merged with global defaults."""
    agent = cfg["agents"][key]
    return {
        "model":        agent.get("model",       cfg.get("model", "openai/gpt-4.1-mini")),
        "name":         agent["name"],
        "instructions": agent["instructions"],
        "max_tokens":   agent.get("max_tokens",  1024),
        "temperature":  agent.get("temperature", 0.3),
        "retrieval": {
            **cfg.get("retrieval", {}),
            **agent.get("retrieval", {}),
        },
    }


# Runtime state 

API_BASE_URL = os.environ["API_BASE_URL"]

openai_client: OpenAI                = None  # type: ignore[assignment]
swarm_client:  Swarm                 = None  # type: ignore[assignment]
embeddings:    HuggingFaceEmbeddings = None  # type: ignore[assignment]
vectorstore:   FAISS | None          = None

_current_question: str = ""
_current_span          = None
_cfg: dict             = {}

# Langfuse (optional)

LANGFUSE_ENABLED = os.environ.get("LANGFUSE_PUBLIC_KEY") is not None

if LANGFUSE_ENABLED:
    from langfuse import Langfuse
    langfuse = Langfuse(
        public_key=os.environ["LANGFUSE_PUBLIC_KEY"],
        secret_key=os.environ["LANGFUSE_SECRET_KEY"],
        host=os.environ["LANGFUSE_HOST"],
    )
    print("Langfuse tracing enabled.")
else:
    langfuse = None
    print("Langfuse tracing disabled (no LANGFUSE_PUBLIC_KEY found).")


# RAG helper

def retrieve(question: str, agent_key: str) -> str:
    """Retrieve chunks using per-agent retrieval settings from config."""
    r_cfg       = agent_cfg(_cfg, agent_key)["retrieval"]
    k           = r_cfg.get("k", 5)
    search_type = r_cfg.get("search_type", "similarity")
    threshold   = r_cfg.get("score_threshold")
    fetch_k     = r_cfg.get("fetch_k", 20)

    retrieval_span = (
        _current_span.span(
            name="faiss-retrieval",
            input={"question": question, "k": k, "search_type": search_type},
        )
        if _current_span else None
    )

    if search_type == "mmr":
        docs = vectorstore.max_marginal_relevance_search(question, k=k, fetch_k=fetch_k)
    elif threshold is not None:
        pairs = vectorstore.similarity_search_with_relevance_scores(question, k=k)
        docs  = [doc for doc, score in pairs if score >= threshold]
    else:
        docs = vectorstore.similarity_search(question, k=k)

    parts = []
    for doc in docs:
        src  = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(f"[{src}, p.{page}]\n{doc.page_content}")
    result = "\n\n---\n\n".join(parts)

    if retrieval_span:
        retrieval_span.end(output={"chunks_returned": len(docs)})

    return result


def build_specialist_instructions(base_instructions: str, agent_key: str) -> str:
    context = retrieve(_current_question, agent_key)
    return (
        f"{base_instructions}\n\n"
        f"<context>\n{context}\n</context>\n\n"
        f"Answer the following question using ONLY the context above:\n"
        f"{_current_question}"
    )


# Handoff helpers 
# Each function builds a fresh Agent whose system prompt already contains the
# retrieved context. No tools → no extra LLM calls → no loops.

def transfer_to_methods_analyst():
    """Hand off to the Methods Analyst for questions about methods, setup, datasets, or metrics."""
    if _current_span:
        _current_span.event(name="handoff", metadata={"to": "Methods Analyst"})
    c = agent_cfg(_cfg, "methods_analyst")
    return Agent(
        name=c["name"],
        model=c["model"],
        instructions=build_specialist_instructions(c["instructions"], "methods_analyst"),
        functions=[],
    )


def transfer_to_results_extractor():
    """Hand off to the Results Extractor for questions about results, numbers, ablations, or comparisons."""
    if _current_span:
        _current_span.event(name="handoff", metadata={"to": "Results Extractor"})
    c = agent_cfg(_cfg, "results_extractor")
    return Agent(
        name=c["name"],
        model=c["model"],
        instructions=build_specialist_instructions(c["instructions"], "results_extractor"),
        functions=[],
    )


def transfer_to_skeptical_reviewer():
    """Hand off to the Skeptical Reviewer for questions about limitations, threats, or critique."""
    if _current_span:
        _current_span.event(name="handoff", metadata={"to": "Skeptical Reviewer"})
    c = agent_cfg(_cfg, "skeptical_reviewer")
    return Agent(
        name=c["name"],
        model=c["model"],
        instructions=build_specialist_instructions(c["instructions"], "skeptical_reviewer"),
        functions=[],
    )


def transfer_to_general_synthesizer():
    """Hand off to the General Synthesizer for questions that do not fit other categories."""
    if _current_span:
        _current_span.event(name="handoff", metadata={"to": "General Synthesizer"})
    c = agent_cfg(_cfg, "general_synthesizer")
    return Agent(
        name=c["name"],
        model=c["model"],
        instructions=build_specialist_instructions(c["instructions"], "general_synthesizer"),
        functions=[],
    )


# Agent factory

def build_router(cfg: dict) -> Agent:
    c = agent_cfg(cfg, "router")
    return Agent(
        name=c["name"],
        model=c["model"],
        instructions=c["instructions"],
        functions=[
            transfer_to_methods_analyst,
            transfer_to_results_extractor,
            transfer_to_skeptical_reviewer,
            transfer_to_general_synthesizer,
        ],
    )


# Main

def main():
    global _cfg, _current_question, _current_span
    global openai_client, swarm_client, embeddings, vectorstore

    parser = argparse.ArgumentParser(description="RAG Q&A with Swarm agents.")
    parser.add_argument("--index_dir", default="./faiss_index", help="Path to the saved FAISS index")
    parser.add_argument("--config",    default="./agents.yaml", help="Path to the agents config file")
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    _cfg = load_config(str(config_path))
    print(f"Loaded config from '{config_path}'.")

    # Initialise clients
    openai_client = OpenAI(base_url=API_BASE_URL, api_key="unused")
    swarm_client  = Swarm(client=openai_client)

    # Load embeddings + FAISS
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    print(f"Loading FAISS index from '{args.index_dir}'...")
    vectorstore = FAISS.load_local(
        args.index_dir, embeddings, allow_dangerous_deserialization=True
    )
    print("Index loaded.\n")

    print("Type your question (or 'quit' to exit).\n")

    while True:
        question = input("You: ").strip()
        if not question or question.lower() in {"quit", "exit", "q"}:
            if langfuse:
                langfuse.flush()
            print("Goodbye!")
            break

        # Store question globally so handoff functions can retrieve context for it
        _current_question = question

        if langfuse:
            trace         = langfuse.trace(name="rag-query", input={"question": question})
            _current_span = trace.span(name="swarm-run",    input={"question": question})
        else:
            trace         = None
            _current_span = None

        # Build a fresh router each turn (specialists built lazily at handoff)
        router = build_router(_cfg)
        router.parallel_tool_calls = False

        response = swarm_client.run(
            agent=router,
            messages=[{"role": "user", "content": question}],
            debug=True,
        )

        answering_agent = response.agent.name
        answer          = response.messages[-1]["content"]

        if _current_span:
            _current_span.end(output={"agent": answering_agent, "answer": answer})
        if trace:
            trace.update(output={"agent": answering_agent, "answer": answer})

        print(f"\n[{answering_agent}]\n{answer}\n")


if __name__ == "__main__":
    main()