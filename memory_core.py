
"""
memory_core_v4.py
Fixes: .env loading + clear diagnostics for why LLM is not enabled.

Streamlit does NOT auto-load .env. This module tries to load it (if python-dotenv installed).
Also shows whether langchain-openai is installed.

Usage: import build_langgraph_app, run_turn, get_llm_status
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

# Try to load .env if python-dotenv is installed
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(override=False)
except Exception:
    pass


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


NAMESPACE_QDRANT = uuid.UUID("b4d04f5a-51d1-4d4d-8f6e-2b0a0d0d2c3a")


def deterministic_uuid(*parts: str) -> str:
    return str(uuid.uuid5(NAMESPACE_QDRANT, "|".join(parts)))


def get_last_user_text(messages: List[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def get_last_ai_text(messages: List[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            return str(m.content)
    return ""


@dataclass
class Embedder:
    dim: int = 384
    enabled: bool = False

    def embed(self, texts: List[str]) -> List[List[float]]:
        # Placeholder embedding (deterministic). Plug real embeddings later.
        return [[0.0] * self.dim for _ in texts]


# ---------------- Qdrant ----------------

def build_qdrant_client():
    from qdrant_client import QdrantClient
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    api_key = os.getenv("QDRANT_API_KEY")
    return QdrantClient(url=url, api_key=api_key)


def ensure_qdrant_collection(client, name: str, vector_size: int):
    from qdrant_client.http import models as qm
    existing = [c.name for c in client.get_collections().collections]
    if name in existing:
        return
    client.create_collection(
        collection_name=name,
        vectors_config=qm.VectorParams(size=vector_size, distance=qm.Distance.COSINE),
    )


def qdrant_upsert_texts(client, collection: str, texts: List[str], vectors: List[List[float]], payloads: List[Dict[str, Any]], ids: Optional[List[str]] = None):
    from qdrant_client.http import models as qm
    if not texts:
        return
    if ids is None:
        ids = [str(uuid.uuid4()) for _ in texts]
    points = []
    for i, text in enumerate(texts):
        points.append(qm.PointStruct(id=ids[i], vector=vectors[i], payload={**payloads[i], "text": text}))
    client.upsert(collection_name=collection, points=points)


def qdrant_scroll_user(client, collection: str, user_id: str, limit: int = 200) -> List[Dict[str, Any]]:
    from qdrant_client.http import models as qm
    flt = qm.Filter(must=[qm.FieldCondition(key="user_id", match=qm.MatchValue(value=user_id))])
    pts, _ = client.scroll(collection_name=collection, scroll_filter=flt, limit=limit, with_payload=True, with_vectors=False)
    return [p.payload for p in pts if getattr(p, "payload", None)]


def simple_rank(query: str, payloads: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    q = (query or "").lower()
    terms = [t for t in re.split(r"[^a-z0-9]+", q) if t]
    if not terms:
        return payloads[:k]

    def score(p: Dict[str, Any]) -> int:
        txt = str(p.get("text", "")).lower()
        return sum(1 for t in terms if t in txt)

    return sorted(payloads, key=score, reverse=True)[:k]


# ---------------- Mongo ----------------

def build_mongo_collection():
    from pymongo import MongoClient
    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017")
    db_name = os.getenv("MONGO_DB", "memory_db")
    client = MongoClient(mongo_uri)
    col = client[db_name]["procedural_memory"]
    col.create_index([("user_id", 1), ("signature", 1)], unique=True)
    return col


def mongo_find_procedures(col, user_id: str, limit: int = 3) -> List[Dict[str, Any]]:
    return list(col.find({"user_id": user_id}).sort("updated_at", -1).limit(limit))


def mongo_upsert_procedure(col, user_id: str, proc: Dict[str, Any]) -> Dict[str, Any]:
    signature = proc.get("signature") or deterministic_uuid("proc", user_id, proc.get("title", "untitled"))
    doc = {
        "user_id": user_id,
        "signature": signature,
        "title": proc.get("title"),
        "steps": proc.get("steps"),
        "when_to_use": proc.get("when_to_use"),
        "tags": proc.get("tags", []),
        "confidence": float(proc.get("confidence", 0.6)),
        "updated_at": now_utc_iso(),
    }
    col.update_one(
        {"user_id": user_id, "signature": signature},
        {"$set": doc, "$setOnInsert": {"created_at": now_utc_iso(), "times_used": 0}},
        upsert=True,
    )
    return doc


# ---------------- Extractors ----------------

_REMEMBER_PREFIX = re.compile(r"^\s*remember\s+this\s*:\s*(.+)$", re.I)
_NAME_FACT_RE = re.compile(r"user's\s+name\s+is\s+(.+?)\.", re.I)


def extract_semantic_facts(user_text: str) -> List[str]:
    txt = (user_text or "").strip()
    facts: List[str] = []

    m = _REMEMBER_PREFIX.match(txt)
    if m:
        payload = m.group(1).strip()
        if payload:
            facts.append(payload)

    m = re.search(r"\bmy\s+name\s+is\s+([A-Za-z][A-Za-z\s'.-]{1,60})\b", txt, re.I)
    if m:
        facts.append(f"User's name is {m.group(1).strip()}.")

    m = re.search(r"\bmy\s+favorite\s+([A-Za-z]{3,30})\s+is\s+([A-Za-z0-9][A-Za-z0-9\s'.-]{1,60})\b", txt, re.I)
    if m:
        thing = m.group(1).strip().lower()
        val = m.group(2).strip()
        facts.append(f"User's favorite {thing} is {val}.")

    m = re.search(r"\b(i\s+live\s+in|i\s+am\s+from)\s+([A-Za-z][A-Za-z\s'.-]{2,60})\b", txt, re.I)
    if m:
        facts.append(f"User location: {m.group(2).strip()}.")

    out, seen = [], set()
    for f in facts:
        k = f.strip().lower()
        if k and k not in seen:
            out.append(f.strip())
            seen.add(k)
    return out


def build_episode_summary(messages: List[BaseMessage]) -> str:
    user = get_last_user_text(messages)
    assistant = get_last_ai_text(messages) or "(no assistant response)"
    return f"User: {user}\nAssistant: {assistant}".strip()


def extract_procedure_from_assistant(ai_text: str) -> Optional[Dict[str, Any]]:
    txt = (ai_text or "").strip()
    if not txt:
        return None
    step_lines = re.findall(r"(?im)^\s*step\s*\d+\s*[:\-]\s*(.+)$", txt)
    if len(step_lines) >= 2:
        steps = [s.strip() for s in step_lines if s.strip()]
        return {"title": "Procedure extracted (steps)", "steps": steps, "when_to_use": "When repeating the same workflow.", "tags": ["auto", "steps"], "confidence": 0.7}
    numbered = re.findall(r"(?im)^\s*(\d+)[\.\)]\s+(.+)$", txt)
    if len(numbered) >= 3:
        steps = [item[1].strip() for item in numbered if item[1].strip()]
        return {"title": "Procedure extracted (numbered)", "steps": steps, "when_to_use": "Reusable checklist / workflow.", "tags": ["auto", "numbered"], "confidence": 0.65}
    return None


# ---------------- LLM + diagnostics ----------------

def get_llm_status() -> Dict[str, Any]:
    status: Dict[str, Any] = {"enabled": False, "reason": None}
    key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    status["model"] = model
    status["openai_api_key_set"] = bool(key)
    if key:
        status["openai_api_key_tail"] = key[-4:]
    try:
        import langchain_openai  # noqa: F401
        status["langchain_openai_installed"] = True
    except Exception:
        status["langchain_openai_installed"] = False

    if not key:
        status["reason"] = "OPENAI_API_KEY is not visible to Streamlit process (load .env or export env var)."
        return status
    if not status["langchain_openai_installed"]:
        status["reason"] = "langchain-openai is not installed in this env."
        return status

    status["enabled"] = True
    status["reason"] = "OK"
    return status


def build_llm():
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from langchain_openai import ChatOpenAI
    except Exception:
        return None
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    return ChatOpenAI(model=model, temperature=0.2)


def answer_from_semantic(query: str, sem_hits: List[Dict[str, Any]]) -> Optional[str]:
    q = (query or "").strip().lower()
    if re.search(r"\bwhat\s+is\s+my\s+name\b", q):
        for h in sem_hits:
            txt = str(h.get("text", ""))
            m = _NAME_FACT_RE.search(txt)
            if m:
                return f"Your name is {m.group(1).strip()}."
    return None


def fallback_general_answer(query: str) -> str:
    q = (query or "").lower()
    if "drone camera" in q:
        return ("A drone camera is used for aerial photos/videos: real estate, events, inspections (roofs/solar), mapping, "
                "surveying, construction progress, agriculture monitoring, and cinematic shots.")
    return ("LLM is not enabled. Check the sidebar debug panel to see if OPENAI_API_KEY is visible and langchain-openai is installed.")


def format_memory_context(sem_hits, epi_hits, proc_hits) -> str:
    sem_txt = "\n".join([f"- {h.get('text','')}" for h in sem_hits]) if sem_hits else "(none)"
    epi_txt = "\n".join([f"- {h.get('text','')}" for h in epi_hits]) if epi_hits else "(none)"
    proc_txt = "\n".join([f"- {p.get('title','(untitled)')} ({p.get('signature','')})" for p in proc_hits]) if proc_hits else "(none)"
    return "MEMORY CONTEXT (use it when answering)\nSemantic:\n" + sem_txt + "\n\nEpisodic:\n" + epi_txt + "\n\nProcedural:\n" + proc_txt


# ---------------- LangGraph ----------------

def build_langgraph_app():
    from typing import TypedDict
    from langgraph.graph import StateGraph, START, END

    embedder = Embedder(dim=int(os.getenv("EMBED_DIM", "384")))
    qdrant = build_qdrant_client()
    mongo_col = build_mongo_collection()
    llm = build_llm()

    sem_col = os.getenv("QDRANT_SEM_COLLECTION", "mem_semantic")
    epi_col = os.getenv("QDRANT_EPI_COLLECTION", "mem_episodic")

    ensure_qdrant_collection(qdrant, sem_col, embedder.dim)
    ensure_qdrant_collection(qdrant, epi_col, embedder.dim)

    class MemoryState(TypedDict, total=False):
        user_id: str
        session_id: str
        messages: List[BaseMessage]
        memory_labels: Dict[str, Any]

    def memory_retrieve(state: Dict[str, Any]) -> Dict[str, Any]:
        user_id = state.get("user_id", "anon")
        messages = state.get("messages", [])
        last_user = get_last_user_text(messages)

        sem_all = qdrant_scroll_user(qdrant, sem_col, user_id=user_id, limit=200)
        epi_all = qdrant_scroll_user(qdrant, epi_col, user_id=user_id, limit=200)
        sem_hits = simple_rank(last_user, sem_all, k=5)
        epi_hits = simple_rank(last_user, epi_all, k=3)
        proc_hits = mongo_find_procedures(mongo_col, user_id=user_id, limit=3)

        memory_context = format_memory_context(sem_hits, epi_hits, proc_hits)
        new_messages = [SystemMessage(content=memory_context)] + messages

        labels = state.get("memory_labels", {})
        labels["retrieved"] = {"semantic": sem_hits, "episode": epi_hits, "procedure": [{"title": p.get("title"), "signature": p.get("signature")} for p in proc_hits]}
        return {"messages": new_messages, "memory_labels": labels}

    def llm_call(state: Dict[str, Any]) -> Dict[str, Any]:
        messages = state.get("messages", [])
        last_user = get_last_user_text(messages)

        if llm is not None:
            ai = llm.invoke(messages)
            return {"messages": messages + [ai]}

        sem_hits = (state.get("memory_labels", {}).get("retrieved", {}) or {}).get("semantic", []) or []
        ans = answer_from_semantic(last_user, sem_hits) or fallback_general_answer(last_user)
        return {"messages": messages + [AIMessage(content=ans)]}

    def memory_write(state: Dict[str, Any]) -> Dict[str, Any]:
        user_id = state.get("user_id", "anon")
        session_id = state.get("session_id", "default")
        messages = state.get("messages", [])

        user_text = get_last_user_text(messages)
        ai_text = get_last_ai_text(messages)

        episode = build_episode_summary(messages)
        epi_vec = embedder.embed([episode])[0]
        epi_id = deterministic_uuid("epi", user_id, session_id, episode[:200])
        qdrant_upsert_texts(qdrant, epi_col, [episode], [epi_vec], [{"kind": "episodic", "user_id": user_id, "session_id": session_id, "ts": now_utc_iso()}], ids=[epi_id])

        facts = extract_semantic_facts(user_text)
        sem_written: List[str] = []
        if facts:
            sem_vecs = embedder.embed(facts)
            ids = [deterministic_uuid("sem", user_id, f) for f in facts]
            qdrant_upsert_texts(qdrant, sem_col, facts, sem_vecs, [{"kind": "semantic", "user_id": user_id, "session_id": session_id, "ts": now_utc_iso()} for _ in facts], ids=ids)
            sem_written = facts

        proc_written: List[Dict[str, Any]] = []
        proc = extract_procedure_from_assistant(ai_text)
        if proc:
            doc = mongo_upsert_procedure(mongo_col, user_id=user_id, proc=proc)
            proc_written.append({"title": doc.get("title"), "signature": doc.get("signature")})

        kept = messages[-30:]
        labels = state.get("memory_labels", {})
        labels["written"] = {"semantic": sem_written, "episode": episode, "procedure": proc_written}
        return {"messages": kept, "memory_labels": labels}

    graph = StateGraph(MemoryState)
    graph.add_node("memory_retrieve", memory_retrieve)
    graph.add_node("llm_call", llm_call)
    graph.add_node("memory_write", memory_write)

    graph.add_edge(START, "memory_retrieve")
    graph.add_edge("memory_retrieve", "llm_call")
    graph.add_edge("llm_call", "memory_write")
    graph.add_edge("memory_write", END)

    return graph.compile()


def run_turn(app, user_id: str, session_id: str, messages: List[BaseMessage]) -> Dict[str, Any]:
    return app.invoke({"user_id": user_id, "session_id": session_id, "messages": messages})
