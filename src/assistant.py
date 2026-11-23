"""Phase 2-4: retrieval, intent routing, source-backed answers, conflict/freshness."""
import json, re, time
from datetime import datetime, timezone
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from .ingest import get_vectorstore  # shared embedding fn from Phase 1

DB_DIR = "data/vectordb"
LOG_FILE = "logs/queries.jsonl"
RETRIEVAL_K = 6
SCORE_THRESHOLD = 0.35  # distance; above this => no relevant result found
SERVICE_DESK = "helpdesk@meridian.com or ext. 4357"

# ---------------- Phase 5 (req 05): intent classification ----------------

_INTENT_RULES = {
    "escalation": ["escalat", "ticket", "sla", "response time", "stalled", "priority",
                   "service desk", "contact", "human", "agent"],
    "policy":     ["policy", "allowed", "not allowed", "requirement", "must", "mandatory",
                   "how many", "expiry", "expire", "rules"],
    "troubleshooting": ["how do i", "not working", "error", "fix", "connect", "setup",
                        "set up", "reset", "fail", "issue", "problem", "stuck"],
}

SECURITY_KEYWORDS = ("phishing", "suspicious email", "scam email", "malware",
                     "virus", "hacked", "breach", "security incident")


def classify_intent(query: str) -> str:
    q = query.lower()
    if any(k in q for k in SECURITY_KEYWORDS):
        return "security"  # prioritized path (req 05)
    scores = {i: sum(1 for k in kw if k in q) for i, kw in _INTENT_RULES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "troubleshooting"


# ---------------- Phase 4 (req 06): conflict & freshness ----------------

def detect_conflicts(docs: list[Document]) -> tuple[list[dict], list[Document]]:
    """Same-topic docs with different LAST_UPDATED => surface the conflict,
    keep only the newest source's chunks. Same-date sources are not a conflict."""
    by_topic: dict[str, list[Document]] = {}
    for d in docs:
        by_topic.setdefault(d.metadata.get("topic", ""), []).append(d)

    conflicts, keep = [], []
    for topic, group in by_topic.items():
        by_source: dict[str, str] = {}
        for d in group:
            by_source.setdefault(d.metadata["source"], d.metadata.get("last_updated", ""))
        if len(by_source) < 2 or len(set(by_source.values())) < 2:
            keep.extend(group)
            continue
        newest = max(by_source.values())
        newer = sorted(s for s, dt in by_source.items() if dt == newest)
        older = sorted(s for s, dt in by_source.items() if dt != newest)
        conflicts.append({
            "topic": topic,
            "titles": sorted(by_source),
            "preferred": newer[0],
            "note": (f"Conflicting guidance found in {sorted(by_source)}. "
                     f"Using '{newer[0]}' (newer, updated {newest}); "
                     f"the following appear outdated: {older}. "
                     "Please ask the Service Desk to review."),
        })
        keep.extend(d for d in group if d.metadata["source"] in newer)
    return conflicts, keep


# ---------------- Phase 2 (req 02, 03, 07): answer engine ----------------

def build_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        m = d.metadata
        ref = m.get("section") or f"chunk {m.get('chunk_id', i)}"
        parts.append(f"[{i}] {m['source']} (section: {ref})\n{d.page_content}")
    return "\n\n".join(parts)


PROMPT = """You are Meridian's IT assistant. Answer ONLY using the passages below.
Rules:
- Give concise, numbered steps for a non-technical employee.
- Never present an unsupported procedure as company policy.
- If the passages do not contain enough information, say exactly what is missing
  and advise contacting the Service Desk at {service_desk}.
- End with a Sources line listing the [n] references used.

PASSAGES:
{context}

QUESTION: {question}"""


class Assistant:
    def __init__(self, llm=None):
        self.db = get_vectorstore(DB_DIR)
        self.llm = llm  # None => extractive fallback mode (still testable offline)

    def retrieve(self, query: str, k: int = RETRIEVAL_K):
        """Top-k chunks above the relevance threshold (higher score = closer match)."""
        try:
            docs_scores = self.db.similarity_search_with_relevance_scores(query, k=k)
        except Exception:
            return [], False  # empty DB -> abstain cleanly
        docs = []
        for d, s in docs_scores:
            if s >= SCORE_THRESHOLD:
                d.metadata["score"] = round(float(s), 3)
                docs.append(d)
        docs.sort(key=lambda d: d.metadata.get("last_updated", ""), reverse=True)
        return docs, bool(docs)

    def answer(self, question: str, docs: list[Document] | None = None):
        """Full pipeline for one question. Returns a response dict (req 03, 05, 06, 07)."""
        t0 = time.perf_counter()
        intent = classify_intent(question)
        docs, found = (docs, bool(docs)) if docs is not None else self.retrieve(question)

        sources = [{"title": d.metadata["source"],
            "section": d.metadata.get("section"),
            "score": d.metadata.get("score", 0)} for d in docs]

        if not found:
            response = (f"I could not find anything about that in the approved IT knowledge base. "
                        f"Please contact the Service Desk at {SERVICE_DESK}.")
            elapsed = time.perf_counter() - t0
            self._log(question, intent, [], response, elapsed)
            return {"answer": response, "intent": intent, "sources": [],
                    "conflict": None, "found": False, "docs": [],
                    "elapsed_ms": round(elapsed * 1000)}

        conflict = None
        conflicts, docs = detect_conflicts(docs)
        if conflicts:
            conflict = conflicts[0]
            sources = [s for s in sources if s["title"] == conflict["preferred"]]

        if intent == "security":
            docs = [d for d in docs if d.metadata.get("topic") == "security"] or docs

        context = build_context(docs)
        if self.llm is None:
            # extractive fallback: first procedure-ish passage, still source-backed
            answer = (f"{docs[0].page_content[:800]}\n\nSources: "
                      + "; ".join(s["title"] for s in sources))
        else:
            answer = self.llm.invoke(PROMPT.format(
                context=context, question=question, service_desk=SERVICE_DESK)).content

        if conflict:
            answer += "\n\n[NOTE] " + conflict["note"]

        elapsed = time.perf_counter() - t0
        self._log(question, intent, [d.metadata["source"] for d in docs], answer, elapsed)
        return {"answer": answer, "intent": intent, "sources": sources,
                "conflict": conflict, "found": True, "docs": docs,
                "elapsed_ms": round(elapsed * 1000)}

    # ---- req 08: observable logs, secrets scrubbed ----
    _SECRET_RE = re.compile(r"(?i)(password|passwd|pwd|secret|token)\s*[:=]\s*\S+")

    def _log(self, query, intent, doc_ids, response, elapsed):
        entry = {"ts": datetime.now(timezone.utc).isoformat(),
                 "query": self._SECRET_RE.sub("REDACTED", query),
                 "intent": intent, "doc_ids": doc_ids,
                 "elapsed_ms": round(elapsed * 1000),
                 "response": self._SECRET_RE.sub("REDACTED", response),
                 "response_chars": len(response)}
        Path(LOG_FILE).parent.mkdir(exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")

