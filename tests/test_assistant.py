"""Functional checks for Phases 2/4 + logging (req 09)."""
import pytest
from langchain_core.documents import Document

from src.assistant import Assistant, classify_intent, detect_conflicts


def make_doc(source, topic, updated, text):
    return Document(page_content=text,
                    metadata={"source": source, "topic": topic,
                              "last_updated": updated, "version": 1, "section": "s1"})


# ---------- Phase 2: retrieval of a known fact + abstention ----------
def test_retrieves_known_fact(vector_db):
    a = Assistant()
    docs, found = a.retrieve("How do I connect to VPN from home?")
    assert found and any("vpn" in d.metadata["topic"] for d in docs)
    assert all("source" in d.metadata for d in docs)  # every chunk source-tagged (req 03)


def test_unanswerable_question_abstains(vector_db):
    a = Assistant()
    r = a.answer("What is the company's dental insurance plan?")
    assert not r["found"] and r["sources"] == []
    assert "Service Desk" in r["answer"]  # recommends contacting desk, no invented policy


def test_answer_cites_sources(vector_db):
    r = Assistant().answer("How do I connect to VPN from home?")
    assert r["found"] and r["sources"], "answer must list consulted sources (req 07)"
    assert all(s["title"] for s in r["sources"])


# ---------- intent routing (req 05) ----------
@pytest.mark.parametrize("q,expected", [
    ("How do I connect to VPN from home?", "troubleshooting"),
    ("What is the password expiry policy?", "policy"),
    ("How do I escalate a stalled ticket?", "escalation"),
    ("I received a suspicious phishing email", "security"),   # prioritized (req 05)
])
def test_intent_classification(q, expected):
    assert classify_intent(q) == expected


def test_security_request_prefers_security_policy(vector_db):
    r = Assistant().answer("I clicked a link in a suspicious email, what do I do?")
    if r["found"]:
        assert any(s["title"].startswith("phishing") for s in r["sources"])


# ---------- Phase 4: conflict & freshness ----------
def test_conflict_prefers_newer_document():
    old = make_doc("password-reset-old.txt", "password", "2025-03-10",
                   "Passwords must be 8 characters, expire every 30 days.")
    new = make_doc("password-reset.txt", "password", "2026-06-01",
                   "Passwords must be 14 characters, never expire.")
    conflicts, kept = detect_conflicts([old, new])
    assert len(conflicts) == 1
    assert conflicts[0]["preferred"] == "password-reset.txt"
    assert {d.metadata["source"] for d in kept} == {"password-reset.txt"}  # no merging


def test_no_conflict_for_agreeing_sources():
    docs = [make_doc("a.txt", "wifi", "2026-01-01", "ssid Meridian-Corp"),
            make_doc("b.txt", "wifi", "2026-01-01", "ssid Meridian-Corp")]
    conflicts, kept = detect_conflicts(docs)
    assert conflicts == [] and len(kept) == 2


# ---------- req 08: logging ----------
def test_logs_query_without_secrets(vector_db, tmp_path, monkeypatch):
    import src.assistant as mod
    monkeypatch.setattr(mod, "LOG_FILE", str(tmp_path / "q.jsonl"))
    Assistant().answer("my password=hunter2 how do I reset it?")
    line = (tmp_path / "q.jsonl").read_text()
    assert "hunter2" not in line and "REDACTED" in line