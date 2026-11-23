"""Phase 3 checks: follow-up context + topic reset (req 04, 09)."""
from src.assistant import Assistant
from src.conversation import Conversation


def test_followup_refers_to_previous_problem(vector_db):
    c = Conversation(Assistant())
    c.handle("How do I connect to VPN from home?")
    r2 = c.handle("What if that does not work?")
    assert r2["intent"] == "followup"
    assert any("vpn" in s["title"] for s in r2["sources"])  # same problem context


def test_new_topic_does_not_mix_context(vector_db):
    c = Conversation(Assistant())
    c.handle("How do I connect to VPN from home?")
    r = c.handle("new topic")
    assert r["intent"] == "reset" and c.state.pending is None
    r2 = c.handle("How do I reset my password?")
    assert r2["intent"] != "followup"
    assert any("password" in s["title"] for s in r2["sources"])