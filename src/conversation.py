"""Phase 3 (req 04): short multi-turn memory, follow-up resolution, topic reset.

Memory is ONLY injected for detected follow-ups, so a new question can never
inherit unrelated context. Verified against tests/test_conversation.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field

RESET_PHRASES = {"new topic", "reset", "reset topic", "start over", "new question"}

_FOLLOWUP_MARKERS = (
    "what if that", "that doesn't work", "that does not work", "that didn't work",
    "that did not work", "didn't work", "did not work", "doesn't work", "does not work",
    "still not working", "still doesn't work", "still does not work", "what next",
    "what else", "any other", "another way", "no luck", "it failed", "same problem",
)


def _is_followup(q: str) -> bool:
    ql = q.lower()
    return any(m in ql for m in _FOLLOWUP_MARKERS)


@dataclass
class ConversationState:
    pending: dict | None = None            # last answered problem {question, topic}
    history: list = field(default_factory=list)


class Conversation:
    def __init__(self, assistant, max_turns: int = 6):
        self.assistant = assistant
        self.max_turns = max_turns
        self.state = ConversationState()

    def reset(self):
        self.state.pending = None
        self.state.history.clear()

    def handle(self, text: str) -> dict:
        q = text.strip()
        if q.lower() in RESET_PHRASES:
            self.reset()
            return {"answer": "Okay, starting a new topic. What do you need help with?",
                    "intent": "reset", "sources": [], "conflict": None,
                    "found": False, "docs": [], "elapsed_ms": 0}

        if self.state.pending and _is_followup(q):
            base = self.state.pending["question"]
            contextual = (f"{base} The previous steps did not resolve it. "
                          f"Next troubleshooting step for: {q}")
            result = self.assistant.answer(contextual)
            result["intent"] = "followup"
        else:
            result = self.assistant.answer(q)

        if result.get("docs"):
            topic = result["docs"][0].metadata.get("topic", "")
            question = self.state.pending["question"] if result["intent"] == "followup" else q
            self.state.pending = {"question": question, "topic": topic}
        self.state.history.append({"question": q, "answer": result["answer"]})
        del self.state.history[:-self.max_turns]
        return result