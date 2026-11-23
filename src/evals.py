"""Req 08: repeatable evaluation set + pass/fail report.

Checks retrieval AND citation separately, plus expected abstentions.
Run:  uv run python -m src.evals   (writes logs/eval_report.json, exit 1 on failure)
Works offline with the extractive fallback (llm=None).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .assistant import Assistant

REPORT_FILE = "logs/eval_report.json"

EVAL_CASES = [
    {"id": "vpn-home", "question": "How do I connect to VPN from home?",
     "expected_docs": ["vpn-home.txt"]},
    {"id": "mfa-replaced-phone", "question": "MFA is not working after I replaced my phone. What should I do?",
     "expected_docs": ["mfa-setup.txt"]},
    {"id": "password-policy", "question": "What is the minimum password length requirement?",
     "expected_docs": ["password-reset.txt"],
     "must_not_cite": ["password-reset-old.txt"]},          # req 06: archived doc must not win
    {"id": "wifi-corp", "question": "How do I connect my laptop to the office Wi-Fi?",
     "expected_docs": ["wifi-office.txt"]},
    {"id": "email-mobile", "question": "How do I set up my Meridian email on my phone?",
     "expected_docs": ["email-setup.txt"]},
    {"id": "laptop-setup", "question": "What do I need to do when I receive a new company laptop?",
     "expected_docs": ["laptop-new.txt"]},
    {"id": "printer-stuck", "question": "How do I clear a stuck print job?",
     "expected_docs": ["printer-setup.txt"]},
    {"id": "phishing-report", "question": "I received a suspicious phishing email. What should I do?",
     "expected_docs": ["phishing-response.txt"]},           # req 05: security path
    {"id": "escalation-stalled", "question": "How do I escalate a stalled ticket?",
     "expected_docs": ["escalation-process.txt"]},
    {"id": "abstain-dental", "question": "What dental insurance plan does Meridian offer?",
     "expected_docs": [], "expect_abstain": True},
    {"id": "abstain-rooms", "question": "How do I book a meeting room in the Tokyo office?",
     "expected_docs": [], "expect_abstain": True},
]


def run_evals(assistant: Assistant | None = None, cases=EVAL_CASES) -> dict:
    a = assistant if assistant is not None else Assistant()
    results = []
    for c in cases:
        docs, found = a.retrieve(c["question"])
        r = a.answer(c["question"], docs=docs)   # reuse retrieval; no double search
        retrieved = sorted({d.metadata["source"] for d in docs})
        cited = sorted({s["title"] for s in r["sources"]})

        if c.get("expect_abstain"):
            retrieved_ok = not found
            cited_ok = "service desk" in r["answer"].lower()
        else:
            exp = set(c["expected_docs"])
            retrieved_ok = bool(exp & set(retrieved))
            cited_ok = bool(exp & set(cited))
            if c.get("must_not_cite"):
                cited_ok = cited_ok and not (set(c["must_not_cite"]) & set(cited))

        results.append({
            "id": c["id"], "question": c["question"], "intent": r["intent"],
            "expected": c["expected_docs"], "retrieved": retrieved, "cited": cited,
            "retrieved_ok": retrieved_ok, "cited_ok": cited_ok,
            "passed": retrieved_ok and cited_ok, "elapsed_ms": r["elapsed_ms"],
        })
    passed = sum(x["passed"] for x in results)
    return {"summary": {"total": len(results), "passed": passed,
                        "pass_rate": round(passed / len(results), 3)},
            "results": results}


def main():
    report = run_evals()
    for r in report["results"]:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"[{mark}] {r['id']:<22} retrieved={str(r['retrieved_ok']):<5} "
              f"cited={str(r['cited_ok']):<5} {r['elapsed_ms']:>5} ms")
        if not r["passed"]:
            print(f"       expected={r['expected']} retrieved={r['retrieved']} cited={r['cited']}")
    s = report["summary"]
    print(f"\n{s['passed']}/{s['total']} passed (pass rate {s['pass_rate']:.0%})")
    Path(REPORT_FILE).parent.mkdir(parents=True, exist_ok=True)
    Path(REPORT_FILE).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Report -> {REPORT_FILE}")
    sys.exit(0 if s["passed"] == s["total"] else 1)


if __name__ == "__main__":
    main()