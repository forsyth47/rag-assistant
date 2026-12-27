"""Req 09: automated ingestion + re-index checks (Phase 1)."""
import pytest
from src import ingest

DOC_A = """TITLE: Test VPN Guide
TOPIC: vpn
LAST_UPDATED: 2026-01-01
VERSION: 1

Connect to vpn.meridian.com with Cisco Secure Client. Marker OLD-TOKEN-123.
If this does not resolve the issue, contact the Service Desk at helpdesk@meridian.com or ext. 4357.
"""

DOC_B = DOC_A.replace("Test VPN Guide", "Test Wi-Fi Guide").replace("vpn", "wifi")


@pytest.fixture()
def corpus(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "vpn-test.txt").write_text(DOC_A, encoding="utf-8")
    (raw / "wifi-test.txt").write_text(DOC_B, encoding="utf-8")
    return raw


@pytest.fixture()
def db(tmp_path):
    return ingest.get_vectorstore(str(tmp_path / "db"))


def test_ingestion_stores_chunks_with_metadata(corpus, db):
    stats = ingest.ingest_directory(corpus, db=db)
    assert len(stats) == 2 and all(s["chunks"] >= 1 for s in stats)
    got = db.get(include=["metadatas"])
    assert len(got["ids"]) == sum(s["chunks"] for s in stats)
    assert all({"source", "topic", "last_updated", "section"} <= set(m)
               for m in got["metadatas"])


def test_reingest_same_files_no_duplication(corpus, db):
    ingest.ingest_directory(corpus, db=db)
    n1 = len(db.get()["ids"])
    stats = ingest.ingest_directory(corpus, db=db)
    assert len(db.get()["ids"]) == n1
    assert all(s["replaced"] >= 1 for s in stats)


def test_changed_document_replaces_old_content(corpus, db):
    ingest.ingest_directory(corpus, db=db)
    p = corpus / "vpn-test.txt"
    p.write_text(DOC_A.replace("OLD-TOKEN-123", "NEW-TOKEN-456")
                      .replace("2026-01-01", "2026-02-01"), encoding="utf-8")
    ingest.ingest_file(p, db=db)
    got = db.get(where={"source": "vpn-test.txt"}, include=["documents"])
    joined = "\n".join(got["documents"])
    assert "OLD-TOKEN-123" not in joined and "NEW-TOKEN-456" in joined
    assert len(got["ids"]) == 1          # replaced, not duplicated (req 01)


def test_removed_file_is_pruned(corpus, db):
    ingest.ingest_directory(corpus, db=db)
    (corpus / "wifi-test.txt").unlink()
    ingest.ingest_directory(corpus, db=db)
    sources = {m["source"] for m in db.get(include=["metadatas"])["metadatas"]}
    assert sources == {"vpn-test.txt"}


def test_header_parsing():
    meta, body = ingest.parse_header(DOC_A, "vpn-test.txt")
    assert meta == {"title": "Test VPN Guide", "topic": "vpn",
                    "last_updated": "2026-01-01", "version": 1}
    assert body.startswith("Connect to")