"""Phase 1 (req 01): load -> parse header -> split -> embed -> upsert into Chroma.

Re-indexing a changed file deletes its old chunks first (delete-by-source),
then re-adds content-hash-keyed chunks, so nothing is ever duplicated.
Run:  uv run python -m src.ingest
"""
from __future__ import annotations

import argparse
import hashlib
import re
from functools import lru_cache
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

RAW_DIR = "data/raw"
DB_DIR = "data/vectordb"
COLLECTION = "meridian_it_kb"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 2000      # ~500 tokens (chars / 4)
CHUNK_OVERLAP = 200

_HEADER_RE = re.compile(
    r"TITLE:\s*(?P<title>.+?)\s*\n"
    r"TOPIC:\s*(?P<topic>[a-z]+)\s*\n"
    r"LAST_UPDATED:\s*(?P<last_updated>\d{4}-\d{2}-\d{2})\s*\n"
    r"VERSION:\s*(?P<version>\d+)",
    re.IGNORECASE,
)

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, add_start_index=True
)


def load_text(path: Path) -> str:
    """Plain text or PDF -> one string (req 01: PDF and/or .txt)."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="replace")


def parse_header(text: str, filename: str) -> tuple[dict, str]:
    """Return (metadata, body). Falls back to filename-derived metadata."""
    text = text.lstrip()
    m = _HEADER_RE.match(text)
    if m:
        meta = m.groupdict()
        meta["version"] = int(meta["version"])
        return meta, text[m.end():].strip()
    return ({"title": Path(filename).stem.replace("-", " ").title(),
             "topic": "general", "last_updated": "", "version": 0}, text)


def _section_for(body: str, start: int, idx: int) -> str:
    """Nearest preceding 'Heading:' line, else a passage number (req 03)."""
    headings = [ln.strip().rstrip(":") for ln in body[:start].splitlines()
                if ln.strip().endswith(":") and len(ln.strip()) < 80]
    return headings[-1] if headings else f"passage {idx}"


def chunk_document(path: Path) -> list[Document]:
    meta, body = parse_header(load_text(path), path.name)
    base = {"source": path.name, **meta}
    chunks = _splitter.split_documents([Document(page_content=body, metadata=base)])
    out = []
    for i, d in enumerate(chunks, 1):
        chunk = d.page_content.strip()
        if not chunk:
            continue
        h = hashlib.sha1(chunk.encode("utf-8")).hexdigest()[:16]
        d.page_content = chunk
        d.metadata["chunk_id"] = f"{path.name}::{h}"      # design decision 1
        d.metadata["section"] = _section_for(body, d.metadata.get("start_index", 0), i)
        out.append(d)
    return out


@lru_cache(maxsize=1)
def get_embeddings():
    """Local, free, loaded once per process (shared with assistant.py)."""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(persist_dir: str = DB_DIR) -> Chroma:
    """Single source of truth for DB config — assistant.py must use this too."""
    return Chroma(
        collection_name=COLLECTION,
        persist_directory=persist_dir,
        embedding_function=get_embeddings(),
        collection_metadata={"hnsw:space": "cosine"},  # relevance = 1 - distance
    )


def ingest_file(path: Path, db: Chroma | None = None) -> dict:
    """Delete this file's old chunks, then add the new ones (no duplication)."""
    db = db if db is not None else get_vectorstore()
    docs = chunk_document(path)
    n_old = len(db.get(where={"source": path.name})["ids"])
    if n_old:
        db.delete(where={"source": path.name})
    unique = {d.metadata["chunk_id"]: d for d in docs}   # dedupe identical chunks
    if unique:
        db.add_documents(list(unique.values()), ids=list(unique.keys()))
    return {"source": path.name, "chunks": len(unique), "replaced": n_old}


def ingest_directory(raw_dir: str | Path = RAW_DIR, db: Chroma | None = None) -> list[dict]:
    raw = Path(raw_dir)
    db = db if db is not None else get_vectorstore()
    files = sorted(p for p in raw.iterdir() if p.suffix.lower() in {".txt", ".pdf"})
    stats = [ingest_file(p, db) for p in files]
    # prune chunks whose source file was removed from data/raw
    present = {p.name for p in files}
    got = db.get(include=["metadatas"])
    stale = {m["source"] for m in got["metadatas"] if m.get("source") not in present}
    for s in sorted(stale):
        db.delete(where={"source": s})
    return stats


def main():
    ap = argparse.ArgumentParser(description="Ingest data/raw into the persistent Chroma store.")
    ap.add_argument("--raw-dir", default=RAW_DIR)
    ap.add_argument("--db-dir", default=DB_DIR)
    args = ap.parse_args()
    db = get_vectorstore(args.db_dir)
    stats = ingest_directory(args.raw_dir, db)
    for s in stats:
        print(f"{s['source']:<28} {s['chunks']:>3} chunks (replaced {s['replaced']})")
    print(f"Done: {len(stats)} documents, {sum(s['chunks'] for s in stats)} chunks -> {args.db_dir}")


if __name__ == "__main__":
    main()