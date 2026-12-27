import pytest
from pathlib import Path

from src import ingest
import src.assistant as assistant_mod

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.fixture(scope="session")
def vector_db(tmp_path_factory):
    if not RAW.exists() or not any(RAW.glob("*.txt")):
        pytest.skip("data/raw is not populated")
    tmp = tmp_path_factory.mktemp("rag")
    db = ingest.get_vectorstore(str(tmp / "vectordb"))
    ingest.ingest_directory(RAW, db=db)
    mp = pytest.MonkeyPatch()
    mp.setattr(assistant_mod, "DB_DIR", str(tmp / "vectordb"))
    mp.setattr(assistant_mod, "LOG_FILE", str(tmp / "queries.jsonl"))
    yield db
    mp.undo()