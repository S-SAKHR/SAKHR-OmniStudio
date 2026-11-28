from fastapi.testclient import TestClient
import core.storage as storage
from core.anki_export import flashcards_to_csv
from router_api import app, extract_youtube_id


def test_flashcards_to_csv():
    sample = (
        "Q1: What is the primary plasma protein maintaining oncotic pressure?\n"
        "A1: Albumin.\n\n"
        "**Q2:** What does the Frank-Starling law state?\n"
        "**A2:** Increased ventricular filling increases stroke volume."
    )
    csv_out = flashcards_to_csv(sample)
    assert "Albumin." in csv_out
    assert "Frank-Starling" in csv_out
    assert len(csv_out.strip().splitlines()) == 2


def test_extract_youtube_id():
    assert extract_youtube_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtu.be/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_youtube_id("https://youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"


def test_sqlite_storage_crud(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    storage.init_db()

    entry_id = storage.save_entry("Renal Lecture", "summary", "GeminiLite", "Key points...")
    assert entry_id > 0

    items = storage.list_entries()
    assert len(items) == 1
    assert items[0]["title"] == "Renal Lecture"

    fetched = storage.get_entry(entry_id)
    assert fetched is not None
    assert fetched["content"] == "Key points..."

    assert storage.delete_entry(entry_id) is True
    assert storage.get_entry(entry_id) is None


def test_fastapi_health_and_history(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "api_test.db")

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"

        hist = client.get("/history")
        assert hist.status_code == 200
        assert hist.json() == {"items": []}
