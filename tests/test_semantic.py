"""Model-independent contracts for local memory ranking."""

from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from agents_rag import db
from agents_rag.api import semantic
from agents_rag.api.v1 import Conflict, MemoryService
from tests.test_memory import _evidence, _save
from tests.test_memory_api import request


@pytest.fixture
def profile(tmp_db):
    return MemoryService(tmp_db, "docs"), _evidence(tmp_db)


@pytest.fixture
def encoder(monkeypatch, tmp_db):
    class Fixed:
        dim = 2
        profile = "one"
        calls: ClassVar[list[str]] = []

        def windows(self, text):
            yield text

        def encode(self, texts):
            assert not tmp_db.in_transaction
            self.calls.extend(texts)
            return [[3, 0] if t in ("storage", "SQLite") else [0, 5] for t in texts]

    monkeypatch.setattr(semantic, "Encoder", Fixed)
    return Fixed


def search(api, query="storage", cursor=None):
    return api.execute(request("search", query=query, semantic=True, cursor=cursor))


def test_rank_before_page_and_invalidate_cache(profile, encoder):
    api, evidence = profile
    saved = _save(api.conn, evidence, content="SQLite")
    for i in range(24):
        _save(api.conn, evidence, content=f"other {i}")
    page = search(api)
    assert page["notes"][0]["revision_id"] == saved["revision_id"]
    assert page["notes"][0]["score"] == 1
    assert page["notes"][1]["score"] == 0
    assert len(page["notes"]) == 20
    assert len(encoder.calls) == 26
    after = search(api, cursor=page["next_cursor"])
    assert after["next_cursor"] is None
    ids = {n["revision_id"] for n in page["notes"] + after["notes"]}
    assert len(ids) == 25
    assert len(encoder.calls) == 27 and encoder.calls[-1] == "storage"
    with pytest.raises(Conflict, match="InvalidCursor"):
        search(api, "other", page["next_cursor"])
    encoder.profile = "two"
    encoder.calls.clear()
    with pytest.raises(Conflict, match="InvalidCursor"):
        search(api, cursor=page["next_cursor"])
    assert len(encoder.calls) == 26
    _save(
        api.conn,
        evidence,
        content="changed",
        memory_id=saved["id"],
        expected_revision=saved["revision_id"],
    )
    encoder.calls.clear()
    assert search(api)["notes"][0]["content"] == "changed"
    assert encoder.calls == ["storage", "changed"]


def test_scope_and_current_sources_filter_before_inference(profile, encoder):
    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    _save(api.conn, evidence, content="withdrawn", status="retracted")
    _save(api.conn, evidence, content="past", valid_to="2000-01-01")
    _save(api.conn, evidence, content="future", valid_from="2999-01-01")
    _save(api.conn, _evidence(api.conn, path="old.md"), content="stale")
    db.save_deprecated(api.conn, "old.md", "obsolete")
    _save(
        api.conn, _evidence(api.conn, scope="other"), scope="other", content="private"
    )
    assert len(search(api)["notes"]) == 1
    assert encoder.calls == ["storage", "SQLite"]


def test_withdrawal_during_encoding_is_rechecked(profile, encoder, monkeypatch):
    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    original = encoder.encode

    def withdraw(self, texts):
        if "SQLite" in texts:
            db.save_deprecated(api.conn, "decision.md", "obsolete")
        return original(self, texts)

    monkeypatch.setattr(encoder, "encode", withdraw)
    assert not search(api)["notes"]


def test_offline_error_and_literal_mode(profile, monkeypatch):
    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    monkeypatch.setenv("SWITCHYARD_EMBEDDING_MODEL", "not/a/local/directory")
    with pytest.raises(Conflict, match="EmbeddingUnavailable"):
        search(api)
    with pytest.raises(Conflict, match="SearchQueryRequired"):
        search(api, "   ")
    assert (
        api.execute(request("search", query="sql"))["notes"][0]["content"] == "SQLite"
    )


@pytest.mark.parametrize("bad", [[[0, 0]], [[np.nan, 1]], [[1, 2, 3]]])
def test_bad_vectors(profile, encoder, monkeypatch, bad):
    monkeypatch.setattr(encoder, "encode", lambda *_: bad)
    with pytest.raises(Conflict, match="EmbeddingUnavailable"):
        search(profile[0])


def test_windows_cover_the_tail():
    encoder = semantic.Encoder.__new__(semantic.Encoder)
    encoder.limit = 16
    encoder.model = SimpleNamespace(
        tokenizer=SimpleNamespace(encode=lambda text, **kw: list(text))
    )
    text = "длинный текст " * 80 + "SQLite"
    parts = list(encoder.windows(text))
    assert "".join(parts) == text
    assert max(map(len, parts)) <= 16


def test_worker_reuses_one_encoder_across_frames(
    profile, tmp_path, encoder, monkeypatch
):
    import json
    from io import BytesIO

    from agents_rag.api.v1 import encode, serve

    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    api.conn.commit()
    (tmp_path / "modules.json").write_text("[]")
    monkeypatch.setenv("SWITCHYARD_EMBEDDING_MODEL", str(tmp_path))
    loads = []
    monkeypatch.setattr(encoder, "__init__", lambda self: loads.append(self))
    commands = [
        request("search", query="storage", semantic=True),
        request("preview", content="draft", evidence_ids=[evidence], kind="fact"),
        request("search", query="plain"),
        request("search", query="other", semantic=True),
    ]
    stream = BytesIO(b"".join(encode(cmd.model_dump()) for cmd in commands))
    output = BytesIO()
    args = SimpleNamespace(semantic_worker=True, db=tmp_path / "test.db", scope="docs")
    serve(args, stream, output)
    output.seek(0)
    replies = []
    for cmd in commands:
        size = int.from_bytes(output.read(4), "big")
        reply = json.loads(output.read(size))
        assert reply["request_id"] == cmd.request_id
        replies.append(reply)
    assert not output.read()
    assert replies[0]["result"]["notes"][0]["score"] == 1
    assert replies[1]["error"] == replies[2]["error"] == "InvalidSearch"
    assert replies[3]["result"]["notes"][0]["score"] == 0
    assert not api.execute(request("pending"))["proposals"]
    assert len(loads) == 1 and encoder.calls == ["storage", "SQLite", "other"]


def test_encoder_cache_reloads_after_replace_and_recovers(
    tmp_path, monkeypatch, encoder
):
    monkeypatch.setenv("SWITCHYARD_EMBEDDING_MODEL", str(tmp_path))
    config = tmp_path / "modules.json"
    cache = semantic.EncoderCache()
    with pytest.raises(semantic.Unavailable):
        cache.get()
    config.write_text("[]")
    original = cache.get()
    assert original is cache.get()
    replacement = tmp_path / "new"
    replacement.write_text("{}")
    replacement.replace(config)
    assert cache.get() is not original
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    with monkeypatch.context() as patch:
        patch.setattr(encoder, "__init__", lambda self: weights.unlink())
        with pytest.raises(semantic.Unavailable):
            cache.get()
    assert isinstance(cache.get(), encoder)


@pytest.mark.parametrize("value", [1.5, 37, "abcdefgh", b"\x00" * 8, b"broken"])
def test_semantic_cache_repairs_invalid_sqlite_values(profile, encoder, value):
    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    original = search(api)
    with api.conn:
        api.conn.execute("UPDATE bk_memory_vectors_v1 SET vectors=?", (value,))
    encoder.calls.clear()
    assert search(api) == original
    assert encoder.calls == ["storage", "SQLite"]
    encoder.calls.clear()
    assert search(api) == original
    assert encoder.calls == ["storage"]


@pytest.mark.parametrize("existing", [False, True])
def test_cache_contention_does_not_block_ranking(profile, encoder, tmp_path, existing):
    import sqlite3
    from contextlib import closing

    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    if existing:
        search(api)
    _save(api.conn, evidence, content="more data")
    api.conn.commit()
    api.conn.execute("PRAGMA busy_timeout=125")
    timeouts = []
    api.conn.set_trace_callback(lambda sql: timeouts.append(sql.lower()))
    with closing(sqlite3.connect(tmp_path / "test.db")) as writer:
        writer.execute("BEGIN IMMEDIATE")
        encoder.calls.clear()
        during = search(api)
        assert len(during["notes"]) == 2
        assert ("SQLite" in encoder.calls) == (not existing)
        assert "pragma busy_timeout=0" in timeouts
        assert api.conn.execute("PRAGMA busy_timeout").fetchone() == (125,)
        assert not api.conn.in_transaction
        writer.rollback()
    encoder.calls.clear()
    assert search(api) == during
    assert "more data" in encoder.calls
    encoder.calls.clear()
    assert search(api) == during
    assert encoder.calls == ["storage"]


def test_cache_write_propagates_unrelated_errors(tmp_db):
    import sqlite3

    timeout = tmp_db.execute("PRAGMA busy_timeout").fetchone()
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        semantic._write_cache(tmp_db, "INSERT INTO missing_table VALUES(1)")
    assert not tmp_db.in_transaction
    assert tmp_db.execute("PRAGMA busy_timeout").fetchone() == timeout


def test_diverse_search_preserves_all_revisions_and_cosine(profile, encoder):
    api, evidence = profile
    other = _save(api.conn, evidence, content="The worker uses a bounded queue")
    for i in range(45):
        _save(
            api.conn, evidence, content=f"Worker {i} completed the nightly batch job."
        )
    page = search(api, "worker")
    assert page["notes"][1]["revision_id"] == other["revision_id"]
    notes = page["notes"]
    while page["next_cursor"]:
        page = search(api, "worker", page["next_cursor"])
        notes.extend(page["notes"])
    assert len(notes) == len({n["revision_id"] for n in notes}) == 46
    assert {n["score"] for n in notes} == {1}
    assert [n["rank_score"] for n in notes] == [1, 1] + [0.5] * 44


def test_diverse_search_rewards_literal_and_fuzzy_matches():
    notes = [
        {"content": "unrelated text", "score": 0.44},
        {"content": "restore from the archive", "score": 0.4},
        {"content": "Regional archives", "score": 0.4},
    ]
    semantic.diversify(notes, "ARCHIVES")
    assert [n["score"] for n in notes] == [0.4, 0.4, 0.44]
    assert notes[0]["content"] == "Regional archives"
    assert notes[0]["rank_score"] > notes[1]["rank_score"]


def test_warmup_is_private_and_never_indexes_notes(
    profile, tmp_path, encoder, monkeypatch
):
    from agents_rag.api.v1 import Request, Warmup

    api, evidence = profile
    _save(api.conn, evidence, content="SQLite")
    api.conn.commit()
    cmd = Request(version=1, request_id="f" * 32, command=Warmup(op="semantic_warmup"))
    with pytest.raises(Conflict, match="InvalidSearch"):
        api.execute(cmd)
    cache = semantic.EncoderCache()
    worker = MemoryService(api.conn, "docs", encoders=cache)
    monkeypatch.setenv("SWITCHYARD_EMBEDDING_MODEL", str(tmp_path))
    with pytest.raises(Conflict, match="EmbeddingUnavailable"):
        worker.execute(cmd)
    (tmp_path / "modules.json").write_text("[]")
    loads = []
    monkeypatch.setattr(encoder, "__init__", lambda self: loads.append(self))
    assert worker.execute(cmd) == {"scope": "docs", "ready": True}
    assert encoder.calls == ["warmup"]
    assert not api.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='bk_memory_vectors_v1'"
    ).fetchone()
    assert search(worker)["notes"][0]["content"] == "SQLite"
    assert len(loads) == 1
    assert encoder.calls == ["warmup", "storage", "SQLite"]


def test_profile_quality_is_read_only_scoped_and_redacted(
    profile, tmp_path, encoder, monkeypatch
):
    import json

    from tests.benchmark_semantic_quality import evaluate, profile_cases

    api, evidence = profile
    saved = _save(api.conn, evidence, content="SQLite")
    _save(api.conn, evidence, content="expired", valid_to="2000-01-01")
    _save(
        api.conn, _evidence(api.conn, scope="other"), scope="other", content="private"
    )
    api.conn.commit()
    monkeypatch.setattr(semantic, "model_stamp", list)
    cases = tmp_path / "labels.jsonl"
    cases.write_text(
        json.dumps({"query": "storage", "revision_id": saved["revision_id"]})
    )
    path = tmp_path / "test.db"
    report = evaluate(*profile_cases(path, "docs", cases))
    assert report == {"notes": 1, "queries": [{"line": 1, "cosine": 1, "hybrid": 1}]}
    assert encoder.calls == ["storage", "SQLite"]
    assert not api.conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name='bk_memory_vectors_v1'"
    ).fetchone()
    with pytest.raises(ValueError, match="ineligible target on line 1"):
        profile_cases(path, "other", cases)
