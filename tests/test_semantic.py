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
