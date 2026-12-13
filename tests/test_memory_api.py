"""Public memory v1 contract, using temporary source evidence only."""

import io
import json
import sqlite3
import struct
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

import pytest

from agents_rag import db
from agents_rag.api.v1 import (
    MAX_FRAME,
    Conflict,
    MemoryService,
    encode,
    read_frame,
)
from tests.test_memory import _evidence


def request(op, key=None, **args):
    return read_frame(
        io.BytesIO(
            encode(
                {
                    "version": 1,
                    "request_id": key or uuid4().hex,
                    "command": {"op": "memory_" + op, **args},
                }
            )
        )
    )


def stage(api, evidence, content="Do this", **kwargs):
    result = api.execute(
        request(
            "preview",
            kind="procedure",
            content=content,
            evidence_ids=[evidence],
            **kwargs,
        )
    )
    return result["proposals"][0]


def decide(api, proposal, value="accept"):
    return api.execute(request("decide", digest=proposal["digest"], decision=value))[
        "receipt"
    ]


@pytest.fixture
def profile(tmp_db):
    evidence = _evidence(tmp_db)
    return MemoryService(tmp_db, "docs"), evidence


def test_preview_is_inert_and_receipt_survives_reopen(profile, tmp_path):
    api, evidence = profile
    draft = stage(api, evidence)
    assert draft["evidence"][0]["excerpt"] == "Verified source text"
    assert not db.list_memories(api.conn, "docs")
    assert api.execute(request("pending"))["proposals"] == [draft]
    receipt = decide(api, draft)
    assert receipt["verification"] == "unverified"
    edit = stage(
        api,
        evidence,
        "Revision",
        memory_id=receipt["id"],
        expected_revision=receipt["revision_id"],
    )
    update = decide(api, edit)
    with closing(sqlite3.connect(tmp_path / "test.db")) as conn:
        again = MemoryService(conn, "docs")
        assert decide(again, draft) == receipt
        assert decide(again, edit) == update
        with pytest.raises(Conflict, match="Idempotency"):
            decide(again, edit, "reject")
        assert len(db.list_memories(conn, "docs", include_history=True)) == 2
        assert not again.execute(request("pending"))["proposals"]


def test_request_key_and_scope(profile, monkeypatch):
    monkeypatch.setenv("SWITCHYARD_DREAM_MODEL", "off")
    api, evidence = profile
    key = uuid4().hex
    draft = stage(api, evidence, key=key)
    assert stage(api, evidence, key=key) == draft
    with pytest.raises(Conflict, match="Idempotency"):
        stage(api, evidence, "changed", key=key)
    other = MemoryService(api.conn, "other")
    with pytest.raises(Conflict, match="EvidenceUnavailable"):
        stage(other, evidence)
    with pytest.raises(Conflict, match="UnknownProposal"):
        decide(other, draft)
    assert not other.execute(request("pending"))["proposals"]
    assert other.execute(request("list")) == {
        "scope": "other",
        "dream_model": "off",
        "evidence": [],
        "notes": [],
    }


def test_atomic_rollback_on_receipt_failure(profile):
    api, evidence = profile
    draft = stage(api, evidence)
    api.conn.execute("""CREATE TRIGGER fail_receipt BEFORE UPDATE ON bk_memory_previews_v1
        BEGIN SELECT RAISE(ABORT, 'no space'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        decide(api, draft)
    assert not db.list_memories(api.conn, "docs")
    api.conn.execute("DROP TRIGGER fail_receipt")
    assert decide(api, draft)["status"] == "active"


def test_concurrent_process_connections_cannot_overwrite(profile, tmp_path):
    api, evidence = profile
    saved = decide(api, stage(api, evidence))
    edits = [
        stage(
            api,
            evidence,
            t,
            memory_id=saved["id"],
            expected_revision=saved["revision_id"],
        )
        for t in ("a", "b")
    ]

    def race(proposal):
        with closing(sqlite3.connect(tmp_path / "test.db")) as conn:
            try:
                return decide(MemoryService(conn, "docs"), proposal)["status"]
            except Conflict as exc:
                return str(exc)

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(race, edits)) == ["RevisionConflict", "active"]


def test_deprecate_between_preview_and_commit(profile):
    api, evidence = profile
    draft = stage(api, evidence)
    db.save_deprecated(api.conn, "decision.md", "incorrect")
    with pytest.raises(Conflict, match="EvidenceChanged"):
        decide(api, draft)
    assert not db.list_memories(api.conn, "docs")
    assert decide(api, draft, "reject")["decision"] == "reject"


def test_dream_stale_and_rejection_suppression(profile):
    api, evidence = profile
    saved = decide(api, stage(api, evidence))
    _evidence(api.conn, text="new revision")
    [proposal] = api.execute(request("dream"))["proposals"]
    assert (
        proposal["status"] == "conflicted" and proposal["before"]["id"] == saved["id"]
    )
    assert not proposal["evidence"][0]["current"]
    assert db.list_memories(api.conn, "docs")[0]["status"] == "active"
    decide(api, proposal, "reject")
    assert not api.execute(request("dream"))["proposals"]
    assert db.list_memories(api.conn, "docs")[0]["revision_id"] == saved["revision_id"]


def test_dream_deduplicates_only_exact_matches_and_rechecks_keeper(profile):
    api, evidence = profile
    other = _evidence(api.conn, path="independent.md")
    first = decide(api, stage(api, evidence))
    second = decide(api, stage(api, evidence))
    decide(api, stage(api, other))
    db.save_memory(
        api.conn,
        scope="docs",
        kind="procedure",
        content="Do this",
        evidence_ids=[evidence],
        valid_to="2050-01-01",
    )
    [candidate] = api.execute(request("dream"))["proposals"]
    assert (
        candidate["keeper"]["id"] == second["id"]
        and candidate["before"]["id"] == first["id"]
    )
    edit = stage(
        api,
        evidence,
        "correction",
        memory_id=second["id"],
        expected_revision=second["revision_id"],
    )
    decide(api, edit)
    with pytest.raises(Conflict, match="RevisionConflict"):
        decide(api, candidate)
    assert not api.execute(request("dream"))["proposals"]


def test_accept_dream_and_preserve_history(profile):
    api, evidence = profile
    for _ in range(2):
        decide(api, stage(api, evidence))
    [proposal] = api.execute(request("dream"))["proposals"]
    result = decide(api, proposal)
    assert result["status"] == "superseded"
    assert decide(api, proposal) == result
    assert len(db.list_memories(api.conn, "docs", include_history=True)) == 3
    assert not api.execute(request("dream"))["proposals"]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\x00",
        struct.pack(">I", MAX_FRAME + 1),
        encode({}),
        encode({"version": 2}),
        encode({}) + b"extra",
    ],
)
def test_invalid_frames(data):
    with pytest.raises(ValueError):
        read_frame(io.BytesIO(data))


def test_stdio_roundtrip_and_missing_profile(profile, tmp_path):
    dbpath = tmp_path / "test.db"
    msg = request("list").model_dump(mode="json")

    def run(path):
        data = subprocess.check_output(
            [
                sys.executable,
                "-m",
                "agents_rag.api.v1",
                "--db",
                str(path),
                "--scope",
                "docs",
            ],
            input=encode(msg),
            timeout=10,
        )
        assert len(data) == 4 + struct.unpack(">I", data[:4])[0]
        result = json.loads(data[4:])
        assert result["request_id"] == msg["request_id"]
        return result

    assert run(dbpath)["result"]["evidence"][0]["id"] == profile[1]
    missing = tmp_path / "missing.db"
    assert run(missing)["error"] == "MissingProfile" and not missing.exists()


def test_repeated_evidence_reads_only_current_binding(profile, monkeypatch):
    api, evidence = profile
    for _ in range(5):
        decide(api, stage(api, evidence))
    monkeypatch.setattr(
        db, "get_evidence", lambda *_: pytest.fail("loaded full source")
    )
    queries = []
    api.conn.set_trace_callback(queries.append)
    assert all(n["sources_current"] for n in db.list_memories(api.conn, "docs"))
    assert sum("FROM evidence_segments" in sql for sql in queries) == 1
    db.save_deprecated(api.conn, "decision.md", "withdrawn")
    assert not any(n["sources_current"] for n in db.list_memories(api.conn, "docs"))


def test_decided_preview_releases_excerpts_and_preserves_receipt(profile):
    api, evidence = profile
    key = uuid4().hex
    preview = stage(api, evidence, key=key)
    receipt = decide(api, preview, "reject")
    assert api.conn.execute("SELECT body FROM bk_memory_previews_v1").fetchone() == (
        "{}",
    )
    replay = request(
        "preview", key=key, kind="procedure", content="Do this", evidence_ids=[evidence]
    )
    assert api.execute(replay)["receipt"] == receipt


def test_dream_stale_recheck_and_accept(profile):
    api, evidence = profile
    decide(api, stage(api, evidence))
    db.save_deprecated(api.conn, "decision.md", "withdrawn")
    [preview] = api.execute(request("dream"))["proposals"]
    assert decide(api, preview)["status"] == "conflicted"
    assert not api.execute(request("dream"))["proposals"]


def test_huge_legacy_revision_does_not_block_pending_queue(profile):
    api, evidence = profile
    record = db.save_memory(
        api.conn,
        scope="docs",
        kind="procedure",
        content="x" * MAX_FRAME,
        evidence_ids=[evidence],
    )
    with pytest.raises(Conflict, match="PreviewTooLarge"):
        stage(
            api,
            evidence,
            memory_id=record["id"],
            expected_revision=record["revision_id"],
        )
    assert not api.execute(request("pending"))["proposals"]
    note = stage(api, evidence, "small note")
    decide(api, note)
    page = api.execute(request("list"))
    assert page["skipped"] == 1 and len(page["notes"]) == 1
    assert page["notes"][0]["content"] == "small note"


def test_api_is_scoped_to_existing_compatible_profiles(tmp_db):
    with pytest.raises(Conflict, match="InvalidScope"):
        MemoryService(tmp_db, "*")
    with (
        closing(sqlite3.connect(":memory:")) as empty,
        pytest.raises(Conflict, match="IncompatibleProfile"),
    ):
        MemoryService(empty, "docs")
    with tmp_db:
        tmp_db.execute("UPDATE schema_migrations SET checksum='wrong'")
    with pytest.raises(Conflict, match="IncompatibleProfile"):
        MemoryService(tmp_db, "docs")
