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
        cmd = request("decide", digest=proposal["digest"], decision="accept")
        reply, _ = run_stdio(tmp_path / "test.db", cmd)
        if "error" in reply:
            return reply["error"]
        return reply["result"]["receipt"]["status"]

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


def run_stdio(path, cmd):
    child = subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "agents_rag.api.v1",
            "--db",
            str(path),
            "--scope",
            "docs",
        ],
        input=encode(cmd.model_dump(mode="json")),
        timeout=10,
        capture_output=True,
        check=True,
    )
    data = child.stdout
    assert len(data) == 4 + struct.unpack(">I", data[:4])[0]
    result = json.loads(data[4:])
    assert result["request_id"] == cmd.request_id
    return result, child.stderr


def test_stdio_roundtrip_and_missing_profile(profile, tmp_path):
    result, _ = run_stdio(tmp_path / "test.db", request("list"))
    assert result["result"]["evidence"][0]["id"] == profile[1]
    missing = tmp_path / "missing.db"
    reply, _ = run_stdio(missing, request("list"))
    assert reply["error"] == "MissingProfile" and not missing.exists()


def test_stdio_busy_is_retryable(profile, tmp_path):
    api, _ = profile
    cmd = request("dream")
    path = tmp_path / "test.db"
    with api.conn:
        api.conn.execute("BEGIN IMMEDIATE")
        reply, stderr = run_stdio(path, cmd)
        assert reply["error"] == "Busy"
        assert b"OperationalError" in stderr
    reply, _ = run_stdio(path, cmd)
    assert reply["result"]["proposals"] == []


def test_repeated_evidence_reads_only_current_binding(profile, monkeypatch):
    api, evidence = profile
    for _ in range(5):
        decide(api, stage(api, evidence))
    monkeypatch.setattr(
        db, "get_evidence", lambda *_: pytest.fail("loaded full source")
    )
    decide(api, stage(api, evidence, "without full source"))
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


def test_dream_scans_past_active_and_archived_pages(profile):
    api, evidence = profile
    oldest = decide(api, stage(api, evidence, "same"))
    stale = decide(api, stage(api, _evidence(api.conn, path="old.md")))
    _evidence(api.conn, path="old.md", text="updated")
    for status in ("active", "retracted"):
        for i in range(100):
            db.save_memory(
                api.conn,
                scope="docs",
                kind="procedure",
                content=str(i),
                evidence_ids=[evidence],
                status=status,
            )
    keeper = decide(api, stage(api, evidence, "same"))
    conflict, duplicate = api.execute(request("dream"))["proposals"]
    assert conflict["before"]["id"] == stale["id"]
    assert duplicate["before"]["id"] == oldest["id"]
    assert duplicate["keeper"]["id"] == keeper["id"]
    for proposal in (conflict, duplicate):
        decide(api, proposal)
    assert not api.execute(request("dream"))["proposals"]


@pytest.mark.parametrize("replace", [False, True])
def test_reviewed_conflict_recovery(profile, replace):
    api, evidence = profile
    decide(api, stage(api, evidence))
    db.save_deprecated(api.conn, "decision.md", "withdrawn")
    [candidate] = api.execute(request("dream"))["proposals"]
    conflict = decide(api, candidate)
    edit = {"memory_id": conflict["id"], "expected_revision": conflict["revision_id"]}
    with pytest.raises(Conflict, match="EvidenceChanged"):
        stage(api, evidence, **edit)
    db.remove_deprecated(api.conn, "decision.md")
    if replace:
        evidence = _evidence(api.conn, text="correction")
    proposal = stage(api, evidence, **edit)
    assert proposal["before"]["status"] == "conflicted"
    assert decide(api, proposal)["status"] == "active"
    with pytest.raises(Conflict, match="RevisionConflict"):
        stage(api, evidence, **edit)


@pytest.mark.parametrize("status", ["retracted", "superseded"])
def test_other_inactive_notes_cannot_be_restored(profile, status):
    api, evidence = profile
    note = db.save_memory(
        api.conn,
        scope="docs",
        kind="procedure",
        content="old",
        evidence_ids=[evidence],
        status=status,
    )
    with pytest.raises(Conflict, match="MemoryNotActive"):
        stage(
            api, evidence, memory_id=note["id"], expected_revision=note["revision_id"]
        )


@pytest.mark.parametrize(
    "hidden",
    [
        "\u00ad",
        "\u061c",
        "\u200b",
        "\u200d",
        "\u200f",
        "\u2060",
        "\u2064",
        "\ufeff",
        "\U000e0061",
        "\U000e007f",
        "\U000e0100",
        "\U000e01ef",
    ],
)
def test_reject_invisible_drafts(profile, hidden):
    with pytest.raises(Conflict, match="InvalidDraft"):
        stage(*profile, content="Build" + hidden)


def test_read_complete_scoped_evidence_after_source_change(profile):
    api, _ = profile
    text = "😺" * 410 + "\x00" + "я" * 20000 + "only on staging"
    evidence = _evidence(api.conn, text=text)
    [span] = stage(api, evidence)["evidence"]
    assert span["truncated"]
    _evidence(api.conn, text="replacement")
    offset = 0
    parts = []
    while offset is not None:
        result = api.execute(request("evidence", id=evidence, offset=offset))
        assert result["revision"] == span["revision"]
        assert len(encode(result)) <= MAX_FRAME + 4
        parts.append(result["text"])
        offset = result["next_offset"]
    assert len(parts) == 2 and "".join(parts) == text
    with pytest.raises(Conflict, match="EvidenceUnavailable"):
        MemoryService(api.conn, "other").execute(request("evidence", id=evidence))
    with pytest.raises(ValueError):
        request("evidence", id=evidence, offset=-1)


def test_pending_skips_stale_edits_without_losing_rejection(profile):
    api, evidence = profile
    good = stage(api, evidence, "valid")
    saved = decide(api, stage(api, evidence))
    edits = [
        stage(
            api,
            evidence,
            str(i),
            memory_id=saved["id"],
            expected_revision=saved["revision_id"],
        )
        for i in range(9)
    ]
    decide(api, edits.pop())
    with pytest.raises(Conflict, match="RevisionConflict"):
        decide(api, edits[0])
    pending = api.execute(request("pending"))
    assert pending["proposals"] == [good]
    assert pending["total"] == 9 and pending["stale"] == 8
    assert decide(api, edits[0], "reject")["decision"] == "reject"


def test_deprecation_is_scoped(profile):
    api, evidence = profile
    other = MemoryService(api.conn, "other")
    foreign = _evidence(api.conn, scope="other")
    decide(api, stage(api, evidence))
    decide(other, stage(other, foreign))
    with pytest.raises(ValueError, match="Ambiguous"):
        db.save_deprecated(api.conn, "decision.md", "unknown")
    db.save_deprecated(api.conn, "decision.md", "wrong", source="other")
    assert db.get_evidence(api.conn, foreign)["deprecated"]
    assert not db.get_evidence(api.conn, evidence).get("deprecated")
    assert not api.execute(request("dream"))["proposals"]
    assert api.execute(request("list"))["evidence"][0]["current"]
    assert other.execute(request("dream"))["proposals"][0]["status"] == "conflicted"
    assert not other.execute(request("list"))["evidence"]
    assert not db.remove_deprecated(api.conn, "decision.md", source="docs")
    assert db.remove_deprecated(api.conn, "decision.md", source="other")


def test_legacy_flags_survive_upgrade_and_can_be_split(profile, tmp_path):
    api, evidence = profile
    decide(api, stage(api, evidence))
    other = _evidence(api.conn, scope="other")
    with api.conn:
        api.conn.execute("DROP TABLE scoped_deprecated")
        api.conn.execute("INSERT INTO deprecated VALUES ('decision.md', 'legacy')")
    assert api.execute(request("dream"))["proposals"]
    assert db.get_evidence(api.conn, evidence)["deprecated"]
    with closing(db.init_db(str(tmp_path / "test.db"))) as conn:
        assert db.remove_deprecated(conn, "decision.md", source="docs")
        assert db.get_evidence(conn, other)["deprecation_notice"] == "legacy"
    assert not api.execute(request("dream"))["proposals"]


def test_api_takes_process_lock_before_sqlite(profile):
    api, _ = profile
    locks = []

    def trace(sql):
        if sql.startswith("BEGIN"):
            locks.append(db._write_lock._is_owned())

    api.conn.set_trace_callback(trace)
    api.execute(request("dream"))
    assert locks == [True]


def test_truncated_review_requires_every_page_per_digest(profile):
    api, other = profile
    text = "😺" * 410 + "\x00" + "я" * 20000 + " отменено"
    source = _evidence(api.conn, path="long.md", text=text)
    draft = stage(api, source)
    second = stage(api, source)
    key = draft["digest"]

    def read(offset):
        return api.execute(request("evidence", id=source, preview=key, offset=offset))

    api.execute(request("evidence", id=source))
    with pytest.raises(Conflict, match="EvidenceReviewRequired"):
        decide(api, draft)
    with pytest.raises(Conflict, match="EvidenceReviewRequired"):
        read(16384)
    with pytest.raises(Conflict, match="EvidenceUnavailable"):
        api.execute(request("evidence", id=other, preview=key))
    read_other = _evidence(api.conn, scope="other")
    with pytest.raises(Conflict, match="UnknownProposal"):
        MemoryService(api.conn, "other").execute(
            request("evidence", id=read_other, preview=key)
        )
    page = read(0)
    with pytest.raises(Conflict, match="EvidenceReviewRequired"):
        decide(api, draft)
    assert page["text"] + read(page["next_offset"])["text"] == text
    assert read(0) == page
    assert decide(api, draft)["status"] == "active"
    with pytest.raises(Conflict, match="EvidenceReviewRequired"):
        decide(api, second)
    read_second = request("evidence", id=source, preview=second["digest"])
    api.execute(read_second)
    decide(api, second, "reject")
    assert not api.conn.execute("SELECT * FROM bk_evidence_reads_v1").fetchall()


def test_retract_preview_receipt_and_conflicts(profile):
    api, evidence = profile
    saved = decide(api, stage(api, evidence))
    args = {"memory_id": saved["id"], "expected_revision": saved["revision_id"]}
    cmd = request("retract", **args)
    [withdraw] = api.execute(cmd)["proposals"]
    assert withdraw["status"] == "retracted"
    assert withdraw["before"]["revision_id"] == saved["revision_id"]
    assert api.execute(cmd)["proposals"] == [withdraw]
    assert decide(api, withdraw, "reject")["decision"] == "reject"
    assert db.list_memories(api.conn, "docs")[0]["status"] == "active"
    [stale] = api.execute(request("retract", **args))["proposals"]
    new = decide(api, stage(api, evidence, content="updated", **args))
    with pytest.raises(Conflict, match="RevisionConflict"):
        decide(api, stale)
    db.save_deprecated(api.conn, "decision.md", "obsolete")
    [flag] = api.execute(request("dream"))["proposals"]
    flagged = decide(api, flag)
    cmd = request(
        "retract", memory_id=new["id"], expected_revision=flagged["revision_id"]
    )
    [withdraw] = api.execute(cmd)["proposals"]
    receipt = decide(api, withdraw)
    assert receipt["status"] == "retracted"
    assert api.execute(cmd)["receipt"] == receipt
    assert decide(api, withdraw) == receipt
    assert not api.execute(request("search", eligible_only=True))["notes"]
    with pytest.raises(Conflict, match="MemoryNotActive"):
        api.execute(
            request(
                "retract", memory_id=new["id"], expected_revision=receipt["revision_id"]
            )
        )


def test_search_filters_before_paging_and_preserves_latest_revision(profile):
    api, evidence = profile
    saved = decide(api, stage(api, evidence, "Кэш"))
    for i in range(24):
        db.save_memory(
            api.conn,
            scope="docs",
            kind="fact",
            content=f"Кэш {i}",
            evidence_ids=[evidence],
            valid_to="2000-01-01" if i % 2 else None,
            valid_from=None if i % 2 else "2999-01-01",
        )
    page = api.execute(request("search", query="КЭШ", eligible_only=True))
    assert [r["revision_id"] for r in page["notes"]] == [saved["revision_id"]]
    first = api.execute(request("search", query="кэш"))
    assert first["next_cursor"] == api.execute(request("list"))["next_cursor"]
    assert len(first["notes"]) == 20
    with pytest.raises(Conflict, match="InvalidCursor"):
        MemoryService(api.conn, "other").execute(
            request("search", cursor=first["next_cursor"])
        )
    decide(
        api,
        stage(
            api,
            evidence,
            "updated",
            memory_id=saved["id"],
            expected_revision=saved["revision_id"],
        ),
    )
    last = api.execute(request("search", query="кэш", cursor=first["next_cursor"]))
    assert len(last["notes"]) == 4 and last["next_cursor"] is None
    assert not api.execute(request("search", query=saved["revision_id"]))["notes"]


@pytest.mark.parametrize("text", ["x" * 2001, "Разработчик 👩‍💻"])
def test_mcp_retraction_does_not_revalidate_legacy_content(profile, text):
    api, evidence = profile
    saved = db.save_memory(
        api.conn,
        kind="fact",
        scope="docs",
        content=text,
        evidence_ids=[evidence],
        valid_from="2000-01-01",
    )
    args = {"memory_id": saved["id"], "expected_revision": saved["revision_id"]}
    with pytest.raises(ValueError):
        stage(api, evidence, content=text)
    cmd = request("retract", **args)
    [proposal] = api.execute(cmd)["proposals"]
    assert proposal["draft"] == {"op": "memory_retract", **args}
    assert api.execute(request("pending"))["proposals"] == [proposal]
    assert proposal["before"]["content"] == text
    assert decide(api, proposal)["status"] == "retracted"
    [new, old] = db.list_memories(api.conn, "docs", include_history=True)
    assert new["previous_revision"] == old["revision_id"] == saved["revision_id"]
    for field in ("kind", "content", "valid_from", "valid_to", "evidence_ids"):
        assert old[field] == new[field]


def test_mcp_retraction_preserves_evidence_and_checks_size(profile):
    api, evidence = profile
    ids = [evidence] + [_evidence(api.conn, path=f"{i}.md") for i in range(8)]

    def save(text):
        row = db.save_memory(
            api.conn, kind="fact", scope="docs", content=text, evidence_ids=ids
        )
        return request(
            "retract", memory_id=row["id"], expected_revision=row["revision_id"]
        )

    [withdraw] = api.execute(save("many sources"))["proposals"]
    assert [span["id"] for span in withdraw["evidence"]] == ids
    assert decide(api, withdraw)["status"] == "retracted"
    with pytest.raises(Conflict, match="PreviewTooLarge"):
        api.execute(save("a" * 110000))


def test_checksum_in_text_and_exact_revision_lookup(profile):
    api, evidence = profile
    saved = decide(api, stage(api, evidence))
    key = saved["revision_id"]
    copied = decide(api, stage(api, evidence, "checksum " + key))
    assert [
        n["revision_id"]
        for n in api.execute(request("search", query=key.upper()))["notes"]
    ] == [copied["revision_id"], key]
    [exact] = api.execute(request("search", revision_id=key, eligible_only=True))[
        "notes"
    ]
    assert exact["revision_id"] == key
    assert not MemoryService(api.conn, "other").execute(
        request("search", revision_id=key)
    )["notes"]
    for extra in ({"query": key}, {"cursor": key}, {"semantic": True}):
        with pytest.raises(Conflict, match="InvalidSearch"):
            api.execute(request("search", revision_id=key, **extra))
    decide(
        api,
        stage(api, evidence, "edited", memory_id=saved["id"], expected_revision=key),
    )
    assert not api.execute(request("search", revision_id=key))["notes"]
    assert len(api.execute(request("search", query=key))["notes"]) == 1


def test_retraction_staged_by_previous_client_still_works(profile):
    api, evidence = profile
    saved = decide(api, stage(api, evidence))
    old_shape = request(
        "preview",
        kind="procedure",
        content="Do this",
        evidence_ids=[evidence],
        memory_id=saved["id"],
        expected_revision=saved["revision_id"],
    )
    with api.conn:
        proposal = api.stage(
            api.proposal(old_shape.command, "retracted"), old_shape.request_id
        )
    assert api.execute(request("pending"))["proposals"] == [proposal]
    assert decide(api, proposal)["status"] == "retracted"


def test_worker_stops_at_invalid_header(tmp_path):
    from types import SimpleNamespace

    from agents_rag.api.v1 import serve

    cmd = encode(request("search", query="test", semantic=True).model_dump())
    with pytest.raises(Conflict, match="InvalidFrame"):
        read_frame(io.BytesIO(cmd + cmd))
    args = SimpleNamespace(semantic_worker=True, db=tmp_path / "test.db", scope="docs")
    output = io.BytesIO()
    serve(args, io.BytesIO(struct.pack(">I", MAX_FRAME + 1) + cmd), output)
    assert output.getvalue() == encode(
        {"version": 1, "request_id": None, "error": "InvalidFrame"}
    )
