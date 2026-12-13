"""One scope per local process. Optional explicit local dreaming, no network listener."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import struct
import sys
import traceback
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .. import db
from . import dreaming, semantic

MAX_FRAME = 1 << 20
Digest = Annotated[str, Field(pattern="^[a-f0-9]{64}$")]
Kind = Literal["fact", "decision", "preference", "procedure"]
SCOPE = re.compile(r"[\w.-]{1,128}")
UNSAFE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff\u2028-\u202e\u2066-\u2069"
    r"\u00ad\u061c\u200b-\u200f\u2060-\u2064\ufeff"
    r"\U000e0000-\U000e007f\U000e0100-\U000e01ef]|\r(?!\n)"
)


class Input(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")


class Query(Input):
    op: Literal["memory_info", "memory_list", "memory_pending", "memory_dream"]


class Warmup(Input):
    op: Literal["semantic_warmup"]


class Search(Input):
    op: Literal["memory_search"]
    query: str = Field(default="", max_length=256)
    revision_id: Digest | None = None
    cursor: Digest | None = None
    eligible_only: bool = False
    semantic: bool = False


class Retract(Input):
    op: Literal["memory_retract"]
    memory_id: str = Field(min_length=1, max_length=128)
    expected_revision: Digest


class Evidence(Input):
    preview: Digest | None = None
    op: Literal["memory_evidence"]
    id: Digest
    offset: int = Field(default=0, ge=0, le=2**31 - 1)


class Session(Input):
    op: Literal["session_append"]
    origin: Literal["build", "chat"]
    session_id: str = Field(pattern="^[a-f0-9]{32}$")
    milestone: int = Field(ge=1, le=2**63 - 1)
    content: str = Field(min_length=1, max_length=1200)


class Dream(Input):
    op: Literal["memory_generate"]
    tier: Literal["dream", "deep"] = "dream"


class Preview(Input):
    op: Literal["memory_preview"]
    kind: Kind
    content: str = Field(min_length=1, max_length=2000)
    evidence_ids: tuple[Digest, ...] = Field(min_length=1, max_length=8)
    memory_id: str | None = Field(default=None, min_length=1, max_length=128)
    expected_revision: Digest | None = None


class Decision(Input):
    op: Literal["memory_decide"]
    digest: Digest
    decision: Literal["accept", "reject"]


class Request(Input):
    version: Literal[1]
    request_id: str = Field(pattern="^[a-f0-9]{32}$")
    command: Annotated[
        Query
        | Evidence
        | Preview
        | Decision
        | Session
        | Dream
        | Search
        | Retract
        | Warmup,
        Field(discriminator="op"),
    ]


class Conflict(ValueError):
    """Fixed diagnostic codes, safe for transport across the local API."""


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def serialize(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def encode(value):
    payload = serialize(value)
    if not 0 < len(payload) <= MAX_FRAME:
        raise Conflict("ResponseTooLarge")
    return struct.pack(">I", len(payload)) + payload


def read_frame(stream, *, persistent=False):
    header = stream.read(4)
    if persistent and not header:
        return None
    if len(header) != 4:
        raise Conflict("InvalidFrame")
    size = struct.unpack(">I", header)[0]
    if not 0 < size <= MAX_FRAME:
        raise Conflict("InvalidFrame")
    payload = stream.read(size)
    if len(payload) != size or (not persistent and stream.read(1)):
        raise Conflict("InvalidFrame")
    return Request.model_validate_json(payload)


# Additive, lazily installed on the first preview. Standalone Bookkeeper and
# its existing schema checksum stay compatible. Decisions are durable receipts.
PROPOSALS = """CREATE TABLE IF NOT EXISTS bk_memory_previews_v1 (
    scope TEXT NOT NULL, digest TEXT NOT NULL, request_id TEXT,
    intent TEXT NOT NULL, body TEXT NOT NULL, decision TEXT, receipt TEXT,
    PRIMARY KEY(scope,digest), UNIQUE(scope,request_id)
)"""


SESSIONS = """CREATE TABLE IF NOT EXISTS bk_sessions_v1 (
    scope TEXT NOT NULL, request_id TEXT NOT NULL, intent TEXT NOT NULL,
    evidence TEXT NOT NULL, processed TEXT,
    PRIMARY KEY(scope,request_id)
)"""


READS = """CREATE TABLE IF NOT EXISTS bk_evidence_reads_v1 (
    scope TEXT NOT NULL, digest TEXT NOT NULL, evidence TEXT NOT NULL,
    next_offset INTEGER,
    PRIMARY KEY(scope,digest,evidence)
)"""


def eligible(note, now):
    def instant(value):
        date = datetime.fromisoformat(value)
        return date if date.tzinfo else date.replace(tzinfo=UTC)

    return (
        note["sources_current"]
        and len(note["content"]) <= 2000
        and not UNSAFE.search(note["content"])
        and 1 <= len(note["evidence_ids"]) <= 8
        and (not note["valid_from"] or instant(note["valid_from"]) <= now)
        and (not note["valid_to"] or instant(note["valid_to"]) > now)
    )


class MemoryService:
    """Use a dedicated Bookkeeper connection and a service-configured source."""

    def __init__(self, conn: sqlite3.Connection, scope: str, *, encoders=None):
        self.encoders = encoders
        if not SCOPE.fullmatch(scope):
            raise Conflict("InvalidScope")
        self.conn = conn
        self.scope = scope
        if conn.execute("PRAGMA user_version").fetchone()[0] != db.SCHEMA_VERSION:
            raise Conflict("IncompatibleProfile")
        checksum = conn.execute(
            "SELECT checksum FROM schema_migrations WHERE version=?",
            (db.SCHEMA_VERSION,),
        ).fetchone()
        if checksum != (hashlib.sha256(db._EVIDENCE_SCHEMA.encode()).hexdigest(),):
            raise Conflict("IncompatibleProfile")

    def append(self, cmd, key):
        if not cmd.content.strip() or UNSAFE.search(cmd.content):
            raise Conflict("InvalidDraft")
        intent = digest(cmd.model_dump())
        row = self.conn.execute(
            "SELECT intent,evidence FROM bk_sessions_v1 WHERE scope=? AND request_id=?",
            (self.scope, key),
        ).fetchone()
        if row:
            if row[0] != intent:
                raise Conflict("IdempotencyConflict")
            evidence = row[1]
        else:
            path = f"switchyard://{self.scope}/{cmd.origin}/{cmd.session_id}/{cmd.milestone}-{key}"
            if db.get_document_id(self.conn, self.scope, path) is not None:
                raise Conflict("IdempotencyConflict")
            metadata = cmd.model_dump(exclude={"content", "op"})
            document = db.upsert_document(
                self.conn,
                self.scope,
                path,
                f"Switchyard {cmd.origin} {cmd.milestone}",
                "",
                cmd.content,
                metadata=metadata,
            )
            revision = self.conn.execute(
                "SELECT revision_id FROM documents WHERE id=?", (document,)
            ).fetchone()[0]
            evidence = db._record_segment(self.conn, revision, cmd.content, metadata)
            self.conn.execute(
                "INSERT INTO bk_sessions_v1(scope,request_id,intent,evidence) VALUES(?,?,?,?)",
                (self.scope, key, intent, evidence),
            )
        return {"receipt": {"request_id": key, "evidence_id": evidence}}

    def sessions(self):
        self.conn.execute(SESSIONS)
        self.conn.execute("""CREATE INDEX IF NOT EXISTS bk_sessions_ready_v1
            ON bk_sessions_v1(scope) WHERE processed IS NULL""")

    def enable_deep(self):
        # Called inside BEGIN IMMEDIATE. Older writers name their columns and
        # leave new sessions eligible for an independent deep review.
        columns = self.conn.execute("PRAGMA table_info(bk_sessions_v1)")
        if not any(row[1] == "deep_processed" for row in columns):
            self.conn.execute(
                "ALTER TABLE bk_sessions_v1 ADD COLUMN deep_processed TEXT"
            )
        self.conn.execute("""CREATE INDEX IF NOT EXISTS bk_sessions_deep_ready_v1
            ON bk_sessions_v1(scope) WHERE deep_processed IS NULL""")

    def source(self):
        return next(iter(self.sources(deep=False)), None)

    def sources(self, *, deep):
        pending = "s.deep_processed IS NULL" if deep else "s.processed IS NULL"
        # Resolve the revision first so documents can use its (source, path)
        # unique index even when many newer sessions have been withdrawn.
        available = db.deprecation_filter(self.conn, "r")
        return self.conn.execute(
            f"""SELECT s.request_id,e.id,e.text FROM bk_sessions_v1 s
            JOIN evidence_segments e ON s.evidence=e.id
            JOIN document_revisions r ON r.id=e.revision_id AND r.source=s.scope
            WHERE s.scope=? AND {pending} AND {available}
            AND EXISTS(SELECT 1 FROM documents d WHERE d.source=r.source
                       AND d.path=r.path AND d.revision_id=r.id)
            ORDER BY s.rowid DESC LIMIT ?""",
            (self.scope, dreaming.BATCH_SIZE if deep else 1),
        ).fetchall()

    def still_pending(self, key):
        row = self.conn.execute(
            """SELECT body,request_id FROM bk_memory_previews_v1
            WHERE scope=? AND digest=? AND decision IS NULL""",
            (self.scope, key),
        ).fetchone()
        if not row:
            return False
        try:
            self.recheck(json.loads(row[0]), row[1], key)
        except Conflict:
            return False
        return True

    def dream(self, tier="dream"):
        deep = tier == "deep"
        model = dreaming.deep_selected() if deep else dreaming.selected()
        with db._write_lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute(PROPOSALS)
            result = self.plan()
            batch = []
            if model == "off":
                status = "Generation disabled"
            elif len(result["proposals"]) == 8:
                status = "Review pending maintenance first"
            else:
                self.sessions()
                if deep:
                    self.enable_deep()
                batch = self.sources(deep=deep)
                status = (
                    "Need at least two unreviewed excerpts"
                    if deep
                    else "No new session evidence"
                )
            if len(batch) < (2 if deep else 1):
                result["generation"] = {"tier": tier, "model": model, "status": status}
                return result

        # Inference holds neither the SQLite writer nor the process lock.
        source = tuple(row[2] for row in batch) if deep else batch[0][2]
        item, info = dreaming.suggest(model, source)
        info.update(tier=tier, excerpts=len(batch))
        result["generation"] = info
        consume = "model_digest" in info
        with db._write_lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE" if consume else "BEGIN")
            # A concurrent reviewer may have decided or invalidated a maintenance
            # proposal, even when inference failed. Recheck only the original set.
            result["proposals"] = [
                p for p in result["proposals"] if self.still_pending(p["digest"])
            ]
            if not consume:
                return result
            if self.sources(deep=deep) != batch:
                info["status"] = "Session evidence changed"
                return result
            marker = "abstained"
            if item:
                if deep:
                    citations = [
                        {"evidence_id": batch[ref.index][1], "quote": ref.quote}
                        for ref in item.citations
                    ]
                    support = {"citations": citations, "tier": tier}
                    ids = tuple(c["evidence_id"] for c in citations)
                else:
                    support = {"quote": item.quote}
                    ids = (batch[0][1],)
                draft = Preview(
                    op="memory_preview",
                    kind=item.kind,
                    content=item.content,
                    evidence_ids=ids,
                )
                if UNSAFE.search(item.content):
                    info["status"] = "Invalid model response"
                    return result
                body = self.proposal(draft)
                if deep:
                    # Older services copy generation wholesale during recheck
                    # and would persist citations in receipts. A top-level
                    # field makes their reconstructed preview fail equality.
                    body["requires"] = "deep_dream_v1"
                body["generation"] = {
                    "model": model,
                    "model_digest": info["model_digest"],
                    **support,
                }
                proposal = self.stage(body)
                if proposal:
                    result["proposals"].insert(0, proposal)
                marker = digest([body, None])
            column = "deep_processed" if deep else "processed"
            self.conn.executemany(
                f"UPDATE bk_sessions_v1 SET {column}=? WHERE scope=? AND request_id=?",
                [(marker, self.scope, row[0]) for row in batch],
            )
        return result

    def semantic_candidates(self):
        with db.transaction(self.conn):
            now = datetime.now(UTC)
            return [
                note
                for note in db.iter_active_memories(self.conn, self.scope)
                if eligible(note, now) and len(serialize(note)) <= MAX_FRAME // 32
            ]

    def semantic_search(self, cmd):
        query = cmd.query.strip()
        if not query:
            raise Conflict("SearchQueryRequired")

        notes = self.semantic_candidates()
        try:
            profile, scores = semantic.rank(
                self.conn, self.scope, query, notes, cache=self.encoders
            )
        except semantic.Unavailable:
            raise Conflict("EmbeddingUnavailable") from None

        # A note may have been edited, withdrawn or lost its current evidence
        # while encoding. Only return revisions that are still eligible.
        ranked = [
            dict(n, score=scores[n["revision_id"]])
            for n in self.semantic_candidates()
            if n["revision_id"] in scores
        ]
        semantic.diversify(ranked, query)
        identity = digest(
            [
                "diverse-v1",
                self.scope,
                profile,
                query,
                [n["revision_id"] for n in ranked],
            ]
        )
        start = 0
        if cmd.cursor:
            for i in range(20, len(ranked), 20):
                if digest([identity, i]) == cmd.cursor:
                    start = i
                    break
            else:
                raise Conflict("InvalidCursor")
        end = start + 20
        return {
            "scope": self.scope,
            "notes": ranked[start:end],
            "next_cursor": digest([identity, end]) if end < len(ranked) else None,
            "semantic": True,
        }

    def search(self, cmd):
        before = None
        if cmd.cursor:
            row = self.conn.execute(
                """SELECT r.rowid FROM memory_revisions r JOIN memory_entries m
                   ON m.id=r.memory_id WHERE m.scope=? AND r.id=?""",
                (self.scope, cmd.cursor),
            ).fetchone()
            if not row:
                raise Conflict("InvalidCursor")
            before = row[0]
        now = datetime.now(UTC)
        query = cmd.query.strip().casefold()
        notes = []
        skipped = 0
        cursor = None
        for note in db.iter_memories(
            self.conn,
            self.scope,
            active_only=cmd.eligible_only,
            before=before,
            revision=cmd.revision_id,
        ):
            # A pasted checksum can match literal content even if it is also a revision ID.
            if query != note["revision_id"] and query not in note["content"].casefold():
                continue
            if cmd.eligible_only and not eligible(note, now):
                continue
            if len(serialize(note)) > MAX_FRAME // 32:
                skipped += 1
                continue
            if len(notes) == 20:
                cursor = notes[-1]["revision_id"]
                break
            notes.append(note)
        return {"notes": notes, "next_cursor": cursor, "skipped": skipped}

    def record_read(self, cmd, end):
        # Record only a contiguous prefix. A lost response can be replayed
        # without resetting progress or letting a caller skip straight to EOF.
        row = self.conn.execute(
            """SELECT body FROM bk_memory_previews_v1
               WHERE scope=? AND digest=? AND decision IS NULL""",
            (self.scope, cmd.preview),
        ).fetchone()
        if not row:
            raise Conflict("UnknownProposal")
        if not any(span["id"] == cmd.id for span in json.loads(row[0])["evidence"]):
            raise Conflict("EvidenceUnavailable")
        self.conn.execute(READS)
        key = self.scope, cmd.preview, cmd.id
        read = self.conn.execute(
            """SELECT next_offset FROM bk_evidence_reads_v1
               WHERE scope=? AND digest=? AND evidence=?""",
            key,
        ).fetchone()
        if read and read[0] is None:
            return  # Already read through EOF.
        if cmd.offset > (read[0] if read else 0):
            raise Conflict("EvidenceReviewRequired")
        self.conn.execute(
            """INSERT INTO bk_evidence_reads_v1 VALUES (?,?,?,?)
               ON CONFLICT(scope,digest,evidence) DO UPDATE SET
               next_offset=CASE WHEN excluded.next_offset IS NULL THEN NULL
                                ELSE max(next_offset,excluded.next_offset) END""",
            (*key, end),
        )

    def evidence_page(self, cmd):
        row = self.conn.execute(
            """SELECT e.text,r.id FROM evidence_segments e
               JOIN document_revisions r ON r.id=e.revision_id
               WHERE e.id=? AND r.source=?""",
            (cmd.id, self.scope),
        ).fetchone()
        if not row:
            raise Conflict("EvidenceUnavailable")
        # Slice by Unicode code point, including embedded NULs (SQLite substr
        # on TEXT would stop there). Even fully escaped pages fit one frame.
        text, revision = row
        end = cmd.offset + 16384
        next_offset = end if end < len(text) else None
        if cmd.preview:
            self.record_read(cmd, next_offset)
        return {
            "id": cmd.id,
            "revision": revision,
            "offset": cmd.offset,
            "text": text[cmd.offset : end],
            "next_offset": next_offset,
        }

    def evidence(self, ids):
        available = db.deprecation_filter(self.conn, "r")
        spans = []
        for key in ids:
            row = self.conn.execute(
                f"""SELECT r.path, r.id,
                 substr(e.text,1,CASE WHEN r.path LIKE 'switchyard://%' THEN 1200 ELSE 400 END),
                 length(e.text), instr(e.text,char(0))>0,
                 EXISTS(SELECT 1 FROM documents d WHERE d.source=r.source AND d.path=r.path
                     AND d.revision_id=r.id) AND {available}
                 FROM evidence_segments e JOIN document_revisions r ON e.revision_id=r.id
                 WHERE e.id=? AND r.source=?""",
                (key, self.scope),
            ).fetchone()
            if not row:
                raise Conflict("EvidenceUnavailable")
            spans.append(
                {
                    "id": key,
                    "path": row[0][:512],
                    "revision": row[1],
                    "excerpt": row[2],
                    "truncated": row[3] > len(row[2]) or bool(row[4]),
                    "current": bool(row[5]),
                }
            )
        return spans

    def current(self, memory_id, *, allow_conflicted=False):
        row = self.conn.execute(
            """SELECT m.id,m.kind,r.id,r.content,r.evidence_ids,r.status,r.valid_from,r.valid_to
            FROM memory_entries m JOIN memory_revisions r ON m.id=r.memory_id
            WHERE m.scope=? AND m.id=? ORDER BY r.rowid DESC LIMIT 1""",
            (self.scope, memory_id),
        ).fetchone()
        if not row:
            raise Conflict("RevisionConflict")
        if row[5] != "active" and not (allow_conflicted and row[5] == "conflicted"):
            raise Conflict("MemoryNotActive")
        return {
            # Preserve the digest of already staged active edits.
            **({"status": row[5]} if row[5] != "active" else {}),
            "id": row[0],
            "kind": row[1],
            "revision_id": row[2],
            "content": row[3],
            "evidence_ids": json.loads(row[4]),
            "valid_from": row[6],
            "valid_to": row[7],
        }

    def proposal(self, draft, target="active", keeper=None):
        if (
            not draft.content.strip()
            or UNSAFE.search(draft.content)
            or len(set(draft.evidence_ids)) != len(draft.evidence_ids)
        ):
            raise Conflict("InvalidDraft")
        if (draft.memory_id is None) != (draft.expected_revision is None):
            raise Conflict("RevisionRequired")
        old = (
            self.current(
                draft.memory_id, allow_conflicted=target in ("active", "retracted")
            )
            if draft.memory_id
            else None
        )
        if old and (
            draft.expected_revision != old["revision_id"] or draft.kind != old["kind"]
        ):
            raise Conflict("RevisionConflict")
        if (
            old
            and old.get("status", "active") == target
            and old["content"] == draft.content
            and list(draft.evidence_ids) == old["evidence_ids"]
        ):
            raise Conflict("NoChange")
        spans = self.evidence(draft.evidence_ids)
        fresh = all(s["current"] for s in spans)
        requires_current = target != "conflicted"
        if target != "retracted" and fresh != requires_current:
            raise Conflict("EvidenceChanged")
        if target != "active" and (
            not old
            or old["content"] != draft.content
            or old["evidence_ids"] != list(draft.evidence_ids)
        ):
            raise Conflict("RevisionConflict")
        if target == "superseded":
            kept = self.current(keeper["id"])
            if (
                kept["id"] == old["id"]
                or kept["revision_id"] != keeper["revision_id"]
                or any(
                    kept[k] != old[k]
                    for k in (
                        "kind",
                        "content",
                        "valid_from",
                        "valid_to",
                        "evidence_ids",
                    )
                )
            ):
                raise Conflict("RevisionConflict")
        return {
            "scope": self.scope,
            "draft": draft.model_dump(mode="json"),
            "before": old,
            "evidence": spans,
            "status": target,
            "keeper": keeper,
            "verification": "unverified",
        }

    def stage(self, body, request_id=None, *, intent=None):
        # Leave space for eight pending previews in a single reply, even for
        # unusually large legacy revisions. Never commit an unreadable draft.
        if len(serialize(body)) > MAX_FRAME // 10:
            raise Conflict("PreviewTooLarge")
        intent = intent or digest(body["draft"])
        key = digest([body, request_id])
        self.conn.execute(
            """INSERT OR IGNORE INTO bk_memory_previews_v1
            (scope,digest,request_id,intent,body) VALUES (?,?,?,?,?)""",
            (self.scope, key, request_id, intent, json.dumps(body)),
        )
        row = self.conn.execute(
            "SELECT decision FROM bk_memory_previews_v1 WHERE scope=? AND digest=?",
            (self.scope, key),
        ).fetchone()
        if not row:
            raise Conflict("IdempotencyConflict")
        return None if row[0] else {**body, "digest": key}

    def preview(self, draft, request_id):
        row = self.conn.execute(
            """SELECT intent,body,digest,receipt FROM bk_memory_previews_v1
             WHERE scope=? AND request_id=?""",
            (self.scope, request_id),
        ).fetchone()
        if row:
            if row[0] != digest(draft.model_dump(mode="json")):
                raise Conflict("IdempotencyConflict")
            if row[3]:
                return {"receipt": json.loads(row[3])}
            return {"proposals": [{**json.loads(row[1]), "digest": row[2]}]}
        intent = digest(draft.model_dump(mode="json"))
        body = (
            self.retraction(draft)
            if isinstance(draft, Retract)
            else self.proposal(draft)
        )
        return {"proposals": [self.stage(body, request_id, intent=intent)]}

    def retraction(self, cmd):
        # Only the identity is supplied by the caller. Legacy MCP content need
        # not pass new-draft rules, but the complete proposal must fit stage().
        old = self.current(cmd.memory_id, allow_conflicted=True)
        if old["revision_id"] != cmd.expected_revision:
            raise Conflict("RevisionConflict")
        return {
            "scope": self.scope,
            "draft": cmd.model_dump(mode="json"),
            "before": old,
            "evidence": self.evidence(dict.fromkeys(old["evidence_ids"])),
            "status": "retracted",
            "keeper": None,
            "verification": "unverified",
        }

    def plan(self):
        # Never infer new content. Preserve independent evidence and validity windows.
        records = db.iter_active_memories(self.conn, self.scope)
        seen = {}
        results = []
        skipped = 0
        for note in records:
            try:
                draft = Preview(
                    op="memory_preview",
                    kind=note["kind"],
                    content=note["content"],
                    evidence_ids=tuple(note["evidence_ids"]),
                    memory_id=note["id"],
                    expected_revision=note["revision_id"],
                )
                identity = digest(
                    [
                        note[k]
                        for k in (
                            "kind",
                            "content",
                            "valid_from",
                            "valid_to",
                            "evidence_ids",
                        )
                    ]
                )
                keeper = None
                if not note["sources_current"]:
                    status = "conflicted"
                elif identity in seen:
                    status = "superseded"
                    keeper = seen[identity]
                else:
                    seen[identity] = {
                        "id": note["id"],
                        "revision_id": note["revision_id"],
                    }
                    continue
                proposal = self.stage(self.proposal(draft, status, keeper))
            except ValueError:
                skipped += 1
                continue
            if proposal:
                results.append(proposal)
                if len(results) == 8:
                    break
        return {"proposals": results, "skipped": skipped}

    def recheck(self, body, request_id, key):
        if body["draft"]["op"] == "memory_retract":
            draft = Retract.model_validate(body["draft"])
            refreshed = self.retraction(draft)
        else:
            # Also accept previously staged retractions with the old preview shape.
            draft = Preview.model_validate_json(json.dumps(body["draft"]))
            refreshed = self.proposal(draft, body["status"], body["keeper"])
        if "generation" in body:
            refreshed["generation"] = body["generation"]
            if body["generation"].get("tier") == "deep" and "requires" in body:
                refreshed["requires"] = "deep_dream_v1"
        if refreshed != body or digest([refreshed, request_id]) != key:
            raise Conflict("PreviewChanged")
        return draft, refreshed

    def pending(self):
        proposals = []
        total = stale = 0
        if self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE name='bk_memory_previews_v1'"
        ).fetchone():
            rows = self.conn.execute(
                """SELECT digest,body,request_id FROM bk_memory_previews_v1
                WHERE scope=? AND decision IS NULL ORDER BY rowid DESC""",
                (self.scope,),
            )
            for key, raw, request_id in rows:
                total += 1
                body = json.loads(raw)
                try:
                    self.recheck(body, request_id, key)
                except Conflict:
                    stale += 1
                    continue
                if len(proposals) < 8:
                    proposals.append({**body, "digest": key})
        return {"proposals": proposals, "total": total, "stale": stale}

    def decide(self, command):
        row = self.conn.execute(
            """SELECT body,request_id,decision,receipt FROM bk_memory_previews_v1
            WHERE scope=? AND digest=?""",
            (self.scope, command.digest),
        ).fetchone()
        if not row:
            raise Conflict("UnknownProposal")
        if row[2]:
            if row[2] != command.decision:
                raise Conflict("IdempotencyConflict")
            return {"receipt": json.loads(row[3])}
        self.conn.execute(READS)
        receipt = {"digest": command.digest, "decision": command.decision}
        if command.decision == "accept":
            body = json.loads(row[0])
            draft, refreshed = self.recheck(body, row[1], command.digest)
            for span in refreshed["evidence"]:
                if (
                    span["truncated"]
                    and not self.conn.execute(
                        """SELECT 1 FROM bk_evidence_reads_v1 p
                       WHERE p.scope=? AND p.digest=? AND p.evidence=?
                         AND p.next_offset IS NULL""",
                        (self.scope, command.digest, span["id"]),
                    ).fetchone()
                ):
                    raise Conflict("EvidenceReviewRequired")
            if "generation" in body:
                receipt["generation"] = {
                    k: v
                    for k, v in body["generation"].items()
                    if k not in ("quote", "citations")
                }
            old = refreshed["before"] or {}
            fields = old if refreshed["status"] == "retracted" else refreshed["draft"]
            receipt.update(
                db.save_memory(
                    self.conn,
                    kind=fields["kind"],
                    scope=self.scope,
                    content=fields["content"],
                    evidence_ids=fields["evidence_ids"],
                    memory_id=draft.memory_id,
                    expected_revision=draft.expected_revision,
                    status=body["status"],
                    valid_from=old.get("valid_from"),
                    valid_to=old.get("valid_to"),
                )
            )
        self.conn.execute(
            "DELETE FROM bk_evidence_reads_v1 WHERE scope=? AND digest=?",
            (self.scope, command.digest),
        )
        self.conn.execute(
            """UPDATE bk_memory_previews_v1 SET decision=?,receipt=?,body='{}'
            WHERE scope=? AND digest=?""",
            (command.decision, json.dumps(receipt), self.scope, command.digest),
        )
        return {"receipt": receipt}

    def execute(self, request: Request):
        cmd = request.command
        if self.conn.in_transaction:
            raise Conflict("ConnectionInUse")
        if isinstance(cmd, Warmup):
            if self.encoders is None:
                raise Conflict("InvalidSearch")
            try:
                semantic.warmup(self.encoders)
            except semantic.Unavailable:
                raise Conflict("EmbeddingUnavailable") from None
            return {"scope": self.scope, "ready": True}
        if isinstance(cmd, Search):
            if cmd.revision_id and (cmd.query or cmd.cursor or cmd.semantic):
                raise Conflict("InvalidSearch")
            if cmd.semantic:
                return self.semantic_search(cmd)
        if isinstance(cmd, Dream):
            return {"scope": self.scope, **self.dream(cmd.tier)}
        with db._write_lock, self.conn:
            write = cmd.op in (
                "session_append",
                "memory_preview",
                "memory_dream",
                "memory_decide",
                "memory_retract",
            ) or (isinstance(cmd, Evidence) and cmd.preview is not None)
            self.conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                self.conn.execute(PROPOSALS)
            if isinstance(cmd, Session):
                self.sessions()
                result = self.append(cmd, request.request_id)
            elif isinstance(cmd, (Preview, Retract)):
                result = self.preview(cmd, request.request_id)
            elif isinstance(cmd, Search):
                result = self.search(cmd)
            elif isinstance(cmd, Evidence):
                result = self.evidence_page(cmd)
            elif isinstance(cmd, Decision):
                result = self.decide(cmd)
            elif cmd.op == "memory_dream":
                result = self.plan()
            elif cmd.op == "memory_info":
                result = {
                    "capabilities": [
                        "memory_search",
                        "revision_lookup_v1",
                        "semantic_search_v1",
                        "semantic_worker_v1",
                        "semantic_warmup_v1",
                        "semantic_rank_v1",
                        "memory_retract",
                        "evidence_review_v1",
                        "memory_v1",
                        "dream_preview_v1",
                        "memory_evidence_v1",
                        "session_append",
                        "memory_generate",
                        "deep_dream_v1",
                    ],
                    "dream_model": dreaming.selected(),
                    "deep_model": dreaming.deep_selected(),
                }
            elif cmd.op == "memory_pending":
                result = self.pending()
            else:
                available = db.deprecation_filter(self.conn, "d")
                ids = [
                    r[0]
                    for r in self.conn.execute(
                        f"""SELECT e.id FROM evidence_segments e
                    JOIN documents d ON e.revision_id=d.revision_id WHERE d.source=?
                    AND {available}
                    ORDER BY e.rowid DESC LIMIT 20""",
                        (self.scope,),
                    )
                ]
                page = db.list_memories(self.conn, self.scope, limit=21)
                notes = [
                    item
                    for item in page[:20]
                    if len(serialize(item)) <= MAX_FRAME // 32
                ]
                result = {
                    "notes": notes,
                    "evidence": self.evidence(ids),
                    "dream_model": dreaming.selected(),
                }
                if len(page) > 20:
                    result["next_cursor"] = page[19]["revision_id"]
                if len(notes) < len(page[:20]):
                    result["skipped"] = len(page[:20]) - len(notes)
            return {"scope": self.scope, **result}


def respond(args, request, encoders):
    response = {"version": 1, "request_id": request.request_id}
    try:
        if encoders is not None and not (
            isinstance(request.command, Warmup)
            or (isinstance(request.command, Search) and request.command.semantic)
        ):
            raise Conflict("InvalidSearch")
        if not args.db.is_absolute() or not args.db.is_file():
            raise Conflict("MissingProfile")
        with closing(
            sqlite3.connect(args.db.as_uri() + "?mode=rw", uri=True, timeout=4)
        ) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            service = MemoryService(conn, args.scope, encoders=encoders)
            return encode({**response, "result": service.execute(request)})
    except Conflict as exc:
        error = str(exc)
    except sqlite3.OperationalError as exc:
        traceback.print_exc(file=sys.stderr)
        busy = getattr(exc, "sqlite_errorname", "").startswith("SQLITE_BUSY")
        error = "Busy" if busy else "InvalidRequestOrProfile"
    except (ValueError, TypeError, KeyError, RecursionError, sqlite3.Error, OSError):
        error = "InvalidRequestOrProfile"
    return encode({**response, "error": error})


def serve(args, source, sink):
    encoders = semantic.EncoderCache() if args.semantic_worker else None
    while True:
        try:
            request = read_frame(source, persistent=args.semantic_worker)
        except (ValueError, RecursionError, OSError) as exc:
            # Frame boundaries may be lost. Do not interpret the tail as another command.
            error = str(exc) if isinstance(exc, Conflict) else "InvalidRequestOrProfile"
            sink.write(encode({"version": 1, "request_id": None, "error": error}))
            sink.flush()
            return
        if request is None:
            return
        sink.write(respond(args, request, encoders))
        sink.flush()
        if not args.semantic_worker:
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--semantic-worker", action="store_true")
    serve(parser.parse_args(), sys.stdin.buffer, sys.stdout.buffer)


if __name__ == "__main__":
    main()
