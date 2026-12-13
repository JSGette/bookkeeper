"""One scope per local process. No network listener, indexing or model calls."""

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
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .. import db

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


class Evidence(Input):
    op: Literal["memory_evidence"]
    id: Digest
    offset: int = Field(default=0, ge=0, le=2**31 - 1)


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
    command: Annotated[Query | Evidence | Preview | Decision, Field(discriminator="op")]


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


def read_frame(stream):
    header = stream.read(4)
    if len(header) != 4:
        raise Conflict("InvalidFrame")
    size = struct.unpack(">I", header)[0]
    if not 0 < size <= MAX_FRAME:
        raise Conflict("InvalidFrame")
    payload = stream.read(size)
    if len(payload) != size or stream.read(1):
        raise Conflict("InvalidFrame")
    return Request.model_validate_json(payload)


# Additive, lazily installed on the first preview. Standalone Bookkeeper and
# its existing schema checksum stay compatible. Decisions are durable receipts.
PROPOSALS = """CREATE TABLE IF NOT EXISTS bk_memory_previews_v1 (
    scope TEXT NOT NULL, digest TEXT NOT NULL, request_id TEXT,
    intent TEXT NOT NULL, body TEXT NOT NULL, decision TEXT, receipt TEXT,
    PRIMARY KEY(scope,digest), UNIQUE(scope,request_id)
)"""


class MemoryService:
    """Use a dedicated Bookkeeper connection and a service-configured source."""

    def __init__(self, conn: sqlite3.Connection, scope: str):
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
        return {
            "id": cmd.id,
            "revision": revision,
            "offset": cmd.offset,
            "text": text[cmd.offset : end],
            "next_offset": end if end < len(text) else None,
        }

    def evidence(self, ids):
        available = db.deprecation_filter(self.conn, "r")
        spans = []
        for key in ids:
            row = self.conn.execute(
                f"""SELECT r.path, r.id, substr(e.text,1,400), length(e.text)>400 OR instr(e.text,char(0))>0,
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
                    "truncated": bool(row[3]),
                    "current": bool(row[4]),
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
            self.current(draft.memory_id, allow_conflicted=target == "active")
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
        if fresh != requires_current:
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

    def stage(self, body, request_id=None):
        # Leave space for eight pending previews in a single reply, even for
        # unusually large legacy revisions. Never commit an unreadable draft.
        if len(serialize(body)) > MAX_FRAME // 10:
            raise Conflict("PreviewTooLarge")
        intent = digest(body["draft"])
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
        return {"proposals": [self.stage(self.proposal(draft), request_id)]}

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
        draft = Preview.model_validate_json(json.dumps(body["draft"]))
        refreshed = self.proposal(draft, body["status"], body["keeper"])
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
        receipt = {"digest": command.digest, "decision": command.decision}
        if command.decision == "accept":
            body = json.loads(row[0])
            draft, refreshed = self.recheck(body, row[1], command.digest)
            old = refreshed["before"] or {}
            receipt.update(
                db.save_memory(
                    self.conn,
                    kind=draft.kind,
                    scope=self.scope,
                    content=draft.content,
                    evidence_ids=list(draft.evidence_ids),
                    memory_id=draft.memory_id,
                    expected_revision=draft.expected_revision,
                    status=body["status"],
                    valid_from=old.get("valid_from"),
                    valid_to=old.get("valid_to"),
                )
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
        with db._write_lock, self.conn:
            write = cmd.op in ("memory_preview", "memory_dream", "memory_decide")
            self.conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                self.conn.execute(PROPOSALS)
            if isinstance(cmd, Preview):
                result = self.preview(cmd, request.request_id)
            elif isinstance(cmd, Evidence):
                result = self.evidence_page(cmd)
            elif isinstance(cmd, Decision):
                result = self.decide(cmd)
            elif cmd.op == "memory_dream":
                result = self.plan()
            elif cmd.op == "memory_info":
                result = {
                    "capabilities": [
                        "memory_v1",
                        "dream_preview_v1",
                        "memory_evidence_v1",
                    ]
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
                page = db.list_memories(self.conn, self.scope, limit=20)
                notes = [
                    item for item in page if len(serialize(item)) <= MAX_FRAME // 32
                ]
                result = {"notes": notes, "evidence": self.evidence(ids)}
                if len(notes) < len(page):
                    result["skipped"] = len(page) - len(notes)
            return {"scope": self.scope, **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, type=Path)
    parser.add_argument("--scope", required=True)
    args = parser.parse_args()
    response = {"version": 1, "request_id": None}
    try:
        request = read_frame(sys.stdin.buffer)
        response["request_id"] = request.request_id
        if not args.db.is_absolute() or not args.db.is_file():
            raise Conflict("MissingProfile")
        with closing(
            sqlite3.connect(args.db.as_uri() + "?mode=rw", uri=True, timeout=4)
        ) as conn:
            conn.execute("PRAGMA foreign_keys=ON")
            response["result"] = MemoryService(conn, args.scope).execute(request)
            frame = encode(response)
    except Conflict as exc:
        frame = encode(
            {"version": 1, "request_id": response["request_id"], "error": str(exc)}
        )
    except sqlite3.OperationalError as exc:
        traceback.print_exc(file=sys.stderr)
        busy = getattr(exc, "sqlite_errorname", "").startswith("SQLITE_BUSY")
        frame = encode(
            {
                "version": 1,
                "request_id": response["request_id"],
                "error": "Busy" if busy else "InvalidRequestOrProfile",
            }
        )
    except (ValueError, TypeError, KeyError, RecursionError, sqlite3.Error, OSError):
        frame = encode(
            {
                "version": 1,
                "request_id": response["request_id"],
                "error": "InvalidRequestOrProfile",
            }
        )
    sys.stdout.buffer.write(frame)


if __name__ == "__main__":
    main()
