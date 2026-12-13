"""Local memory API microbenchmark using only a synthetic in-memory database."""

import argparse
import json
import math
import statistics
import time
from contextlib import closing
from uuid import uuid4

from agents_rag import db
from agents_rag.api.v1 import MemoryService, Query, Request


def measure(size_mib, duplicate, samples):
    with closing(db.init_db(":memory:")) as conn:
        db.upsert_document(
            conn, "fixture", "app.py", "", "", "x" * (size_mib * 1024**2)
        )
        revision = conn.execute("SELECT revision_id FROM documents").fetchone()[0]
        evidence = db._record_segment(conn, revision, "example", {})
        conn.commit()
        for i in range(100):
            db.save_memory(
                conn,
                kind="procedure",
                scope="fixture",
                content="Same" if duplicate and (i < 8 or i == 99) else f"Note {i}",
                evidence_ids=[evidence],
            )
        api = MemoryService(conn, "fixture")
        cmd = Request(
            version=1, request_id=uuid4().hex, command=Query(op="memory_dream")
        )
        timings = []
        for i in range(samples + 1):
            if duplicate and i:
                # The eight oldest records match the newest. Measure the full
                # scan and actual inserts on every run, excluding fixture reset.
                with conn:
                    conn.execute("DELETE FROM bk_memory_previews_v1")
            start = time.perf_counter_ns()
            response = api.execute(cmd)
            elapsed = (time.perf_counter_ns() - start) / 1_000_000
            assert len(response["proposals"]) == (8 if duplicate else 0)
            if i:
                timings.append(elapsed)
        return {
            "source_mib": size_mib,
            "duplicates": duplicate,
            "samples": samples,
            "p50_ms": round(statistics.median(timings), 3),
            "p95_ms": round(sorted(timings)[math.ceil(samples * 0.95) - 1], 3),
        }


def measure_generation(tier, samples):
    """Time both SQLite transactions and validation with synthetic local RPCs."""
    from unittest.mock import patch

    from agents_rag.api import dreaming
    from agents_rag.api.v1 import Dream, Session

    tag = "benchmark:local"
    count = dreaming.BATCH_SIZE if tier == "deep" else 1
    text = "Project policy requires lowercase hex identifiers."

    def rpc(path, payload=None):
        if path == "tags":
            return {"models": [{"name": tag, "size": 1, "digest": "1" * 64}]}
        if path == "show":
            return {}
        if path == "ps":
            return {"models": []}
        assert path == "chat" and payload["model"] == tag
        item = {"kind": "decision", "content": text}
        if tier == "deep":
            excerpts = json.loads(payload["messages"][-1]["content"])
            assert len(excerpts) == count
            item["citations"] = [{"index": i, "quote": text} for i in range(count)]
        else:
            item["quote"] = text
        return {
            "done": True,
            "done_reason": "stop",
            "model": tag,
            "message": {
                "role": "assistant",
                "content": json.dumps({"suggestion": item}),
            },
        }

    with (
        closing(db.init_db(":memory:")) as conn,
        patch.object(dreaming, "selected", lambda: tag),
        patch.object(dreaming, "deep_selected", lambda: tag),
        patch.object(dreaming, "available", lambda: 64 * dreaming.GIB),
        patch.object(dreaming, "rpc", rpc),
    ):
        api = MemoryService(conn, "fixture")
        cmd = Request(
            version=1,
            request_id=uuid4().hex,
            command=Dream(op="memory_generate", tier=tier),
        )
        times = []
        for i in range(samples + 1):
            for _ in range(count):
                append = Session(
                    op="session_append",
                    origin="chat",
                    session_id=uuid4().hex,
                    milestone=1,
                    content=f"{uuid4().hex} {text}",
                )
                api.execute(Request(version=1, request_id=uuid4().hex, command=append))
            start = time.perf_counter_ns()
            response = api.execute(cmd)
            elapsed = (time.perf_counter_ns() - start) / 1e6
            [preview] = response["proposals"]
            assert len(preview["draft"]["evidence_ids"]) == count
            if i:
                times.append(elapsed)
        return {
            "tier": tier,
            "excerpts": count,
            "samples": samples,
            "rpc": "synthetic",
            "p50_ms": round(statistics.median(times), 3),
            "p95_ms": round(sorted(times)[math.ceil(samples * 0.95) - 1], 3),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument(
        "--generation",
        action="store_true",
        help="Benchmark generation with simulated Ollama responses",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    print(
        json.dumps(
            [measure_generation(t, args.samples) for t in ("dream", "deep")]
            if args.generation
            else [
                measure(size, dup, args.samples)
                for size, dup in ((0, False), (4, False), (4, True))
            ],
            indent=2,
        )
    )
