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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    print(
        json.dumps(
            [
                measure(size, dup, args.samples)
                for size, dup in ((0, False), (4, False), (4, True))
            ],
            indent=2,
        )
    )
