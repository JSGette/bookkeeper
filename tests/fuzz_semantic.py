"""Reproducible, model-free mutations of local semantic frames and SQLite values."""

import argparse
import io
import json
import random
import struct
from collections import Counter

import numpy as np

from agents_rag.api import semantic, v1


def exercise(seed, counts):
    rng = random.Random(seed)
    message = {
        "version": 1,
        "request_id": f"{seed:032x}",
        "command": {
            "op": "memory_search",
            "semantic": True,
            "query": "".join(rng.choices("Бa字🌙 \t\n\x00é", k=rng.randrange(257))),
        },
    }
    frame = v1.encode(message)
    sentinel = v1.encode({**message, "request_id": "f" * 32})
    stream = io.BytesIO(frame + sentinel)
    assert (
        v1.read_frame(stream, persistent=True).command.query
        == message["command"]["query"]
    )
    assert v1.read_frame(stream, persistent=True).request_id == "f" * 32
    assert v1.read_frame(stream, persistent=True) is None
    counts["stream_roundtrips"] += 1

    # Exercise truncation, changed lengths, wrong field types and damaged UTF-8.
    mode = rng.randrange(4)
    if mode == 0:
        data = frame[: rng.randrange(1, len(frame))]
    elif mode == 1:
        data = (
            struct.pack(">I", rng.choice([0, v1.MAX_FRAME + 1, len(frame)])) + frame[4:]
        )
    elif mode == 2:
        message["command"][rng.choice(["semantic", "query", "cursor"])] = rng.choice(
            [[], {}, 12, 0.4]
        )
        data = v1.encode(message)
    else:
        pos = rng.randrange(4, len(frame))
        data = frame[:pos] + b"\xff" + frame[pos + 1 :]
    try:
        v1.read_frame(io.BytesIO(data), persistent=True)
    except ValueError:
        counts["invalid_frames_rejected"] += 1
    else:
        raise AssertionError("Invalid request accepted")

    # SQLite's dynamic typing also permits numbers and strings in a BLOB column.
    dim = rng.choice([2, 4, 8, 384])
    good = np.zeros((rng.randrange(1, 5), dim), dtype="<f4")
    good[:, rng.randrange(dim)] = 1
    assert np.array_equal(semantic.cached(good.tobytes(), dim), good)
    counts["valid_vectors"] += 1
    bad = good.copy()
    bad[rng.randrange(len(good)), :] = rng.choice([0, np.inf, np.nan, 3])
    invalid = rng.choice(
        [
            bad.tobytes(),
            good.tobytes()[:-1],
            b"",
            rng.randrange(1, 999),
            1.5,
            "x" * (dim * 4),
            None,
        ]
    )
    assert semantic.cached(invalid, dim) is None, repr(invalid)[:80]
    counts["invalid_vectors_ignored"] += 1

    # The ranking pass must retain every revision and leave cosine scores
    # untouched, even for near copies, numbers, normalization and empty terms.
    query = " ".join(rng.choices(["受付", "Résumé", "RÉSUMÉ", "99", "!", "архив"], k=3))
    notes = [
        {
            "revision_id": i,
            "content": rng.choice(
                [f"entry {i} is scheduled for import", query, str(i), "🚀", query[::-1]]
            ),
            "score": rng.choice([-1.0, 0.0, 1.0, round(rng.uniform(-1, 1), 6)]),
        }
        for i in range(rng.randint(1, 10))
    ]
    expected = {n["revision_id"]: n["score"] for n in notes}
    copy = [dict(n) for n in notes]
    semantic.diversify(notes, query)
    semantic.diversify(copy, query)
    assert notes == copy and len(notes) == len(expected)
    assert {n["revision_id"]: n["score"] for n in notes} == expected
    values = [n["rank_score"] for n in notes]
    assert (
        values == sorted(values, reverse=True) and -1.5 <= values[-1] <= values[0] <= 1
    )
    counts["ranking_roundtrips"] += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=71300)
    parser.add_argument("--cases", type=int, default=10000)
    args = parser.parse_args()
    if args.seed < 0 or args.cases < 1:
        parser.error("Use a nonnegative seed and a positive case count")
    counts = Counter()
    for seed in range(args.seed, args.seed + args.cases):
        try:
            exercise(seed, counts)
        except Exception as exc:
            raise AssertionError(f"Replay with --seed {seed} --cases 1") from exc
    print(json.dumps({**vars(args), **counts}, indent=2))


if __name__ == "__main__":
    main()
