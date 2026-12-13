"""Offline semantic ranking of reviewed memory revisions, independent of the file index."""

import hashlib
import os
import re
import sqlite3
import sys
import unicodedata
from contextlib import redirect_stdout
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .. import db

CACHE = """CREATE TABLE IF NOT EXISTS bk_memory_vectors_v1 (
    scope TEXT NOT NULL, revision TEXT NOT NULL, profile TEXT NOT NULL,
    vectors BLOB NOT NULL, PRIMARY KEY(scope,revision)
)"""
BATCH = 32


class Unavailable(Exception):
    """The configured local model could not produce valid embeddings."""


def model_folder():
    path = Path(os.environ.get("SWITCHYARD_EMBEDDING_MODEL", ""))
    if not path.is_absolute() or not (path / "modules.json").is_file():
        raise Unavailable
    return path


def model_files(folder):
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix in {
            ".json",
            ".safetensors",
            ".txt",
            ".model",
            ".bpe",
        }:
            yield path


def model_stamp():
    folder = model_folder().resolve()
    files = []
    for path in model_files(folder):
        stat = path.stat()
        files.append(
            (
                path,
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    return files


def fingerprint(folder):
    # Hash contents on load. The stamp is only for detecting local changes
    # between requests, never for identifying persisted vectors.
    files = []
    for path in model_files(folder):
        with path.open("rb") as stream:
            files.append(
                (
                    path.relative_to(folder).as_posix(),
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                )
            )
    return db._digest(
        [
            "memory-windows-v1",
            version("sentence-transformers"),
            version("transformers"),
            files,
        ]
    )


class Encoder:
    def __init__(self):
        folder = model_folder()
        self.profile = fingerprint(folder)
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            str(folder),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        self.limit = int(self.model.max_seq_length)
        dimension = getattr(self.model, "get_embedding_dimension", None)
        self.dim = int(
            dimension() if dimension else self.model.get_sentence_embedding_dimension()
        )
        if self.limit < 16 or self.dim <= 0:
            raise Unavailable

    def windows(self, text):
        # Split on text boundaries, then check the actual tokenizer budget again.
        # This keeps late paragraphs searchable even on short-context encoders.
        if (
            len(self.model.tokenizer.encode(text, add_special_tokens=True))
            <= self.limit
        ):
            yield text
            return
        if len(text) < 2:
            raise Unavailable
        mid = len(text) // 2
        space = text.rfind(" ", len(text) // 3, mid + 1)
        cut = space + 1 if 0 <= space < len(text) - 1 else mid
        yield from self.windows(text[:cut])
        yield from self.windows(text[cut:])

    def encode(self, texts):
        return self.model.encode(
            texts, batch_size=BATCH, show_progress_bar=False, convert_to_numpy=True
        )


class EncoderCache:
    """One lazy encoder per sequential worker. Never cache requests or database state."""

    def __init__(self):
        self.encoder = None
        self.stamp = None

    def get(self):
        stamp = model_stamp()
        if self.encoder is None or stamp != self.stamp:
            self.encoder = None
            encoder = Encoder()
            if stamp != model_stamp():
                raise Unavailable
            self.encoder, self.stamp = encoder, stamp
        return self.encoder


def embed(encoder, texts):
    parts = []
    ends = []
    for text in texts:
        parts.extend(encoder.windows(text))
        ends.append(len(parts))
    vectors = np.asarray(encoder.encode(parts), dtype="<f4")
    if vectors.shape != (len(parts), encoder.dim):
        raise Unavailable
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms == 0).any():
        raise Unavailable
    return np.split(vectors / norms, ends[:-1])


def warmup(cache):
    """Initialize the local tokenizer and inference runtime without accessing notes."""
    with redirect_stdout(sys.stderr):
        try:
            embed(cache.get(), ["warmup"])
        except Exception as exc:
            raise Unavailable from exc


def cached(blob, dim):
    if not isinstance(blob, bytes) or not blob or len(blob) % (4 * dim):
        return None
    vectors = np.frombuffer(blob, dtype="<f4").reshape(-1, dim)
    if np.isfinite(vectors).all() and np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        return vectors
    return None


def _write_cache(conn, sql, rows=None):
    """Skip optional writes on contention without changing the caller's read timeout."""
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    try:
        conn.execute("PRAGMA busy_timeout=0")
        with db.transaction(conn):
            if rows is None:
                conn.execute(sql)
            else:
                conn.executemany(sql, rows)
        return True
    except sqlite3.OperationalError as exc:
        if getattr(exc, "sqlite_errorcode", 0) & 255 not in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
        ):
            raise
        return False
    finally:
        conn.execute(f"PRAGMA busy_timeout={timeout}")


def _trigrams(text):
    return {text[i : i + 3] for i in range(len(text) - 2)}


def _terms(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def _signature(terms):
    # Ignore counters in longer templates, but keep short identifiers distinct.
    text = " ".join(terms)
    grams = _trigrams(re.sub(r"\d+", "#", text))
    return grams if len(grams) >= 12 else {text}


def diversify(notes, query):
    """Reward literal matches and demote near copies without dropping revisions."""
    tokens = set(_terms(query))
    query_grams = {g for t in tokens for g in _trigrams(t)}
    for note in notes:
        terms = _terms(note["content"])
        grams = {g for t in terms for g in _trigrams(t)}
        overlap = len(query_grams & grams) / max(1, len(query_grams))
        exact = len(tokens.intersection(terms)) / max(1, len(tokens))
        cosine = note["score"]
        note["rank_score"] = round(
            cosine + (1 - cosine) * (0.18 * overlap + 0.08 * exact), 6
        )

    # Candidate generation is bounded even when thousands of notes share
    # boilerplate. Confirm matches against the full signature, not just anchors.
    anchors = {}
    for note in sorted(notes, key=lambda n: -n["rank_score"]):
        signature = _signature(_terms(note["content"]))
        keys = sorted(signature)[:4]
        similar = any(
            len(signature & other) >= 0.8 * max(len(signature), len(other))
            for key in keys
            for other in anchors.get(key, ())
        )
        if similar:
            note["rank_score"] = round(note["rank_score"] - 0.5, 6)
        else:
            for key in keys:
                bucket = anchors.setdefault(key, [])
                if len(bucket) < 8:
                    bucket.append(signature)
    notes.sort(key=lambda n: -n["rank_score"])


def rank(conn, scope, query, notes, *, cache=None):
    # Third-party model diagnostics must never corrupt the binary stdio protocol.
    with redirect_stdout(sys.stderr):
        try:
            encoder = cache.get() if cache is not None else Encoder()
            [needle] = embed(encoder, [query])
        except Exception as exc:
            raise Unavailable from exc
        # SQLite may require a writer lock even for CREATE IF NOT EXISTS.
        # Keep using cached rows when another connection is writing.
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='bk_memory_vectors_v1'"
        ).fetchone()
        readable = writable = exists is not None or _write_cache(conn, CACHE)
        scores = {}
        for start in range(0, len(notes), BATCH):
            batch = {
                n["revision_id"]: n["content"] for n in notes[start : start + BATCH]
            }
            params = ",".join("?" for _ in batch)
            rows = []
            if readable:
                rows = conn.execute(
                    f"""SELECT revision,vectors FROM bk_memory_vectors_v1
                        WHERE scope=? AND profile=? AND revision IN ({params})""",
                    (scope, encoder.profile, *batch),
                ).fetchall()
            vectors = {key: cached(blob, encoder.dim) for key, blob in rows}
            missing = [key for key in batch if vectors.get(key) is None]
            if missing:
                # No open transaction during model inference. Commit completed
                # batches so a cancelled cold search can resume on the next call.
                try:
                    fresh = embed(encoder, [batch[key] for key in missing])
                except Exception as exc:
                    raise Unavailable from exc
                vectors.update(zip(missing, fresh, strict=True))
                if writable:
                    writable = _write_cache(
                        conn,
                        """INSERT OR REPLACE INTO bk_memory_vectors_v1
                           (scope,revision,profile,vectors) VALUES (?,?,?,?)""",
                        [
                            (scope, key, encoder.profile, vectors[key].tobytes())
                            for key in missing
                        ],
                    )
            for key, matrix in vectors.items():
                scores[key] = round(float(np.clip((matrix @ needle.T).max(), -1, 1)), 6)
        return encoder.profile, scores
