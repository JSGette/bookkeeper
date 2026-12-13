"""Offline semantic ranking of reviewed memory revisions, independent of the file index."""

import hashlib
import os
import sys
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


def fingerprint(folder):
    # A model directory can be replaced in place. Include the weights, tokenizer
    # and pooling configuration, not just its name or embedding dimension.
    files = []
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
            with path.open("rb") as stream:
                files.append(
                    (
                        relative.as_posix(),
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


def cached(blob, dim):
    if not blob or len(blob) % (4 * dim):
        return None
    vectors = np.frombuffer(blob, dtype="<f4").reshape(-1, dim)
    if np.isfinite(vectors).all() and np.allclose(
        np.linalg.norm(vectors, axis=1), 1, atol=1e-5
    ):
        return vectors
    return None


def rank(conn, scope, query, notes):
    # Third-party model diagnostics must never corrupt the binary stdio protocol.
    with redirect_stdout(sys.stderr):
        try:
            encoder = Encoder()
            [needle] = embed(encoder, [query])
        except Exception as exc:
            raise Unavailable from exc
        with db.transaction(conn):
            conn.execute(CACHE)
        scores = {}
        for start in range(0, len(notes), BATCH):
            batch = {
                n["revision_id"]: n["content"] for n in notes[start : start + BATCH]
            }
            params = ",".join("?" for _ in batch)
            with db.transaction(conn):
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
                with db.transaction(conn):
                    conn.executemany(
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
