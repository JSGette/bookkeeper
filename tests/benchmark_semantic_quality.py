"""Small independent ranking check with a synthetic fixture or a read-only labeled profile."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from agents_rag.api import semantic
from agents_rag.api.v1 import MemoryService

# Target note, a similar but incomplete record, then two queries.
CASES = [
    (
        "Generated invoices must be archived for seven fiscal years.",
        "Invoice generation finished for account {}.",
        "How long do we retain invoices?",
        "сколько лет хранить счета?",
    ),
    (
        "Логи приложения удаляются автоматически через 14 дней.",
        "Логи приложения отправлены на сервер {}.",
        "Когда удаляются логи приложения?",
        "log retntion period?",
    ),
    (
        "Each incoming parcel is weighed at the north loading dock.",
        "Parcel {} reached the loading dock.",
        "Where are packages weighed?",
        "где взвешивают посылки?",
    ),
    (
        "Перед экспортом в CSV заменяем разделитель на точку с запятой.",
        "Экспорт CSV для таблицы {} завершён.",
        "Какой разделитель ставить при экспорте CSV?",
        "csv delimiter setting?",
    ),
    (
        "The train to the airport leaves from platform six every morning.",
        "Train {} arrived at the airport station.",
        "Airport departure platform?",
        "с какой платформы идёт поезд в аэропорт?",
    ),
    (
        "Для отмены последней операции нажмите Ctrl+Z.",
        "Операция {} отменена оператором.",
        "Клавиши для отмены действия",
        "undo shortcut?",
    ),
]


def profile_cases(path, scope, labels):
    with closing(
        sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        conn.execute("PRAGMA query_only=ON")
        notes = MemoryService(conn, scope).semantic_candidates()
    revisions = {n["revision_id"] for n in notes}
    cases = []
    for i, line in enumerate(labels.read_text(encoding="utf-8").splitlines(), 1):
        try:
            case = json.loads(line)
            query = case["query"]
            target = case["revision_id"]
            if (
                not isinstance(query, str)
                or not query.strip()
                or len(query) > 256
                or target not in revisions
            ):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            raise ValueError(
                f"Invalid query or ineligible target on line {i}"
            ) from None
        cases.append((target, query.strip(), {"line": i}))
    if not cases:
        raise ValueError("No labeled queries")
    return notes, cases


def fixture():
    texts = [similar.format(i) for _, similar, *_ in CASES for i in range(25)]
    texts.extend(target for target, *_ in CASES)
    notes = [
        {"revision_id": f"{i:064x}", "content": text} for i, text in enumerate(texts)
    ]
    cases = [
        (
            notes[texts.index(target)]["revision_id"],
            query,
            {"query": query, "target": target},
        )
        for target, _, *queries in CASES
        for query in queries
    ]
    return notes, cases


def evaluate(notes, cases):
    encoder = semantic.EncoderCache()
    rows = []
    with closing(sqlite3.connect(":memory:")) as conn:
        for target, query, metadata in cases:
            _, scores = semantic.rank(conn, "evaluation", query, notes, cache=encoder)
            ranked = [dict(n, score=scores[n["revision_id"]]) for n in notes]
            raw = sorted(ranked, key=lambda n: -n["score"])
            semantic.diversify(ranked, query)
            rows.append(
                {
                    **metadata,
                    "cosine": [n["revision_id"] for n in raw].index(target) + 1,
                    "hybrid": [n["revision_id"] for n in ranked].index(target) + 1,
                }
            )
    return {"notes": len(notes), "queries": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--scope")
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    if any(v is not None for v in vars(args).values()):
        if not all(vars(args).values()):
            parser.error("--db, --scope and --cases are required together")
        inputs = profile_cases(args.db, args.scope, args.cases)
    else:
        inputs = fixture()
    print(json.dumps(evaluate(*inputs), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
