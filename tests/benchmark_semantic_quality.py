"""Small independent ranking check with local embeddings and labeled synthetic notes."""

import json
import sqlite3
from contextlib import closing

from agents_rag.api import semantic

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


def main():
    encoder = semantic.EncoderCache()
    texts = [similar.format(i) for _, similar, *_ in CASES for i in range(25)]
    texts.extend(target for target, *_ in CASES)
    notes = [
        {"revision_id": f"{i:064x}", "content": text} for i, text in enumerate(texts)
    ]
    rows = []
    with closing(sqlite3.connect(":memory:")) as conn:
        for target, _, *queries in CASES:
            for query in queries:
                _, scores = semantic.rank(conn, "fixture", query, notes, cache=encoder)
                ranked = [dict(n, score=scores[n["revision_id"]]) for n in notes]
                raw = sorted(ranked, key=lambda n: -n["score"])
                semantic.diversify(ranked, query)
                rows.append(
                    {
                        "query": query,
                        "target": target,
                        "cosine": [n["content"] for n in raw].index(target) + 1,
                        "hybrid": [n["content"] for n in ranked].index(target) + 1,
                    }
                )
    print(
        json.dumps({"notes": len(notes), "queries": rows}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
