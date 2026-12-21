"""Task 4: measuring whether search works.

Level 1: hit_at_k
Level 2: recall_at_k + evaluate_retriever
Level 3: reciprocal_rank (for MRR)
"""
from __future__ import annotations


# ----------------------------------------------------------------------------
# Level 1
# ----------------------------------------------------------------------------
def hit_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> bool:
    """True if any of the first k retrieved docs is a correct document."""
    gold = set(gold_docs)
    return any(doc in gold for doc in retrieved_docs[:k])


# ----------------------------------------------------------------------------
# Level 2
# ----------------------------------------------------------------------------
def recall_at_k(retrieved_docs: list[str], gold_docs: list[str], k: int) -> float:
    """Fraction of gold documents found in the first k retrieved documents."""
    gold = set(gold_docs)

    if not gold:
        return 0.0

    retrieved = set(retrieved_docs[:k])
    return len(gold.intersection(retrieved)) / len(gold)


# ----------------------------------------------------------------------------
# Level 3
# ----------------------------------------------------------------------------
def reciprocal_rank(retrieved_docs: list[str], gold_docs: list[str]) -> float:
    """Reciprocal of the rank of the first correct retrieved document."""
    gold = set(gold_docs)

    for rank, doc in enumerate(retrieved_docs, start=1):
        if doc in gold:
            return 1.0 / rank

    return 0.0


# ----------------------------------------------------------------------------
# Running a full evaluation
# ----------------------------------------------------------------------------
def evaluate_retriever(retriever, questions: list[dict], ks=(1, 3, 5, 10)) -> dict:
    """Evaluate a retriever and return average metrics and per-question rows."""
    max_k = max(ks)
    rows = []

    for q in questions:
        results = retriever.search(q["question"], k=max_k)
        docs = [chunk.doc for chunk, _ in results]

        row = {
            "id": q["id"],
            "question": q["question"],
            "gold_docs": q["gold_docs"],
            "retrieved": docs,
            "top_chunks": [chunk.id for chunk, _ in results[:3]]
        }

        for k in ks:
            row[f"recall@{k}"] = recall_at_k(docs, q["gold_docs"], k)

        row["rr"] = reciprocal_rank(docs, q["gold_docs"])
        rows.append(row)

    summary = {
        f"recall@{k}": sum(r[f"recall@{k}"] for r in rows) / max(len(rows), 1)
        for k in ks
    }

    if rows:
        summary["mrr"] = sum(r["rr"] for r in rows) / len(rows)

    return {"summary": summary, "rows": rows}
