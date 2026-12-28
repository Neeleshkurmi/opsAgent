"""Compare three chunk sizes on the fixed 50-question set. Needs no API key.

A question counts as a hit when one of the retrieved chunks comes from the right document and
contains the exact phrase that answers the question.

Larger chunks carry more text, so "top 3" alone favours them. The equal-text columns remove that
advantage: they take chunks in rank order for as long as they fit in the same number of tokens.
"""

import json
from pathlib import Path

from langchain_core.vectorstores import InMemoryVectorStore

from iops_agent.config import Settings
from iops_agent.embeddings import LocalEmbeddings, count_tokens
from iops_agent.index import load_documents, split_documents

SIZES = (64, 128, 254)
BUDGETS = (254, 508)
HERE = Path(__file__).parent


def is_hit(question: dict, chunk) -> bool:
    text = " ".join(chunk.page_content.split())
    return chunk.metadata["source"] == question["source"] and question["evidence"] in text


def evaluate(size: int, questions: list[dict], documents, embeddings) -> dict:
    chunks = split_documents(documents, size)
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)

    ranks, context_tokens = {}, []
    budget_hits = dict.fromkeys(BUDGETS, 0)
    for question in questions:
        ranked = store.similarity_search(question["question"], k=len(chunks))
        ranks[question["id"]] = next(
            (rank for rank, chunk in enumerate(ranked, 1) if is_hit(question, chunk)), None
        )
        context_tokens.append(sum(count_tokens(c.page_content) for c in ranked[:3]))
        for budget in BUDGETS:
            used = 0
            for chunk in ranked:
                used += count_tokens(chunk.page_content)
                if used > budget:
                    break
                if is_hit(question, chunk):
                    budget_hits[budget] += 1
                    break

    n = len(questions)
    return {
        "chunk_tokens": size,
        "chunks": len(chunks),
        "top1": sum(r == 1 for r in ranks.values()) / n,
        "top3": sum(r is not None and r <= 3 for r in ranks.values()) / n,
        "top5": sum(r is not None and r <= 5 for r in ranks.values()) / n,
        "mrr": sum(1 / r for r in ranks.values() if r) / n,
        "mean_top3_tokens": sum(context_tokens) / n,
        **{f"within_{b}_tokens": hits / n for b, hits in budget_hits.items()},
        "missed_top3": [q for q, r in ranks.items() if r is None or r > 3],
    }


def main() -> None:
    lines = (HERE / "questions.jsonl").read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line) for line in lines]
    documents = load_documents(Settings().docs_dir)
    embeddings = LocalEmbeddings()
    results = [evaluate(size, questions, documents, embeddings) for size in SIZES]

    (HERE / "results").mkdir(exist_ok=True)
    output = HERE / "results" / "chunking.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for result in results:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
