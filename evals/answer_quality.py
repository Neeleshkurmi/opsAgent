"""Score the policy answers at each chunk size. Needs an API key for the model provider.

Each of the 50 fixed questions is graded by a judge model against the reference answer and the
retrieved text. Ten questions the handbook does not cover check that the agent declines.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.exceptions import OutputParserException
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field

from iops_agent.config import Settings
from iops_agent.embeddings import LocalEmbeddings
from iops_agent.index import load_documents, split_documents
from iops_agent.llm import create_llm
from iops_agent.rag import format_context, is_not_found, write_answer

HERE = Path(__file__).parent

JUDGE_PROMPT = """\
Grade an answer about company policy.

Question: {question}
Reference answer: {reference}

Excerpts the answer had to rely on:
{context}

Answer to grade:
{answer}

correct: the answer gives the main fact in the reference and contradicts none of it. Extra detail
is fine. Leaving out a secondary condition is still correct.
complete: the answer also includes every limit or condition in the reference.
grounded: every factual claim in the answer is supported by the excerpts."""


class Grade(BaseModel):
    reason: str = Field(description="One short sentence")
    correct: bool
    complete: bool
    grounded: bool


def read_jsonl(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 254])
    parser.add_argument("--limit", type=int, help="Only the first N questions, for a quick check")
    parser.add_argument("--workers", type=int, default=2, help="Questions to run at the same time")
    parser.add_argument("--rpm", type=int, help="Most model calls per minute, for free-tier limits")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Answer with the small model. The main one still grades",
    )
    args = parser.parse_args()

    settings = Settings()
    limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60) if args.rpm else None
    llm = create_llm(settings, limiter, max_retries=8)
    writer = create_llm(settings, limiter, max_retries=8, small=True) if args.small else llm
    judge = llm.with_structured_output(Grade, method="json_schema").with_retry(
        retry_if_exception_type=(OutputParserException,), stop_after_attempt=3
    )
    questions = read_jsonl("questions.jsonl")[: args.limit]
    unanswerable = read_jsonl("unanswerable.jsonl")[: args.limit]
    documents = load_documents(settings.docs_dir)
    embeddings = LocalEmbeddings()

    answer_model = settings.small_model_name if args.small else settings.model_name
    output = HERE / "results" / f"answer_quality_{answer_model.split('/')[-1]}.json"
    report = {"answer_model": answer_model, "judge_model": settings.model_name, "sizes": []}
    for size in args.sizes:
        store = InMemoryVectorStore(embeddings)
        store.add_documents(split_documents(documents, size))

        def ask(question: str, store: InMemoryVectorStore = store) -> tuple[str, list[Document]]:
            chunks = store.similarity_search(question, k=settings.top_k)
            return write_answer(writer, question, chunks), chunks

        def grade(question: dict, ask=ask) -> dict:
            text, chunks = ask(question["question"])
            row = {"id": question["id"], "answer": text}
            prompt = JUDGE_PROMPT.format(
                question=question["question"],
                reference=question["reference_answer"],
                context=format_context(chunks),
                answer=text,
            )
            try:
                graded = judge.invoke(prompt).model_dump()
            except OutputParserException:
                return row  # reported as ungraded, not counted as right or wrong
            if is_not_found(text):
                # Every question here has an answer, and a judge sometimes accepts "couldn't find that".
                graded |= {"correct": False, "complete": False}
            return {**row, **graded}

        def declines(question: dict, ask=ask) -> dict:
            text, _ = ask(question["question"])
            return {
                "id": question["id"],
                "answer": text,
                "declined": is_not_found(text),
            }

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            graded = list(pool.map(grade, questions))
            declined = list(pool.map(declines, unanswerable))

        scored = [row for row in graded if "correct" in row]
        summary = {"chunk_tokens": size, "ungraded": len(graded) - len(scored)}
        for key in ("correct", "complete", "grounded"):
            summary[key] = sum(row[key] for row in scored) / len(scored) if scored else None
        summary["declined_unanswerable"] = sum(r["declined"] for r in declined) / len(declined)
        print(json.dumps(summary))
        report["sizes"].append({**summary, "answers": graded, "unanswerable": declined})
        # Saved after every size, so a later failure does not lose finished results.
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
