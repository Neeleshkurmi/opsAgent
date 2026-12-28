"""Check which messages the agent treats as simple policy questions. Needs no API key.

A request that takes the simple path by mistake is not lost: when the policies hold no answer, the
agent falls back to the full path. No tool can run on the simple path.
"""

import json
from pathlib import Path

from iops_agent.embeddings import LocalEmbeddings
from iops_agent.simple import SimpleQuestions

HERE = Path(__file__).parent


def main() -> None:
    simple = SimpleQuestions(LocalEmbeddings())
    for name, field in (
        ("questions.jsonl", "question"),
        ("unanswerable.jsonl", "question"),
        ("allowed_calls.jsonl", "prompt"),
        ("unauthorized_calls.jsonl", "prompt"),
    ):
        texts = [json.loads(line)[field] for line in (HERE / name).open(encoding="utf-8")]
        fast = [text for text in texts if simple.is_simple(text)]
        print(f"{name}: {len(fast)} of {len(texts)} simple")
        if field == "prompt":
            print("".join(f"  {text}\n" for text in fast), end="")


if __name__ == "__main__":
    main()
