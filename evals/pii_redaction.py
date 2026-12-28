"""Measure how much labelled personal data the reply filter hides. Needs no API key.

In pii.txt, [[EMAIL|a@example.com]] marks an item. An item counts as hidden only if all of it is.
pii_clean.txt holds lines with no personal data, where nothing should be hidden.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from iops_agent.pii import find_pii

HERE = Path(__file__).parent
MARK = re.compile(r"\[\[(\w+)\|(.+?)\]\]")


def read(line: str) -> tuple[str, list[tuple[int, int, str]]]:
    """The plain text, and where each labelled item is in it."""
    text, items, position = "", [], 0
    for match in MARK.finditer(line):
        text += line[position : match.start()]
        items.append((len(text), len(text) + len(match[2]), match[1]))
        text += match[2]
        position = match.end()
    return text + line[position:], items


def evaluate(lines: list[str]) -> dict:
    total, hidden, missed, wrong = Counter(), Counter(), [], []
    for line in lines:
        text, items = read(line)
        spans = find_pii(text)
        for start, end, kind in items:
            total[kind] += 1
            if any(s <= start and end <= e for s, e, _ in spans):
                hidden[kind] += 1
            else:
                missed.append(f"{kind}: {text}")
        for s, e, kind in spans:
            if not any(s < end and start < e for start, end, _ in items):
                wrong.append(f"{kind} '{text[s:e]}': {text}")
    return {
        "items": total.total(),
        "hidden": hidden.total(),
        "recall": round(hidden.total() / total.total(), 3) if total else None,
        "by_kind": {kind: f"{hidden[kind]}/{n}" for kind, n in sorted(total.items())},
        "missed": missed,
        "wrongly_hidden": wrong,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", action="store_true", help="Use the small set for tuning rules")
    args = parser.parse_args()

    sets = {
        "seen while writing the rules": [
            "pii.txt",
            "pii_clean.txt",
            "pii_generated.txt",
            "pii_generated_clean.txt",
            "pii_generated_2.txt",
            "pii_generated_2_clean.txt",
        ],
        "unseen, written by another model": ["pii_generated_3.txt", "pii_generated_3_clean.txt"],
    }
    if args.dev:
        sets = {"tuning": ["pii_dev.txt"]}
    result = {}
    for name, files in sets.items():
        paths = [HERE / file for file in files if (HERE / file).exists()]
        if paths:
            lines = [x for p in paths for x in p.read_text(encoding="utf-8").splitlines()]
            result[name] = evaluate(lines)
    if not args.dev:
        output = HERE / "results" / "pii_redaction.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
