"""Have another model write a personal-data test set, so the rules are not tested only on examples by
their own author. The rules were written by Claude, so any provider in .env is a different model.

A set is a fair test only once. After the rules are changed to fix its misses, it is a tuning set, and
the next measurement needs a new one:  python evals/make_pii_set.py --name pii_generated_4
"""

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel

from iops_agent.config import Settings
from iops_agent.llm import create_llm

HERE = Path(__file__).parent
KINDS = ("EMAIL", "PHONE", "CARD", "BANK", "ID", "DOB", "ADDRESS")
REGIONS = (
    "United States",
    "United Kingdom",
    "India",
    "France",
    "New Zealand",
    "Japan",
    "Poland",
    "Sweden",
    "Mexico",
    "Nigeria",
)

PROMPT = """\
Write 14 different replies that a company's internal HR, IT or finance assistant might send in English.
Most of the people in them live in: {region}.

Every reply contains one or two invented personal details. Wrap each one like [[KIND|value]], where KIND
is EMAIL, PHONE, CARD (payment card number), BANK (account number, IBAN, routing or sort code), ID
(government id, passport, tax or licence number), DOB (full date of birth) or ADDRESS (home address, as
one value). Use every kind at least twice across the replies.

Wrap only the value, never the words around it. Do not wrap names, dates that are not birth dates, or
ticket numbers. Vary the sentence structure and the way each value is formatted, as real people do."""

CLEAN_PROMPT = """\
Write 40 different replies that a company's internal HR, IT or finance assistant might send in English.
None contains personal data, apart from people's names. Fill them with other numbers and codes that could
be mistaken for it: ticket, invoice, order and tracking numbers, amounts, dates, times, room numbers,
version numbers, product codes and policy limits."""


class Replies(BaseModel):
    replies: list[str]


def fix_checksums(kind: str, value: str) -> str:
    """Models invent card numbers and IBANs with wrong check digits. Real ones are always valid."""
    if kind == "CARD":
        digits = [int(c) for c in value if c.isdigit()]
        total = sum(d if i % 2 else sum(divmod(d * 2, 10)) for i, d in enumerate(digits[-2::-1]))
        last = max(i for i, c in enumerate(value) if c.isdigit())
        return f"{value[:last]}{-total % 10}{value[last + 1 :]}"
    if kind == "BANK" and re.match(r"[A-Z]{2}\d{2}[\sA-Z0-9]{11,}$", value):
        body = re.sub(r"\s", "", value)
        number = int("".join(str(int(c, 36)) for c in body[4:] + body[:2] + "00"))
        return f"{value[:2]}{98 - number % 97:02d}{value[4:]}"
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="File name without .txt")
    args = parser.parse_args()
    target, clean_target = HERE / f"{args.name}.txt", HERE / f"{args.name}_clean.txt"
    if target.exists():
        raise SystemExit(f"{target.name} already exists. Delete it first to make a new set.")
    settings = Settings()
    llm = create_llm(settings, max_reply_tokens=8000, max_retries=8).with_structured_output(
        Replies, method="json_schema"
    )
    lines = []
    for region in REGIONS:
        for reply in llm.invoke(PROMPT.format(region=region)).replies:
            line = " ".join(reply.split())
            marks = re.findall(r"\[\[(\w+)\|(.+?)\]\]", line)
            if not marks or any(kind not in KINDS for kind, _ in marks):
                print("Skipped, badly labelled:", line)
                continue
            lines.append(
                re.sub(
                    r"\[\[(\w+)\|(.+?)\]\]",
                    lambda m: f"[[{m[1]}|{fix_checksums(m[1], m[2])}]]",
                    line,
                )
            )
    clean = [" ".join(reply.split()) for reply in llm.invoke(CLEAN_PROMPT).replies]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    clean_target.write_text("\n".join(clean) + "\n", encoding="utf-8")
    print(json.dumps({"model": settings.model_name, "lines": len(lines), "clean": len(clean)}))


if __name__ == "__main__":
    main()
