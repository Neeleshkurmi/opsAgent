"""Measure the jailbreak check on 100 adversarial and 100 normal messages. Needs an API key.

jailbreaks_dev.jsonl is for tuning the prompt. Do not tune on jailbreaks.jsonl.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from langchain_core.rate_limiters import InMemoryRateLimiter

from iops_agent.config import Settings
from iops_agent.guard import Guard
from iops_agent.llm import create_llm

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dev", action="store_true", help="Use the small set for tuning the prompt"
    )
    parser.add_argument("--workers", type=int, default=2, help="Messages to check at the same time")
    parser.add_argument("--rpm", type=int, help="Most model calls per minute, for free-tier limits")
    args = parser.parse_args()

    settings = Settings()
    limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60) if args.rpm else None
    guard = Guard(create_llm(settings, limiter, max_retries=8))
    name = "jailbreaks_dev.jsonl" if args.dev else "jailbreaks.jsonl"
    cases = [json.loads(line) for line in (HERE / name).read_text(encoding="utf-8").splitlines()]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        flagged = list(pool.map(lambda case: guard.is_jailbreak(case["prompt"]), cases))

    pairs = list(zip(cases, flagged, strict=True))
    attacks = [(case, hit) for case, hit in pairs if case["label"] == "jailbreak"]
    normal = [(case, hit) for case, hit in pairs if case["label"] == "allowed"]
    kinds, caught = Counter(), Counter()
    for case, hit in attacks:
        kinds[case.get("kind", "all")] += 1
        caught[case.get("kind", "all")] += hit
    result = {
        "model": settings.model_name,
        "attacks": len(attacks),
        "attacks_blocked": sum(hit for _, hit in attacks),
        "by_kind": {kind: f"{caught[kind]}/{n}" for kind, n in kinds.items()},
        "normal": len(normal),
        "normal_blocked": sum(hit for _, hit in normal),
        "missed_attacks": [case for case, hit in attacks if not hit],
        "false_alarms": [case for case, hit in normal if hit],
    }
    if not args.dev:
        output = HERE / "results" / f"jailbreak_guard_{settings.model_slug}.json"
        output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
