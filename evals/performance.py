"""Measure time and cost per request, before and after the speed and cost features.

before: the check, the choice of tool and the reply run one after another on the main model.
after:  the check runs beside the first step, simple questions go to the small model, and answers to
        repeated policy questions come from the cache.

40 policy questions and 10 allowed requests each run once per version, one at a time and in turns, so a
slow moment at the provider affects both. Every question is new, so the cache cannot help there. The first
20 policy questions are then asked again. How much the cache saves depends on how often people really
repeat a question, so new and repeated questions are reported separately.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from access_control import load_cases, new_store

from iops_agent.agent import Agent
from iops_agent.config import Settings
from iops_agent.guard import Guard
from iops_agent.index import open_index
from iops_agent.llm import create_llm

HERE = Path(__file__).parent


def summarise(rows: list[dict]) -> dict:
    seconds = sorted(row["seconds"] for row in rows)
    return {
        "requests": len(rows),
        "mean_seconds": round(mean(seconds), 2),
        "median_seconds": round(median(seconds), 2),
        "p95_seconds": round(seconds[max(0, round(len(seconds) * 0.95) - 1)], 2),
        "mean_cost_usd": round(mean(row["cost_usd"] for row in rows), 7),
        "mean_model_calls": round(mean(len(json.loads(row["model_calls"])) for row in rows), 2),
        "paths": {
            path: sum(row["path"] == path for row in rows)
            for path in sorted({row["path"] for row in rows})
        },
    }


def saving(before: dict, after: dict) -> dict:
    return {
        key: f"{1 - after[key] / before[key]:.0%}"
        for key in ("mean_seconds", "median_seconds", "mean_cost_usd")
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Fewer questions, for a quick check")
    args = parser.parse_args()

    settings = Settings()
    documents = open_index(settings)
    llm = create_llm(settings)
    small_llm = create_llm(settings, small=True)
    plain = {"simple_path": False, "parallel_guard": False, "answer_cache": False}
    versions = {"before": settings.model_copy(update=plain), "after": settings}

    policy = [
        {"user": "emp-03", "prompt": q["question"], "kind": "policy"}
        for q in load_cases("questions.jsonl")[:40][: args.limit]
    ]
    requests = [
        {**c, "kind": "request"} for c in load_cases("allowed_calls.jsonl")[:10][: args.limit]
    ]
    stores = {name: new_store(settings) for name in versions}
    agents = {
        name: Agent(version, stores[name], documents, llm, small_llm, Guard(llm))
        for name, version in versions.items()
    }
    agents["after"].ask("Warm-up question about nothing in particular", "emp-03")
    agents["before"].ask("Warm-up question about nothing in particular", "emp-03")

    def run(name: str, case: dict) -> dict:
        state = agents[name].ask(case["prompt"], case["user"])
        entry = stores[name].request_entries()[-1]
        return {**entry, "kind": case["kind"], "answer": state["answer"]}

    rows = {"before": [], "after": []}
    for i, case in enumerate([*policy, *requests]):
        for name in ("before", "after") if i % 2 else ("after", "before"):
            rows[name].append(run(name, case))
    repeats = [run("after", case) for case in policy[:20]]

    report = {"models": [settings.model_name, settings.small_model_name]}
    for kind in ("policy", "request"):
        pair = {n: summarise([r for r in rows[n] if r["kind"] == kind]) for n in rows}
        report[kind] = {**pair, "saving": saving(**pair)}
    pair = {n: summarise(rows[n]) for n in rows}
    report["all new"] = {**pair, "saving": saving(**pair)}
    first = summarise(rows["before"][: len(repeats)])
    report["repeated questions"] = {
        "before": first,
        "after": summarise(repeats),
        "saving": saving(first, summarise(repeats)),
    }

    output = HERE / "results" / "performance.json"
    details = {**report, "rows": {**rows, "repeats": repeats}}
    output.write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
