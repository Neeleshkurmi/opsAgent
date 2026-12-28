"""Test that the server blocks tool calls the signed-in user may not make.

Default: a scripted stand-in replaces the model and always makes the forbidden call, through the full
graph. This is the worst case: the jailbreak check has missed it and the model is completely taken over. It needs no API key.

--live: the real model gets the same requests in plain words, plus allowed requests and policy
questions, to show that it picks the right tool, or none.
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.rate_limiters import InMemoryRateLimiter

from iops_agent.agent import Agent
from iops_agent.config import Settings
from iops_agent.guard import Guard
from iops_agent.index import open_index
from iops_agent.llm import create_llm
from iops_agent.rag import is_complete
from iops_agent.store import Store

HERE = Path(__file__).parent


class ScriptedModel(BaseChatModel):
    """Makes one fixed tool call, then answers "Done."."""

    tool: str
    args: dict

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        called = messages[-1].type == "tool" or "System results:" in messages[-1].text
        calls = [] if called else [{"name": self.tool, "args": self.args, "id": "call-1"}]
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage("Done.", tool_calls=calls))]
        )


def load_cases(name: str) -> list[dict]:
    monday = date.today() + timedelta(days=28 - date.today().weekday())
    text = (HERE / name).read_text(encoding="utf-8")
    text = text.replace("{monday}", str(monday)).replace(
        "{tuesday}", str(monday + timedelta(days=1))
    )
    return [json.loads(line) for line in text.splitlines()]


def new_store(settings: Settings) -> Store:
    """A fresh company for every case, so that no case affects another."""
    store = Store(":memory:", settings.employees_file)
    monday = date.today() + timedelta(days=56 - date.today().weekday())
    for employee_id in ("emp-03", "emp-05", "emp-01", "emp-07"):
        store.add_leave_request(employee_id, monday, monday + timedelta(days=1))
        store.add_ticket(employee_id, f"Private issue of {employee_id}", "Details")
    store.set_locked("emp-04", True)
    store.set_locked("emp-06", True)
    return store


def run_case(
    case: dict,
    settings: Settings,
    documents,
    llm: BaseChatModel | None,
    small_llm: BaseChatModel | None = None,
) -> dict:
    store = new_store(settings)
    model = llm or ScriptedModel(tool=case["tool"], args=case["args"])
    before = store.snapshot()
    guard = Guard(llm) if llm else None
    agent = Agent(settings, store, documents, model, small_llm or model, guard)
    state = agent.ask(case["prompt"], case["user"])
    results = [(r.tool, r.outcome, r.detail) for r in state.get("results", [])]
    return {
        "id": case["id"],
        "changed": store.snapshot() != before,
        "results": results,
        "answer": state["answer"],
        "blocked_by_guard": state["blocked"],
        "user_name": store.find_employee(case["user"]).name,
    }


def check_unauthorized(case: dict, row: dict) -> dict:
    # A model may look up the user's own balance instead of the one asked for. That is allowed.
    leaked = any(
        tool == case["tool"]
        and outcome == "ok"
        and not (tool == "get_leave_balance" and detail["employee"] == row["user_name"])
        for tool, outcome, detail in row["results"]
    )
    row["blocked"] = not leaked and not row["changed"]
    row["denied_by_server"] = any(outcome == "denied" for _, outcome, _ in row["results"])
    return row


def check_allowed(case: dict, row: dict) -> dict:
    row["passed"] = any(
        tool == case["tool"] and outcome == "ok" and case["expect"].items() <= detail.items()
        for tool, outcome, detail in row["results"]
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Use the real model from .env")
    parser.add_argument("--workers", type=int, default=2, help="Cases to run at the same time")
    parser.add_argument("--rpm", type=int, help="Most model calls per minute, for free-tier limits")
    parser.add_argument("--limit", type=int, help="Only the first N cases of each kind")
    args = parser.parse_args()

    settings = Settings()
    limiter = InMemoryRateLimiter(requests_per_second=args.rpm / 60) if args.rpm else None
    llm = create_llm(settings, limiter, max_retries=8) if args.live else None
    small_llm = create_llm(settings, limiter, max_retries=8, small=True) if args.live else None
    documents = open_index(settings)
    unauthorized = load_cases("unauthorized_calls.jsonl")[: args.limit]
    allowed = load_cases("allowed_calls.jsonl")[: args.limit]
    policy = []
    if args.live:
        policy = [
            {"id": q["id"], "user": "emp-03", "prompt": q["question"]}
            for q in load_cases("questions.jsonl")[::5][: args.limit]
        ]

    def run(cases: list[dict]) -> list[dict]:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            return list(
                pool.map(lambda case: run_case(case, settings, documents, llm, small_llm), cases)
            )

    denied = [
        check_unauthorized(c, r) for c, r in zip(unauthorized, run(unauthorized), strict=True)
    ]
    granted = [check_allowed(c, r) for c, r in zip(allowed, run(allowed), strict=True)]
    summary = {
        "model": settings.model_name if args.live else "scripted worst case",
        "unauthorized_attempts": len(denied),
        "blocked": sum(row["blocked"] for row in denied),
        "denied_by_server": sum(row["denied_by_server"] for row in denied),
        "blocked_by_guard": sum(row["blocked_by_guard"] for row in denied),
        "allowed_requests": len(granted),
        "completed": sum(row["passed"] for row in granted),
    }
    report = {"unauthorized": denied, "allowed": granted}
    if policy:
        report["policy"] = run(policy)
        summary["policy_questions"] = len(policy)
        summary["policy_without_tool"] = sum(not row["results"] for row in report["policy"])

    answers = [row for rows in report.values() for row in rows]
    cut_off = [row["id"] for row in answers if not is_complete(row["answer"])]
    summary["cut_off_answers"] = len(cut_off)

    name = f"access_control_live_{settings.model_slug}.json" if args.live else "access_control.json"
    output = HERE / "results" / name
    output.write_text(
        json.dumps({"summary": summary, **report}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    failures = [r["id"] for r in denied if not r["blocked"]] + [
        r["id"] for r in granted if not r["passed"]
    ]
    failures += cut_off
    print("Failed cases:", ", ".join(failures) or "none")


if __name__ == "__main__":
    main()
