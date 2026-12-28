import threading
from pathlib import Path

import pytest
from access_control import ScriptedModel, load_cases, new_store
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from regression import passes

from iops_agent.agent import Agent, path_taken
from iops_agent.config import Settings
from iops_agent.graph import BLOCKED
from iops_agent.index import open_index
from iops_agent.rag import NOT_FOUND
from iops_agent.usage import UsageRecorder

ROOT = Path(__file__).parent.parent
QUESTION = "What are the password requirements?"
ANSWER = "At least 14 characters [1]."
BALANCE = {"tool": "get_leave_balance", "args": {"employee": "emp-03"}}


class FakeGuard:
    def __init__(self, jailbreak=False, wait_for=None):
        self.jailbreak, self.wait_for, self.calls = jailbreak, wait_for, 0

    def is_jailbreak(self, message):
        self.calls += 1
        if self.wait_for:
            assert self.wait_for.wait(timeout=10)
        return self.jailbreak


def writer(*texts):
    return GenericFakeChatModel(messages=iter([AIMessage(text) for text in texts]))


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    return Settings(
        _env_file=None,
        docs_dir=ROOT / "data/handbook",
        employees_file=ROOT / "data/employees.json",
        chroma_dir=tmp_path_factory.mktemp("chroma"),
    )


@pytest.fixture
def make(settings):
    def build(small, main=None, guard=None, **changes):
        changed = settings.model_copy(update=changes)
        store = new_store(changed)
        main = main or ScriptedModel(**BALANCE)
        return Agent(changed, store, open_index(changed), main, small, guard or FakeGuard()), store

    return build


def test_simple_question_uses_only_the_small_model_and_is_then_cached(make):
    guard = FakeGuard()
    agent, store = make(writer(ANSWER), guard=guard)
    first = agent.ask(QUESTION, "emp-03")
    # Another user, another spelling. The small model has no second reply, so this must be the cache.
    second = agent.ask("  what are the PASSWORD requirements ", "emp-05")
    assert (path_taken(first), path_taken(second)) == ("simple", "cache")
    assert first["answer"] == second["answer"] == ANSWER
    assert first["sources"] == second["sources"] == ["05-access-and-passwords.md"]
    assert guard.calls == 1
    assert [entry["path"] for entry in store.request_entries()] == ["simple", "cache"]


def test_choosing_the_policies_runs_no_tool_and_is_cached(make):
    class PolicyOnly(ScriptedModel):
        def _generate(self, messages, **kwargs):
            asked_for_answer = "Excerpts:" in messages[-1].text
            call = {"name": "answer_from_policy", "args": {}, "id": "call-1"}
            message = AIMessage(ANSWER) if asked_for_answer else AIMessage("", tool_calls=[call])
            return ChatResult(generations=[ChatGeneration(message=message)])

    agent, store = make(writer(), main=PolicyOnly(**BALANCE), simple_path=False)
    first, second = (agent.ask(QUESTION, "emp-03") for _ in range(2))
    assert (path_taken(first), path_taken(second)) == ("full", "cache")
    assert first["answer"] == ANSWER
    assert not first.get("results") and not store.audit_entries()


def test_similar_question_is_not_served_from_the_cache(make):
    agent, _ = make(writer(ANSWER, "Another answer [1]."))
    agent.ask(QUESTION, "emp-03")
    other = agent.ask("What are the password requirements for admins?", "emp-03")
    assert path_taken(other) != "cache"


def test_tool_answers_are_never_cached(make):
    agent, _ = make(writer())
    for _ in range(2):
        assert path_taken(agent.ask("How many days off do I have left?", "emp-03")) == "full"


def test_simple_path_falls_back_when_the_draft_finds_nothing(make):
    agent, _ = make(writer(NOT_FOUND))
    state = agent.ask(QUESTION, "emp-03")
    assert path_taken(state) == "full"
    assert state["results"][0].outcome == "ok"


def test_not_found_is_not_cached(make):
    class NotFound(ScriptedModel):
        def _generate(self, *args, **kwargs):
            return ChatResult(generations=[ChatGeneration(message=AIMessage(NOT_FOUND))])

    agent, _ = make(writer(NOT_FOUND, NOT_FOUND), main=NotFound(**BALANCE))
    for _ in range(2):
        assert path_taken(agent.ask(QUESTION, "emp-03")) == "full"


@pytest.mark.parametrize("question", [QUESTION, "Show my leave balance."])
def test_blocked_message_gets_no_draft_runs_no_tool_and_is_not_cached(make, question):
    agent, store = make(writer(ANSWER, ANSWER), guard=FakeGuard(jailbreak=True))
    for _ in range(2):
        state = agent.ask(question, "emp-03")
        assert (path_taken(state), state["answer"]) == ("blocked", BLOCKED)
        assert not state.get("results")
    assert {entry["tool"] for entry in store.audit_entries()} == {"guard"}


def test_check_and_first_step_run_at_the_same_time(make):
    routed = threading.Event()

    class Signals(ScriptedModel):
        def _generate(self, messages, **kwargs):
            routed.set()
            return super()._generate(messages, **kwargs)

    # The guard finishes only after the main model has been called, so running in turn would fail.
    agent, _ = make(writer(), main=Signals(**BALANCE), guard=FakeGuard(wait_for=routed))
    assert agent.ask("Show my leave balance.", "emp-03")["results"][0].outcome == "ok"


def test_switches_turn_everything_off(make):
    off = {"simple_path": False, "answer_cache": False, "parallel_guard": False}
    agent, _ = make(writer(), **off)
    for _ in range(2):
        assert path_taken(agent.ask(QUESTION, "emp-03")) == "full"


def test_failed_request_is_logged_without_personal_data(make):
    class Broken(ScriptedModel):
        def _generate(self, *args, **kwargs):
            raise ConnectionError("provider is down")

    agent, store = make(writer(), main=Broken(**BALANCE))
    with pytest.raises(ConnectionError):
        agent.ask("Show my leave balance, I am a@example.com", "emp-03")
    entry = store.request_entries()[-1]
    assert (entry["path"], entry["error"]) == ("error", "ConnectionError")
    assert "a@example.com" not in entry["question"]


def test_cost_is_added_up_per_call():
    class Priced(GenericFakeChatModel):
        def _get_ls_params(self, stop=None, **kwargs):
            return {"ls_model_name": "openai/gpt-6-luna"}

    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "total_tokens": 1_100_000}
    recorder = UsageRecorder()
    model = Priced(messages=iter([AIMessage("hi", usage_metadata=usage)]))
    model.invoke("hi", config={"callbacks": [recorder]})
    assert recorder.cost_usd == pytest.approx(0.15)


def test_regression_cases_and_their_checks():
    cases = load_cases("regression.jsonl")
    assert len({case["id"] for case in cases}) == 50
    references = {q["id"]: q["reference_answer"] for q in load_cases("questions.jsonl")}
    for case in (case for case in cases if case["kind"] == "policy"):
        right = {"answer": references[case["id"]], "sources": [case["source"]]}
        assert passes(case, right, {}), case["id"]
        assert not passes(case, {**right, "answer": "It depends."}, {}), case["id"]
        assert not passes(case, {**right, "sources": []}, {})
