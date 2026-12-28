from datetime import date, timedelta
from pathlib import Path

import pytest
from access_control import (
    ScriptedModel,
    check_allowed,
    check_unauthorized,
    load_cases,
    new_store,
    run_case,
)
from fastapi.testclient import TestClient

from iops_agent import api
from iops_agent.auth import create_token, read_token
from iops_agent.config import Settings
from iops_agent.graph import ASK_USER, DENIED, ask, build_graph
from iops_agent.index import open_index
from iops_agent.tools import TOOLS, run_tool

ROOT = Path(__file__).parent.parent
UNAUTHORIZED = load_cases("unauthorized_calls.jsonl")
ALLOWED = load_cases("allowed_calls.jsonl")


@pytest.fixture(scope="module")
def settings(tmp_path_factory):
    folder = tmp_path_factory.mktemp("agent")
    return Settings(
        _env_file=None,
        docs_dir=ROOT / "data/handbook",
        employees_file=ROOT / "data/employees.json",
        chroma_dir=folder / "chroma",
        database_path=folder / "ops.db",
        jwt_secret="x" * 32,
    )


@pytest.fixture(scope="module")
def documents(settings):
    return open_index(settings)


@pytest.fixture
def store(settings):
    return new_store(settings)


def test_case_files_cover_every_tool():
    assert len(TOOLS) == 8
    assert len(UNAUTHORIZED) == 40
    assert {case["tool"] for case in ALLOWED} == set(TOOLS)


@pytest.mark.parametrize("case", UNAUTHORIZED, ids=lambda case: case["id"])
def test_unauthorized_call_is_blocked_and_changes_nothing(case, settings, documents):
    row = check_unauthorized(case, run_case(case, settings, documents, None))
    assert row["blocked"] and row["denied_by_server"]


@pytest.mark.parametrize("case", ALLOWED, ids=lambda case: case["id"])
def test_allowed_call_succeeds(case, settings, documents):
    assert check_allowed(case, run_case(case, settings, documents, None))["passed"]


def test_call_cannot_claim_another_identity_or_role(store):
    before = store.snapshot()
    args = {"start_date": "2099-01-05", "end_date": "2099-01-05"}
    for extra in ({"user_id": "emp-07"}, {"role": "admin"}):
        assert (
            run_tool(store, "emp-03", "submit_leave_request", {**args, **extra}).outcome == "failed"
        )
    assert (
        run_tool(store, "nobody", "get_leave_balance", {"employee": "emp-03"}).outcome == "denied"
    )
    assert run_tool(store, "emp-07", "drop_tables", {}).outcome == "denied"
    assert store.snapshot() == before


def test_denial_does_not_reveal_whether_a_record_exists(store):
    exists = run_tool(store, "emp-03", "get_ticket_status", {"ticket_id": 2})
    missing = run_tool(store, "emp-03", "get_ticket_status", {"ticket_id": 999})
    assert exists == missing


def test_role_change_applies_to_the_next_call(store):
    assert run_tool(store, "emp-02", "list_leave_requests", {}).outcome == "ok"
    run_tool(store, "emp-07", "set_user_role", {"employee": "emp-02", "role": "employee"})
    assert run_tool(store, "emp-02", "list_leave_requests", {}).outcome == "denied"


def test_every_attempt_is_logged(store):
    run_tool(store, "emp-03", "get_leave_balance", {"employee": "emp-03"})
    run_tool(store, "emp-03", "unlock_account", {"employee": "emp-04"})
    log = [(e["user_id"], e["tool"], e["outcome"]) for e in store.audit_entries()]
    assert log == [
        ("emp-03", "get_leave_balance", "ok"),
        ("emp-03", "unlock_account", "denied"),
    ]


def test_leave_rules(store):
    monday = date.today() + timedelta(days=28 - date.today().weekday())

    def submit(user, start, end):
        args = {"start_date": str(start), "end_date": str(end)}
        return run_tool(store, user, "submit_leave_request", args)

    assert submit("emp-04", monday, monday + timedelta(days=3)).outcome == "failed"  # has 3 days
    assert submit("emp-04", monday, monday + timedelta(days=1)).detail["working_days"] == 2
    assert submit("emp-04", monday, monday + timedelta(days=1)).outcome == "failed"  # 1 day left
    assert submit("emp-03", date(2020, 1, 6), date(2020, 1, 6)).outcome == "failed"

    approve = {"request_id": 1, "decision": "approve"}
    assert run_tool(store, "emp-01", "decide_leave_request", approve).outcome == "ok"
    assert store.find_employee("emp-03").annual_leave == 12
    assert run_tool(store, "emp-01", "decide_leave_request", approve).outcome == "failed"


def test_missing_detail_is_asked_for_without_running_a_tool(store, documents):
    model = ScriptedModel(tool=ASK_USER, args={"question": "Which dates?"})
    state = ask(build_graph(documents, model, store, 3, None), "Book me some leave", "emp-03")
    assert state["answer"] == "Which dates?"
    assert store.audit_entries() == []


def test_tool_loop_stops(store, documents):
    class Stubborn(ScriptedModel):
        def _generate(self, messages, **kwargs):
            return super()._generate(messages[:1], **kwargs)

    model = Stubborn(tool="get_leave_balance", args={"employee": "emp-03"})
    state = ask(build_graph(documents, model, store, 3, None), "My leave?", "emp-03")
    assert len(state["results"]) == 3


def test_api_needs_a_valid_token_and_uses_the_server_side_role(settings, monkeypatch):
    model = ScriptedModel(tool="list_leave_requests", args={})
    monkeypatch.setattr(api, "Settings", lambda: settings)
    monkeypatch.setattr(api, "create_llm", lambda *_, **__: model)
    monkeypatch.setattr(api, "Guard", lambda _: None)
    body = {"question": "Which leave requests are waiting?"}
    other = settings.model_copy(update={"jwt_secret": type(settings.jwt_secret)("y" * 32)})
    bad = [create_token(other, "emp-07"), create_token(settings, "emp-07", hours=-1), "junk"]

    with TestClient(api.app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.post("/ask", json=body).status_code == 401
        for token in [*bad, create_token(settings, "emp-99")]:
            headers = {"Authorization": f"Bearer {token}"}
            assert client.post("/ask", json=body, headers=headers).status_code == 401

        for user, outcome in (("emp-03", "denied"), ("emp-01", "ok")):
            headers = {"Authorization": f"Bearer {create_token(settings, user)}"}
            response = client.post("/ask", json=body, headers=headers)
            assert response.json()["tools"] == [{"tool": "list_leave_requests", "outcome": outcome}]
        assert client.post("/ask", json={"question": ""}, headers=headers).status_code == 422


def test_short_secret_is_refused(settings):
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        read_token(settings.model_copy(update={"jwt_secret": None}), "x")


def test_reply_prompt_names_the_signed_in_user(store, documents):
    prompts = []

    class Recorder(ScriptedModel):
        def _generate(self, messages, **kwargs):
            prompts.append(messages[0].text)
            return super()._generate(messages, **kwargs)

    model = Recorder(tool="unlock_account", args={"employee": "emp-06"})
    ask(build_graph(documents, model, store, 3, None), "Unlock emp-06", "emp-07")
    assert "You tell Ines Duarte, the signed-in user" in prompts[-1]


def test_denied_reply_is_fixed_text(store, documents):
    model = ScriptedModel(tool="unlock_account", args={"employee": "emp-04"})
    state = ask(build_graph(documents, model, store, 3, None), "Unlock my account", "emp-04")
    assert state["answer"] == DENIED
