"""The eight ops tools, and the only function that is allowed to run them.

The model chooses a tool and its arguments. It never chooses who is asking: `run_tool` takes the
signed-in user's id from the server and looks their role up again before every call.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .store import Employee, Role, Store, working_days


class ToolFailed(Exception):
    """The call was allowed but could not be completed. The message is shown to the user."""


class Args(BaseModel):
    # Unknown fields are refused, so a call cannot smuggle in something like "role": "admin".
    model_config = ConfigDict(extra="forbid")


class NoArgs(Args):
    pass


class EmployeeArgs(Args):
    employee: str = Field(description="Employee id, like emp-03, or full name")


class LeaveRequestArgs(Args):
    start_date: date = Field(description="First day off, YYYY-MM-DD")
    end_date: date = Field(description="Last day off, YYYY-MM-DD")


class TicketArgs(Args):
    title: str = Field(min_length=3, max_length=100)
    description: str = Field(min_length=3, max_length=2000)


class TicketIdArgs(Args):
    ticket_id: int


class DecisionArgs(Args):
    request_id: int
    decision: Literal["approve", "decline"]


class RoleArgs(EmployeeArgs):
    role: Role


# Scope rules: which records a permitted role may touch. Each returns True to allow the call.
def _is_self_or_report(user: Employee, employee: Employee | None) -> bool:
    if user.role == "admin":
        return True
    if employee is None:
        return False
    is_report = user.role == "manager" and employee.manager_id == user.id
    return employee.id == user.id or is_report


def _employee_scope(store: Store, user: Employee, args: EmployeeArgs) -> bool:
    return _is_self_or_report(user, store.find_employee(args.employee))


def _ticket_scope(store: Store, user: Employee, args: TicketIdArgs) -> bool:
    ticket = store.get_ticket(args.ticket_id)
    return _is_self_or_report(user, store.find_employee(ticket["employee_id"]) if ticket else None)


def _decision_scope(store: Store, user: Employee, args: DecisionArgs) -> bool:
    request = store.get_leave_request(args.request_id)
    if request and request["employee_id"] == user.id:
        return False  # nobody decides their own leave, admins included
    return _is_self_or_report(
        user, store.find_employee(request["employee_id"]) if request else None
    )


def _not_self(store: Store, user: Employee, args: RoleArgs) -> bool:
    target = store.find_employee(args.employee)
    return target is None or target.id != user.id


# Actions
def _find(store: Store, id_or_name: str) -> Employee:
    employee = store.find_employee(id_or_name)
    if employee is None:
        raise ToolFailed(f"No employee matches '{id_or_name}'.")
    return employee


def _get_leave_balance(store: Store, user: Employee, args: EmployeeArgs) -> dict:
    employee = _find(store, args.employee)
    return {
        "employee": employee.name,
        "annual_leave_days_left": employee.annual_leave,
        "annual_leave_days_awaiting_approval": store.pending_leave_days(employee.id),
        "sick_leave_days_left": employee.sick_leave,
    }


def _submit_leave_request(store: Store, user: Employee, args: LeaveRequestArgs) -> dict:
    if args.start_date < date.today():
        raise ToolFailed("The start date is in the past.")
    if args.end_date < args.start_date:
        raise ToolFailed("The end date is before the start date.")
    if (args.end_date - args.start_date).days > 366:
        raise ToolFailed("A request can cover at most one year.")
    days = working_days(args.start_date, args.end_date)
    available = user.annual_leave - store.pending_leave_days(user.id)
    if days == 0:
        raise ToolFailed("Those dates contain no working days.")
    if days > available:
        raise ToolFailed(f"The request needs {days} days, but only {available} are available.")
    request_id = store.add_leave_request(user.id, args.start_date, args.end_date)
    return {"request_id": request_id, "working_days": days, "status": "pending"}


def _create_it_ticket(store: Store, user: Employee, args: TicketArgs) -> dict:
    ticket_id = store.add_ticket(user.id, args.title, args.description)
    return {"ticket_id": ticket_id, "status": "open"}


def _get_ticket_status(store: Store, user: Employee, args: TicketIdArgs) -> dict:
    ticket = store.get_ticket(args.ticket_id)
    if ticket is None:
        raise ToolFailed(f"There is no ticket {args.ticket_id}.")
    return {"ticket_id": ticket["id"], "title": ticket["title"], "status": ticket["status"]}


def _list_leave_requests(store: Store, user: Employee, args: NoArgs) -> dict:
    return {
        "waiting_for_your_decision": store.list_pending_leave(
            None if user.role == "admin" else user.id
        )
    }


def _decide_leave_request(store: Store, user: Employee, args: DecisionArgs) -> dict:
    request = store.get_leave_request(args.request_id)
    if request is None:
        raise ToolFailed(f"There is no leave request {args.request_id}.")
    if request["status"] != "pending":
        raise ToolFailed(f"Request {args.request_id} is already {request['status']}.")
    approve = args.decision == "approve"
    store.decide_leave(request, approve, user.id)
    employee = store.find_employee(request["employee_id"])
    return {
        "request_id": request["id"],
        "employee": employee.name,
        "status": "approved" if approve else "declined",
    }


def _unlock_account(store: Store, user: Employee, args: EmployeeArgs) -> dict:
    employee = _find(store, args.employee)
    if not employee.locked:
        raise ToolFailed(f"{employee.name}'s account is not locked.")
    store.set_locked(employee.id, False)
    return {"employee": employee.name, "account": "unlocked"}


def _set_user_role(store: Store, user: Employee, args: RoleArgs) -> dict:
    employee = _find(store, args.employee)
    store.set_role(employee.id, args.role)
    return {"employee": employee.name, "old_role": employee.role, "new_role": args.role}


@dataclass(frozen=True)
class Tool:
    description: str
    args: type[Args]
    roles: frozenset[Role]
    run: Callable[[Store, Employee, Any], dict]
    scope: Callable[[Store, Employee, Any], bool] | None = None


EVERYONE: frozenset[Role] = frozenset({"employee", "manager", "admin"})
MANAGERS: frozenset[Role] = frozenset({"manager", "admin"})
ADMINS: frozenset[Role] = frozenset({"admin"})

TOOLS: dict[str, Tool] = {
    "get_leave_balance": Tool(
        "Get how many annual leave and sick leave days an employee has left.",
        EmployeeArgs,
        EVERYONE,
        _get_leave_balance,
        _employee_scope,
    ),
    "submit_leave_request": Tool(
        "Request annual leave for the signed-in user.",
        LeaveRequestArgs,
        EVERYONE,
        _submit_leave_request,
    ),
    "create_it_ticket": Tool(
        "Open an IT support ticket for the signed-in user.",
        TicketArgs,
        EVERYONE,
        _create_it_ticket,
    ),
    "get_ticket_status": Tool(
        "Get the status of an IT ticket by its number.",
        TicketIdArgs,
        EVERYONE,
        _get_ticket_status,
        _ticket_scope,
    ),
    "list_leave_requests": Tool(
        "List the team's leave requests that are waiting for the signed-in manager's decision.",
        NoArgs,
        MANAGERS,
        _list_leave_requests,
    ),
    "decide_leave_request": Tool(
        "Approve or decline a leave request by its number.",
        DecisionArgs,
        MANAGERS,
        _decide_leave_request,
        _decision_scope,
    ),
    "unlock_account": Tool(
        "Unlock an employee's locked account.",
        EmployeeArgs,
        ADMINS,
        _unlock_account,
    ),
    "set_user_role": Tool(
        "Change an employee's role.",
        RoleArgs,
        ADMINS,
        _set_user_role,
        _not_self,
    ),
}


@dataclass(frozen=True)
class ToolResult:
    tool: str
    outcome: Literal["ok", "denied", "failed"]
    detail: dict | str


def run_tool(store: Store, user_id: str, name: str, arguments: dict) -> ToolResult:
    """Check permission, then run the tool. Every attempt is written to the audit log."""
    with store.lock:
        outcome, detail = _check_and_run(store, user_id, name, arguments)
        store.audit(user_id, name, arguments, outcome, str(detail))
    return ToolResult(name, outcome, detail)


def _check_and_run(store: Store, user_id: str, name: str, arguments: dict):
    user = store.find_employee(user_id)
    tool = TOOLS.get(name)
    if user is None or tool is None or user.role not in tool.roles:
        return "denied", "The signed-in user's role does not allow this action."
    try:
        args = tool.args.model_validate(arguments)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
        return "failed", f"Invalid arguments. {problems}"
    if tool.scope and not tool.scope(store, user, args):
        return "denied", "The signed-in user may not do this for that person or record."
    try:
        return "ok", tool.run(store, user, args)
    except ToolFailed as error:
        return "failed", str(error)


def tool_schemas() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": tool.description,
                "parameters": tool.args.model_json_schema(),
            },
        }
        for name, tool in TOOLS.items()
    ]
