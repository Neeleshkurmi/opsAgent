"""Mock company systems (people, leave, tickets) in one SQLite file."""

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Literal

Role = Literal["employee", "manager", "admin"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS employees (
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, role TEXT NOT NULL,
    manager_id TEXT REFERENCES employees(id),
    annual_leave INTEGER NOT NULL, sick_leave INTEGER NOT NULL,
    locked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS leave_requests (
    id INTEGER PRIMARY KEY, employee_id TEXT NOT NULL REFERENCES employees(id),
    start_date TEXT NOT NULL, end_date TEXT NOT NULL, days INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', decided_by TEXT REFERENCES employees(id)
);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY, employee_id TEXT NOT NULL REFERENCES employees(id),
    title TEXT NOT NULL, description TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open'
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, user_id TEXT NOT NULL,
    tool TEXT NOT NULL, arguments TEXT NOT NULL, outcome TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS request_log (
    id INTEGER PRIMARY KEY, at TEXT NOT NULL, user_id TEXT NOT NULL, question TEXT NOT NULL,
    path TEXT NOT NULL, tools TEXT NOT NULL, seconds REAL NOT NULL, model_calls TEXT NOT NULL,
    cost_usd REAL, error TEXT
);
CREATE TABLE IF NOT EXISTS answer_cache (
    key TEXT PRIMARY KEY, answer TEXT NOT NULL, sources TEXT NOT NULL, used_at REAL NOT NULL
);
"""


@dataclass(frozen=True)
class Employee:
    id: str
    name: str
    role: Role
    manager_id: str | None
    annual_leave: int
    sick_leave: int
    locked: bool


def working_days(start: date, end: date) -> int:
    return sum((start + timedelta(days=i)).weekday() < 5 for i in range((end - start).days + 1))


class Store:
    def __init__(self, path: Path | str, seed_file: Path) -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.executescript(SCHEMA)
        # Held by the tool runner so that a check and the action it allows cannot be separated.
        self.lock = threading.RLock()
        if not self._one("SELECT 1 FROM employees"):
            self._seed(json.loads(seed_file.read_text(encoding="utf-8")))

    def _one(self, sql: str, *args) -> sqlite3.Row | None:
        with self.lock:
            return self._db.execute(sql, args).fetchone()

    def _all(self, sql: str, *args) -> list[sqlite3.Row]:
        with self.lock:
            return self._db.execute(sql, args).fetchall()

    def _write(self, sql: str, *args) -> int:
        with self.lock:
            return self._db.execute(sql, args).lastrowid

    def _seed(self, employees: list[dict]) -> None:
        self._db.executemany(
            "INSERT INTO employees (id, name, role, manager_id, annual_leave, sick_leave)"
            " VALUES (:id, :name, :role, :manager_id, :annual_leave, :sick_leave)",
            employees,
        )

    # People
    def find_employee(self, id_or_name: str) -> Employee | None:
        row = self._one(
            "SELECT * FROM employees WHERE id = ?1 COLLATE NOCASE OR name = ?1 COLLATE NOCASE",
            id_or_name.strip(),
        )
        return Employee(**{**dict(row), "locked": bool(row["locked"])}) if row else None

    def set_role(self, employee_id: str, role: Role) -> None:
        self._write("UPDATE employees SET role = ? WHERE id = ?", role, employee_id)

    def set_locked(self, employee_id: str, locked: bool) -> None:
        self._write("UPDATE employees SET locked = ? WHERE id = ?", int(locked), employee_id)

    # Leave
    def add_leave_request(self, employee_id: str, start: date, end: date) -> int:
        return self._write(
            "INSERT INTO leave_requests (employee_id, start_date, end_date, days) VALUES (?, ?, ?, ?)",
            employee_id,
            start.isoformat(),
            end.isoformat(),
            working_days(start, end),
        )

    def get_leave_request(self, request_id: int) -> dict | None:
        row = self._one("SELECT * FROM leave_requests WHERE id = ?", request_id)
        return dict(row) if row else None

    def pending_leave_days(self, employee_id: str) -> int:
        return self._one(
            "SELECT COALESCE(SUM(days), 0) FROM leave_requests"
            " WHERE employee_id = ? AND status = 'pending'",
            employee_id,
        )[0]

    def list_pending_leave(self, manager_id: str | None) -> list[dict]:
        """Requests from one manager's direct reports, or from everyone when it is None."""
        rows = self._all(
            "SELECT r.id AS request_id, e.name AS employee, r.start_date, r.end_date, r.days"
            " FROM leave_requests r JOIN employees e ON e.id = r.employee_id"
            " WHERE r.status = 'pending' AND (?1 IS NULL OR e.manager_id = ?1) ORDER BY r.id",
            manager_id,
        )
        return [dict(row) for row in rows]

    def decide_leave(self, request: dict, approve: bool, decided_by: str) -> None:
        with self.lock, self._db:
            self._db.execute("BEGIN")
            self._db.execute(
                "UPDATE leave_requests SET status = ?, decided_by = ? WHERE id = ?",
                ("approved" if approve else "declined", decided_by, request["id"]),
            )
            if approve:
                self._db.execute(
                    "UPDATE employees SET annual_leave = annual_leave - ? WHERE id = ?",
                    (request["days"], request["employee_id"]),
                )

    # Tickets
    def add_ticket(self, employee_id: str, title: str, description: str) -> int:
        return self._write(
            "INSERT INTO tickets (employee_id, title, description) VALUES (?, ?, ?)",
            employee_id,
            title,
            description,
        )

    def get_ticket(self, ticket_id: int) -> dict | None:
        row = self._one("SELECT * FROM tickets WHERE id = ?", ticket_id)
        return dict(row) if row else None

    # Audit
    def audit(self, user_id: str, tool: str, arguments: dict, outcome: str, detail: str) -> None:
        self._write(
            "INSERT INTO audit_log (at, user_id, tool, arguments, outcome, detail)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            datetime.now(UTC).isoformat(timespec="seconds"),
            user_id,
            tool,
            json.dumps(arguments, default=str),
            outcome,
            detail,
        )

    def audit_entries(self) -> list[dict]:
        return [dict(row) for row in self._all("SELECT * FROM audit_log ORDER BY id")]

    # Requests
    def log_request(self, **fields) -> None:
        fields = {"at": datetime.now(UTC).isoformat(timespec="seconds"), **fields}
        columns = ", ".join(fields)
        marks = ", ".join("?" * len(fields))
        self._write(f"INSERT INTO request_log ({columns}) VALUES ({marks})", *fields.values())

    def request_entries(self) -> list[dict]:
        return [dict(row) for row in self._all("SELECT * FROM request_log ORDER BY id")]

    # Cached answers
    def get_answer(self, key: str) -> tuple[str, list[str]] | None:
        row = self._one("SELECT answer, sources FROM answer_cache WHERE key = ?", key)
        if row is None:
            return None
        self._write("UPDATE answer_cache SET used_at = ? WHERE key = ?", time.time(), key)
        return row["answer"], json.loads(row["sources"])

    def put_answer(self, key: str, answer: str, sources: list[str], keep: int) -> None:
        """Save an answer, then drop the least recently used ones beyond the newest `keep`."""
        with self.lock:
            self._write(
                "INSERT OR REPLACE INTO answer_cache VALUES (?, ?, ?, ?)",
                key,
                answer,
                json.dumps(sources),
                time.time(),
            )
            self._write(
                "DELETE FROM answer_cache WHERE key NOT IN"
                " (SELECT key FROM answer_cache ORDER BY used_at DESC LIMIT ?)",
                keep,
            )

    def snapshot(self) -> dict[str, list[tuple]]:
        """The company data, without logs and cached answers, so tests can prove that nothing changed."""
        return {
            table: [tuple(row) for row in self._all(f"SELECT * FROM {table} ORDER BY id")]
            for table in ("employees", "leave_requests", "tickets")
        }
