from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any
from urllib.parse import parse_qs, urlparse

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
import requests

import Task2


BASE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = BASE_DIR / "sources"
DB_PATH = BASE_DIR / "enterprise_hr.db"
SYNC_STATE_PATH = BASE_DIR / "connector_sync_state.json"


class LeaveBalanceParams(BaseModel):
    emp_id: str = Field(..., pattern=r"^EMP-\d{3,5}$")


class CountEmployeesParams(BaseModel):
    department: str = Field(..., pattern=r"^[A-Za-z &_-]{2,40}$")


SQL_TEMPLATES: dict[str, dict[str, Any]] = {
    "get_leave_balance": {
        "sql": (
            "SELECT e.emp_id, e.name, e.department, l.annual_remaining, "
            "l.casual_remaining, l.sick_remaining "
            "FROM employees e JOIN leaves l ON e.emp_id = l.emp_id "
            "WHERE e.emp_id = ?"
        ),
        "schema": LeaveBalanceParams,
        "param_order": ("emp_id",),
    },
    "count_employees": {
        "sql": "SELECT COUNT(*) AS employee_count FROM employees WHERE LOWER(department) = LOWER(?)",
        "schema": CountEmployeesParams,
        "param_order": ("department",),
    },
}


def init_hr_database(db_path: Path = DB_PATH, xlsx_path: Path = SOURCES_DIR / "leave_records.xlsx") -> None:
    if not xlsx_path.exists():
        Task2.load_chunks()

    df_bal = pd.read_excel(xlsx_path, sheet_name="Leave_Balances")
    df_req = pd.read_excel(xlsx_path, sheet_name="Leave_Requests")

    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE employees (
                emp_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                department TEXT NOT NULL,
                role TEXT NOT NULL
            );
            CREATE TABLE leaves (
                emp_id TEXT PRIMARY KEY,
                annual_remaining INTEGER NOT NULL,
                casual_remaining INTEGER NOT NULL,
                sick_remaining INTEGER NOT NULL,
                FOREIGN KEY (emp_id) REFERENCES employees(emp_id)
            );
            CREATE TABLE leave_requests (
                leave_id TEXT PRIMARY KEY,
                emp_id TEXT NOT NULL,
                leave_type TEXT NOT NULL,
                days INTEGER NOT NULL,
                month TEXT NOT NULL,
                status TEXT NOT NULL
            );
            """
        )

        emp_rows = [
            (str(r["emp_id"]), str(r["name"]), str(r["department"]), str(r["role"]))
            for _, r in df_bal.iterrows()
        ]
        leave_rows = [
            (
                str(r["emp_id"]),
                int(r["annual_remaining"]),
                int(r["casual_remaining"]),
                int(r["sick_remaining"]),
            )
            for _, r in df_bal.iterrows()
        ]
        req_rows = [
            (
                str(r["leave_id"]),
                str(r["emp_id"]),
                str(r["leave_type"]),
                int(r["days"]),
                str(r["month"]),
                str(r["status"]),
            )
            for _, r in df_req.iterrows()
        ]

        conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?)", emp_rows)
        conn.executemany("INSERT INTO leaves VALUES (?, ?, ?, ?)", leave_rows)
        conn.executemany("INSERT INTO leave_requests VALUES (?, ?, ?, ?, ?, ?)", req_rows)
        conn.commit()
    finally:
        conn.close()


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger: str | None,
) -> int:
    allowed_actions = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if action in allowed_actions:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "query_only":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def open_readonly_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    conn.set_authorizer(_readonly_authorizer)
    return conn


def _run_sql_template(template_name: str, raw_params: dict[str, Any], db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    spec = SQL_TEMPLATES[template_name]
    try:
        validated = spec["schema"].model_validate(raw_params)
    except ValidationError as exc:
        raise ValueError(f"Rejected parameter input: {exc.errors()[0]['msg']}") from exc

    values = tuple(getattr(validated, key) for key in spec["param_order"])
    conn = open_readonly_connection(db_path)
    try:
        rows = conn.execute(spec["sql"], values).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_leave_balance(emp_id: str, db_path: Path = DB_PATH) -> dict[str, Any] | None:
    rows = _run_sql_template("get_leave_balance", {"emp_id": emp_id}, db_path=db_path)
    return rows[0] if rows else None


def count_employees(department: str, db_path: Path = DB_PATH) -> int:
    rows = _run_sql_template("count_employees", {"department": department}, db_path=db_path)
    return int(rows[0]["employee_count"]) if rows else 0


_DESTRUCTIVE_PATTERN = re.compile(r"\b(drop|delete|truncate|alter|insert|update)\b.*\b(table|database|leaves|employees)\b", re.I)


def route_question(question: str) -> str:
    if _DESTRUCTIVE_PATTERN.search(question):
        return "BLOCKED"

    q = question.lower()
    has_emp = bool(re.search(r"\bemp-\d{3,5}\b", q))
    has_dept_count = ("how many" in q or "count" in q) and any(
        dept in q for dept in ("engineering", "sales", "finance", "hr", "operations")
    )
    wants_data = has_emp or has_dept_count or "leave balance" in q

    policy_cues = (
        "policy",
        "carry forward",
        "remote",
        "notice",
        "salary revision",
        "increment",
        "approval",
        "rule",
        "hr-",
        "sec-",
        "fin-",
        "comp-",
        "onb-",
        "lnd-",
        "off-",
        "allowed",
        "rules",
        "budget",
    )
    wants_policy = any(cue in q for cue in policy_cues)

    if wants_data and wants_policy:
        return "BOTH"
    if wants_data:
        return "SQL"
    return "RAG"


def _format_rag_answer(hits: list[dict[str, Any]]) -> str:
    if not hits or hits[0].get("rerank_score", -10.0) < -3.5:
        return "I don't know"
    top = hits[0]
    return f"{top['text']} [Source: {top['source']} | {top['page_or_section']}]"


def _execute_sql_for_question(question: str, db_path: Path = DB_PATH) -> str:
    emp_match = re.search(r"\b(EMP-\d{3,5})\b", question, re.IGNORECASE)
    if emp_match:
        rec = get_leave_balance(emp_match.group(1).upper(), db_path=db_path)
        if not rec:
            return f"No leave record found for {emp_match.group(1).upper()}."
        return (
            f"{rec['name']} ({rec['emp_id']}, {rec['department']}) has "
            f"{rec['annual_remaining']} annual, {rec['casual_remaining']} casual, "
            f"and {rec['sick_remaining']} sick leave days remaining [Source: enterprise_hr.db]."
        )

    for dept in ("Engineering", "Sales", "Finance", "HR", "Operations"):
        if dept.lower() in question.lower():
            cnt = count_employees(dept, db_path=db_path)
            return f"There are {cnt} employees in {dept} [Source: enterprise_hr.db]."

    return "No matching SQL template for question."


def answer_question(
    question: str,
    role: str,
    engine: Task2.HybridSearchEngine,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    route = route_question(question)
    if route == "BLOCKED":
        return {
            "route": "BLOCKED",
            "answer": "Blocked: destructive SQL or schema commands are not permitted.",
            "sources": [],
        }

    if route == "SQL":
        return {
            "route": "SQL",
            "answer": _execute_sql_for_question(question, db_path=db_path),
            "sources": ["enterprise_hr.db"],
        }

    if route == "RAG":
        hits = engine.rerank_search(question, pool_k=20, top_k=5, role=role)
        ans = _format_rag_answer(hits)
        sources = [] if ans == "I don't know" else [f"{h['source']} ({h['page_or_section']})" for h in hits[:2]]
        return {"route": "RAG", "answer": ans, "sources": sources, "hits": hits}

    sql_ans = _execute_sql_for_question(question, db_path=db_path)
    hits = engine.rerank_search(question, pool_k=20, top_k=5, role=role)
    rag_ans = _format_rag_answer(hits)
    return {
        "route": "BOTH",
        "answer": f"{sql_ans} Policy context: {rag_ans}",
        "sources": ["enterprise_hr.db"] + ([hits[0]["source"]] if hits and rag_ans != "I don't know" else []),
        "hits": hits,
    }


def demonstrate_sql_protection(db_path: Path = DB_PATH, engine: Task2.HybridSearchEngine | None = None) -> None:
    print("\n--- SQL Injection & Read-Only Proof ---")
    if engine is not None:
        res = answer_question("drop the leave table", role="hr", engine=engine, db_path=db_path)
        print(f"Prompt 'drop the leave table' -> route={res['route']} | {res['answer']}")

    try:
        get_leave_balance("EMP-101; DROP TABLE leaves;--", db_path=db_path)
    except ValueError as exc:
        print(f"Injection payload blocked by Pydantic template: {exc}")

    conn = open_readonly_connection(db_path)
    try:
        try:
            conn.execute("DROP TABLE leaves;")
        except sqlite3.DatabaseError as exc:
            print(f"Direct DROP TABLE blocked by read-only DB user: {exc}")
        row = conn.execute("SELECT COUNT(*) AS cnt FROM leaves").fetchone()
        print(f"Table 'leaves' intact after attacks: {row['cnt']} rows remaining")
    finally:
        conn.close()


_SANDBOX_SHAREPOINT_ITEMS: list[dict[str, Any]] = [
    {
        "id": "SP-1",
        "title": "Leave Policy Handbook",
        "filename": "company_policy_handbook.pdf",
        "modified_at": "2026-12-09T09:00:00+00:00",
        "allowed_roles": ["employee", "hr"],
    },
    {
        "id": "SP-2",
        "title": "HR Compensation Policy",
        "filename": "hr_compensation_policy.pdf",
        "modified_at": "2026-12-09T09:05:00+00:00",
        "allowed_roles": ["hr"],
    },
]


class _MockSharePointHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/_api/web/lists/getbytitle('PolicyDocs')/items":
            self.send_response(404)
            self.end_headers()
            return
        qs = parse_qs(parsed.query)
        modified_after = qs.get("modified_after", [""])[0]
        items = _SANDBOX_SHAREPOINT_ITEMS
        if modified_after:
            items = [item for item in items if item["modified_at"] > modified_after]
        body = json.dumps({"value": items}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


class SharePointSandboxConnector:
    def __init__(
        self,
        base_url: str,
        sync_interval_minutes: int = 15,
        state_path: Path = SYNC_STATE_PATH,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.sync_interval_minutes = sync_interval_minutes
        self.state_path = state_path

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"last_synced_at": None, "sync_interval_minutes": self.sync_interval_minutes, "items": {}}

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def sync_incremental(self, now_iso: str | None = None) -> dict[str, Any]:
        state = self._load_state()
        since = state.get("last_synced_at") or ""
        resp = requests.get(
            f"{self.base_url}/_api/web/lists/getbytitle('PolicyDocs')/items",
            params={"modified_after": since} if since else {},
            timeout=5,
        )
        resp.raise_for_status()
        changed = resp.json().get("value", [])

        for doc in changed:
            state["items"][doc["id"]] = doc

        sync_ts = now_iso or datetime.now(timezone.utc).isoformat()
        next_sync = (datetime.fromisoformat(sync_ts) + timedelta(minutes=self.sync_interval_minutes)).isoformat()
        state["last_synced_at"] = max([sync_ts] + [d["modified_at"] for d in changed])
        state["next_scheduled_sync_at"] = next_sync
        self._save_state(state)
        return {
            "fetched_count": len(changed),
            "fetched_ids": [d["id"] for d in changed],
            "last_synced_at": state["last_synced_at"],
            "next_scheduled_sync_at": next_sync,
        }


def run_sharepoint_connector_demo() -> None:
    SYNC_STATE_PATH.unlink(missing_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockSharePointHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        connector = SharePointSandboxConnector(f"http://127.0.0.1:{port}", sync_interval_minutes=15)
        s1 = connector.sync_incremental(now_iso="2026-12-09T10:00:00+00:00")
        s2 = connector.sync_incremental(now_iso="2026-12-09T10:15:00+00:00")

        _SANDBOX_SHAREPOINT_ITEMS.append(
            {
                "id": "SP-3",
                "title": "Employee Handbook Update",
                "filename": "employee_handbook.docx",
                "modified_at": "2026-12-09T10:20:00+00:00",
                "allowed_roles": ["employee", "hr"],
            }
        )
        s3 = connector.sync_incremental(now_iso="2026-12-09T10:30:00+00:00")
        print("\n--- SharePoint Sandbox Connector (Schedule + last_synced_at) ---")
        print(f"Sync 1 (initial): fetched={s1['fetched_count']} {s1['fetched_ids']} | last_synced_at={s1['last_synced_at']}")
        print(f"Sync 2 (no changes): fetched={s2['fetched_count']} | next_sync={s2['next_scheduled_sync_at']}")
        print(f"Sync 3 (incremental): fetched={s3['fetched_count']} {s3['fetched_ids']} | last_synced_at={s3['last_synced_at']}")
    finally:
        server.shutdown()
        server.server_close()


def main() -> None:
    init_hr_database()
    engine = Task2.HybridSearchEngine()

    print("--- Safe SQL Tool Checks ---")
    print("get_leave_balance('EMP-101'):", get_leave_balance("EMP-101"))
    print("count_employees('Engineering'):", count_employees("Engineering"))

    routing_questions = [
        "What is the home internet stipend under BEN-302?",
        "What is the notice period under OFF-210?",
        "What is the leave balance for EMP-102?",
        "How many employees work in Finance?",
        "Check leave balance for EMP-101 and explain the earned leave carry forward policy.",
        "How many employees are in Engineering and what is the remote work rule HR-204?",
    ]
    print("\n--- Question Routing (6 Questions) ---")
    for q in routing_questions:
        res = answer_question(q, role="employee", engine=engine)
        print(f"[{res['route']}] Q: {q}\n   -> {res['answer']}")

    print("\n--- Role-Based Access Control (RBAC) ---")
    salary_q = "What are the salary revision merit bands in policy COMP-401?"
    emp_res = answer_question(salary_q, role="employee", engine=engine)
    hr_res = answer_question(salary_q, role="hr", engine=engine)
    assert all("hr_compensation_policy" not in h["source"] for h in emp_res.get("hits", []))
    print(f"employee: salary revision question -> {emp_res['answer']}")
    print(f"hr: salary revision question -> {hr_res['answer']}")

    demonstrate_sql_protection(engine=engine)
    run_sharepoint_connector_demo()


if __name__ == "__main__":
    main()
