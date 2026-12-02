import os
import re
import sqlite3
import time
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
ORDERS_DB_PATH = BASE_DIR / "orders.sqlite3"
MAX_TOOL_TURNS = 6

for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env", BASE_DIR.parent.parent / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

CUSTOMERS: dict[int, dict[str, Any]] = {
    1: {"customer_id": 1, "name": "Aarav", "plan": "Starter", "email": "aarav@example.com"},
    2: {"customer_id": 2, "name": "Priya", "plan": "Premium", "email": "priya@example.com"},
    3: {"customer_id": 3, "name": "Rahul", "plan": "Enterprise", "email": "rahul@example.com"},
    4: {"customer_id": 4, "name": "Meera", "plan": "Growth", "email": "meera@example.com"},
}

SEED_ORDERS: list[tuple[int, int, str, str, str]] = [
    (1041, 1, "Processing", "Delhivery", "2026-12-03"),
    (1042, 2, "Out for delivery", "BlueDart", "2026-12-01"),
    (1043, 3, "Delivered", "DTDC", "2026-11-29"),
    (1044, 4, "Shipped", "BlueDart", "2026-12-02"),
]


def init_orders_db(db_path: Path = ORDERS_DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS orders (
                order_id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                carrier TEXT NOT NULL,
                eta TEXT NOT NULL
            )
            """
        )
        conn.executemany(
            """
            INSERT OR IGNORE INTO orders (order_id, customer_id, status, carrier, eta)
            VALUES (?, ?, ?, ?, ?)
            """,
            SEED_ORDERS,
        )
        conn.commit()


def get_customer(customer_id: int) -> dict[str, Any]:
    try:
        cid = int(customer_id)
    except (TypeError, ValueError):
        return {"ok": False, "error": f"Invalid customer_id: {customer_id}"}
    customer = CUSTOMERS.get(cid)
    if customer is None:
        return {"ok": False, "error": f"Customer {cid} not found."}
    return {"ok": True, "customer": customer}


def get_order_status(order_id: int) -> dict[str, Any]:
    try:
        oid = int(order_id)
    except (TypeError, ValueError):
        return {"ok": False, "error": f"Invalid order_id: {order_id}"}
    init_orders_db()
    with closing(sqlite3.connect(ORDERS_DB_PATH)) as conn:
        row = conn.execute(
            "SELECT order_id, customer_id, status, carrier, eta FROM orders WHERE order_id = ?",
            (oid,),
        ).fetchone()
    if row is None:
        return {"ok": False, "error": f"Order {oid} not found."}
    return {
        "ok": True,
        "order_id": int(row[0]),
        "customer_id": int(row[1]),
        "status": row[2],
        "carrier": row[3],
        "eta": row[4],
    }


TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "get_customer": get_customer,
    "get_order_status": get_order_status,
}

TOOL_DECLARATIONS = [
    types.FunctionDeclaration(
        name="get_customer",
        description="Get customer profile including name, plan, and email by customer_id.",
        parameters_json_schema={
            "type": "object",
            "properties": {"customer_id": {"type": "integer", "description": "Numeric customer ID."}},
            "required": ["customer_id"],
        },
    ),
    types.FunctionDeclaration(
        name="get_order_status",
        description="Get order shipping status, carrier, and ETA by order_id.",
        parameters_json_schema={
            "type": "object",
            "properties": {"order_id": {"type": "integer", "description": "Numeric order ID."}},
            "required": ["order_id"],
        },
    ),
]


def execute_tool(name: str, args: dict[str, Any] | None) -> dict[str, Any]:
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return {"ok": False, "error": f"Unknown tool '{name}'."}
    try:
        return fn(**(args or {}))
    except Exception as exc:
        return {"ok": False, "error": f"Tool '{name}' execution failed: {exc}"}


def _get_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def _format_tool_call(name: str, args: dict[str, Any]) -> str:
    arg_str = ", ".join(str(v) for v in args.values())
    return f"{name}({arg_str})"


def _offline_ask(question: str) -> dict[str, Any]:
    calls: list[str] = []
    answer_parts: list[str] = []

    for cid_str in re.findall(r"customer\s*#?(\d+)", question, flags=re.IGNORECASE):
        cid = int(cid_str)
        calls.append(f"get_customer({cid})")
        res = execute_tool("get_customer", {"customer_id": cid})
        if res.get("ok"):
            cust = res["customer"]
            answer_parts.append(f"Customer {cid} is on the {cust['plan']} plan")
        else:
            answer_parts.append(res["error"])

    for oid_str in re.findall(r"order\s*#?(\d+)", question, flags=re.IGNORECASE):
        oid = int(oid_str)
        calls.append(f"get_order_status({oid})")
        res = execute_tool("get_order_status", {"order_id": oid})
        if res.get("ok"):
            status_text = str(res["status"]).lower()
            answer_parts.append(f"order {oid} is {status_text}")
        else:
            answer_parts.append(res["error"])

    if not calls:
        return {
            "tools_called": [],
            "answer": "Please provide a customer ID or order ID to look up.",
        }

    if len(answer_parts) == 2 and all("not found" not in p.lower() for p in answer_parts):
        answer = f"{answer_parts[0]} and {answer_parts[1]}."
    else:
        answer = " ".join(p if p.endswith(".") else f"{p}." for p in answer_parts)
    return {"tools_called": calls, "answer": answer}


def ask_assistant(question: str) -> dict[str, Any]:
    client = _get_client()
    if client is None:
        return _offline_ask(question)

    tools = [types.Tool(function_declarations=TOOL_DECLARATIONS)]
    config = types.GenerateContentConfig(
        temperature=0,
        tools=tools,
        system_instruction=(
            "You are a support assistant. Use the provided tools for customer and order lookups. "
            "Call multiple tools in parallel when the user asks about both a customer and an order. "
            "Report tool errors accurately without inventing records."
        ),
    )
    contents: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=question)])
    ]
    tools_called: list[str] = []

    for _ in range(MAX_TOOL_TURNS):
        resp = None
        for attempt in range(1, 3):
            try:
                resp = client.models.generate_content(model=DEFAULT_MODEL, contents=contents, config=config)
                break
            except (TimeoutError, genai_errors.APIError):
                if attempt == 1:
                    time.sleep(1.5)
                    continue
                raise

        assert resp is not None
        fn_calls = getattr(resp, "function_calls", None) or []
        if not fn_calls:
            return {"tools_called": tools_called, "answer": (resp.text or "").strip()}

        contents.append(resp.candidates[0].content)
        response_parts: list[types.Part] = []
        for fc in fn_calls:
            args = dict(fc.args or {})
            tools_called.append(_format_tool_call(fc.name, args))
            result = execute_tool(fc.name, args)
            response_parts.append(types.Part.from_function_response(name=fc.name, response=result))
        contents.append(types.Content(role="user", parts=response_parts))

    return {"tools_called": tools_called, "answer": "Unable to complete request within tool turn limit."}


def main() -> None:
    init_orders_db()

    q1 = "Which plan is customer 2 on and where is order 1042?"
    res1 = ask_assistant(q1)
    print(f"Question: {q1}")
    print(" | ".join(f"Tool: {t}" for t in res1["tools_called"]))
    print(f"Answer: {res1['answer']}")

    q2 = "Which plan is customer 999 on and where is order 9999?"
    res2 = ask_assistant(q2)
    print(f"\nQuestion: {q2}")
    print(" | ".join(f"Tool: {t}" for t in res2["tools_called"]))
    print(f"Answer: {res2['answer']}")

    print("\nNon-existent tool check:")
    print(execute_tool("delete_customer", {"customer_id": 2}))


if __name__ == "__main__":
    main()
