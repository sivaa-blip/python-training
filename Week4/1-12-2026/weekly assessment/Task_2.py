import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

BASE_DIR = Path(__file__).resolve().parent
MAX_ATTEMPTS = 3

for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env", BASE_DIR.parent.parent / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

SAMPLE_TICKETS = [
    "Hi, I'm Priya Nair using YohoDesk Pro. Our webhook endpoint keeps throwing 502 errors in production and blocking customer alerts. Please fix ASAP!",
    "Hello, Arjun Mehta here. On YohoBilling Cloud, my company card was charged twice for our annual renewal this morning.",
    "This is Meera Krishnan from YohoDesk Pro. Can you help me enable 2FA and update my recovery email address when you get a chance?",
    "Vikram Rao writing about YohoAnalytics. CSV exports freeze at 99% for our finance team ahead of today's audit.",
    "Hi support, I'm Sneha Iyer on YohoCRM. Please add our GST number to invoice #4821 from last week, no rush.",
]


class TicketInfo(BaseModel):
    customer_name: str = Field(..., min_length=1)
    product: str = Field(..., min_length=1)
    issue_type: Literal["Billing", "Technical", "Account"]
    urgency: int = Field(..., ge=1, le=5)
    summary: str = Field(..., min_length=5)


def _get_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def _initial_prompt(ticket_text: str) -> str:
    return (
        "Extract ticket information and respond ONLY with valid JSON.\n"
        'Schema: {"customer_name": "string", "product": "string", '
        '"issue_type": "Billing | Technical | Account", '
        '"urgency": integer (1 to 5), "summary": "string"}\n\n'
        f"Ticket:\n{ticket_text}"
    )


def _offline_extract_json(ticket_text: str) -> str:
    name_patterns = [
        r"(?:I'm|I am|This is)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)",
        r"Hello,\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+here",
        r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+writing\b",
    ]
    customer_name = "Unknown Customer"
    for pat in name_patterns:
        m = re.search(pat, ticket_text)
        if m:
            customer_name = m.group(1)
            break

    prod_match = re.search(r"(Yoho[A-Za-z]+(?:\s+Pro|\s+Cloud)?)", ticket_text)
    product = prod_match.group(1) if prod_match else "YohoDesk Pro"

    lower = ticket_text.lower()
    if any(w in lower for w in ("502", "error", "freeze", "crash", "bug")):
        issue_type = "Technical"
    elif any(w in lower for w in ("charged", "invoice", "gst", "renewal", "card", "billing")):
        issue_type = "Billing"
    else:
        issue_type = "Account"

    if any(w in lower for w in ("asap", "production", "blocking")):
        urgency = 5
    elif any(w in lower for w in ("audit", "twice", "freeze")):
        urgency = 4
    elif "no rush" in lower or "when you get a chance" in lower:
        urgency = 2
    else:
        urgency = 3

    summary = ticket_text.split(".", 1)[-1].strip()[:140] or ticket_text[:140]
    return json.dumps(
        {
            "customer_name": customer_name,
            "product": product,
            "issue_type": issue_type,
            "urgency": urgency,
            "summary": summary,
        }
    )


def _call_json_model(client: genai.Client, messages: list[types.Content]) -> str:
    config = types.GenerateContentConfig(temperature=0, response_mime_type="application/json")
    for attempt in range(1, 3):
        try:
            resp = client.models.generate_content(model=DEFAULT_MODEL, contents=messages, config=config)
            return (resp.text or "").strip()
        except (TimeoutError, genai_errors.APIError):
            if attempt == 1:
                time.sleep(1.5)
                continue
            raise
    return "{}"


def _format_validation_error(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err["loc"])
        if field == "urgency":
            parts.append("urgency must be 1-5")
        else:
            parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def extract_ticket_info(
    ticket_text: str,
    *,
    generator: Callable[[list[dict[str, str]], int], str] | None = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> dict[str, Any]:
    client = None if generator is not None else _get_client()
    prompt = _initial_prompt(ticket_text)
    history_dicts: list[dict[str, str]] = [{"role": "user", "content": prompt}]
    gemini_messages: list[types.Content] = [
        types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
    ]

    last_error = ""
    for attempt in range(1, max_attempts + 1):
        if generator is not None:
            raw_json = generator(history_dicts, attempt)
        elif client is not None:
            raw_json = _call_json_model(client, gemini_messages)
        else:
            raw_json = _offline_extract_json(ticket_text)

        try:
            ticket = TicketInfo.model_validate_json(raw_json)
            print(f"Attempt {attempt}: success")
            return {"status": "success", "attempt": attempt, "ticket_info": ticket.model_dump()}
        except (ValidationError, json.JSONDecodeError) as exc:
            last_error = _format_validation_error(exc) if isinstance(exc, ValidationError) else f"invalid JSON: {exc}"
            print(f"Attempt {attempt}: validation error ({last_error})")
            if attempt < max_attempts:
                feedback = (
                    f"ValidationError: {exc}\n"
                    "Fix the invalid field(s) and return ONLY valid JSON matching TicketInfo "
                    "(urgency must be an integer 1-5; issue_type must be Billing, Technical, or Account)."
                )
                history_dicts.append({"role": "model", "content": raw_json})
                history_dicts.append({"role": "user", "content": feedback})
                gemini_messages.append(types.Content(role="model", parts=[types.Part.from_text(text=raw_json)]))
                gemini_messages.append(types.Content(role="user", parts=[types.Part.from_text(text=feedback)]))

    return {
        "status": "failed",
        "attempts": max_attempts,
        "error": last_error,
        "ticket": ticket_text,
    }


def main() -> None:
    print("=== Extracting 5 Free-Text Tickets ===")
    for idx, ticket in enumerate(SAMPLE_TICKETS, start=1):
        print(f"\nTicket {idx}: {ticket}")
        res = extract_ticket_info(ticket)
        print(json.dumps(res, indent=2))

    print("\n=== Retry With Feedback Demo ===")
    def retry_once_generator(messages: list[dict[str, str]], attempt: int) -> str:
        if attempt == 1:
            return json.dumps({
                "customer_name": "Priya Nair",
                "product": "YohoDesk Pro",
                "issue_type": "Technical",
                "urgency": 9,
                "summary": "Production webhooks failing with 502 errors",
            })
        assert "urgency" in messages[-1]["content"].lower()
        return json.dumps({
            "customer_name": "Priya Nair",
            "product": "YohoDesk Pro",
            "issue_type": "Technical",
            "urgency": 5,
            "summary": "Production webhooks failing with 502 errors",
        })

    print(json.dumps(extract_ticket_info(SAMPLE_TICKETS[0], generator=retry_once_generator), indent=2))

    print("\n=== 3 Failed Attempts Safe Failure Demo ===")
    def always_bad_generator(messages: list[dict[str, str]], attempt: int) -> str:
        return json.dumps({
            "customer_name": "Test User",
            "product": "YohoDesk Pro",
            "issue_type": "Technical",
            "urgency": 99,
            "summary": "Bad urgency value persists",
        })

    print(json.dumps(extract_ticket_info("Broken urgency test", generator=always_bad_generator), indent=2))


if __name__ == "__main__":
    main()
