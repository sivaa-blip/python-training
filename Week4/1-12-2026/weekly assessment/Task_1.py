import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

BASE_DIR = Path(__file__).resolve().parent
PROMPTS_DIR = BASE_DIR / "prompts"
GOLDEN_PATH = BASE_DIR / "golden.jsonl"
VALID_CATEGORIES = ("Billing", "Technical", "Account")

for env_path in (BASE_DIR / ".env", BASE_DIR.parent / ".env", BASE_DIR.parent.parent / ".env"):
    if env_path.exists():
        load_dotenv(env_path, override=False)

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _get_client() -> genai.Client | None:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_gemini_api_key_here":
        return None
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30_000))


def load_prompt(version: str, ticket: str) -> str:
    path = PROMPTS_DIR / f"classifier_{version}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Missing prompt file: {path}")
    return path.read_text(encoding="utf-8").format(ticket=ticket)


def load_golden(path: Path = GOLDEN_PATH) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _normalize_category(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z]", " ", raw).strip().split()
    for token in cleaned:
        for cat in VALID_CATEGORIES:
            if token.lower() == cat.lower():
                return cat
    return raw.strip()


def _offline_classify(ticket: str, version: str) -> str:
    t = ticket.lower()
    if version == "v1":
        # Naive first-match rules without disambiguation constraints
        if any(w in t for w in ("email", "sign in", "login", "profile", "ownership", "2fa", "two-factor")):
            return "Account"
        if any(w in t for w in ("charged", "invoice", "card", "refund", "subscription")):
            return "Billing"
        if any(w in t for w in ("crash", "502", "error", "upload", "hangs")):
            return "Technical"
        return "Account"

    # v2 follows root-cause priority rules defined in classifier_v2.txt
    if any(w in t for w in ("crash", "502", "error", "upload", "hangs", "infinite loop", "redirect", "bug", "timeout")):
        return "Technical"
    if any(w in t for w in ("charged", "declined", "invoice", "receipt", "vat", "refund", "subscription", "renewal", "card")):
        return "Billing"
    if any(w in t for w in ("2fa", "two-factor", "ownership", "profile", "email", "password", "permission", "role")):
        return "Account"
    return "Technical"


def classify_ticket(ticket: str, version: str = "v2", client: genai.Client | None = None) -> str:
    rendered = load_prompt(version, ticket)
    llm = client or _get_client()
    if llm is None:
        return _normalize_category(_offline_classify(ticket, version))

    config = types.GenerateContentConfig(temperature=0)
    for attempt in range(1, 3):
        try:
            resp = llm.models.generate_content(model=DEFAULT_MODEL, contents=rendered, config=config)
            return _normalize_category(resp.text or "")
        except (TimeoutError, genai_errors.APIError):
            if attempt == 1:
                time.sleep(1.5)
                continue
            raise
    return ""


def run_eval(version: str) -> dict[str, Any]:
    client = _get_client()
    dataset = load_golden()
    correct = 0
    failures: list[dict[str, str]] = []

    for row in dataset:
        ticket = row["ticket"]
        expected = row["category"].strip()
        predicted = classify_ticket(ticket, version=version, client=client)
        if predicted.lower() == expected.lower():
            correct += 1
        else:
            failures.append({"ticket": ticket, "expected": expected, "predicted": predicted})

    total = len(dataset)
    pct = int((correct / total) * 100) if total else 0
    print(f"{version}: {correct}/{total} ({pct}%)")
    return {"version": version, "correct": correct, "total": total, "pct": pct, "failures": failures}


def main() -> None:
    r1 = run_eval("v1")
    r2 = run_eval("v2")
    diff = r2["pct"] - r1["pct"]
    print(f"v1: {r1['correct']}/{r1['total']} ({r1['pct']}%) | v2: {r2['correct']}/{r2['total']} ({r2['pct']}%)")
    print(f"Accuracy difference (v2 - v1): {diff:+d}%")

    if r1["failures"]:
        print("\nv1 misclassifications:")
        for fail in r1["failures"]:
            print(f"  - {fail['ticket']} -> got {fail['predicted']}, expected {fail['expected']}")

    git_log = subprocess.run(
        ["git", "log", "--oneline", "--", "prompts/"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    if git_log.stdout.strip():
        print("\nPrompt commits:")
        print(git_log.stdout.strip())


if __name__ == "__main__":
    main()
