from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import time
from typing import Any
import uuid

from bs4 import BeautifulSoup
from celery import Celery
from docx import Document
from fastapi import FastAPI, HTTPException, status
from fastapi.testclient import TestClient
import openpyxl
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import pymupdf as fitz
import pytesseract


BASE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = BASE_DIR / "sources"
CHUNKS_STORE_PATH = BASE_DIR / "chunks_store.json"
REGISTRY_PATH = BASE_DIR / "index_registry.json"

REDIS_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", REDIS_URL)

celery_app = Celery("week5_assessment_ingest", broker=REDIS_URL, backend=RESULT_BACKEND)
celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_track_started=True,
    broker_connection_retry_on_startup=False,
)

_EXECUTOR = ThreadPoolExecutor(max_workers=2)
_JOB_STATUS: dict[str, dict[str, Any]] = {}


def _configure_tesseract() -> str | None:
    cmd = shutil.which("tesseract")
    if not cmd:
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
            Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
        ]
        for candidate in candidates:
            if candidate.exists():
                cmd = str(candidate)
                break
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    return cmd


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fonts_dir = Path(r"C:\Windows\Fonts")
    for name in ("arial.ttf", "calibri.ttf", "segoeui.ttf"):
        font_path = fonts_dir / name
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _create_company_policy_pdf(path: Path) -> None:
    pages = [
        (
            "Leave Policy and Attendance (HR-101)\n\n"
            "Full-time employees accrue 18 days of earned annual leave and 12 days of casual and sick leave per calendar year under policy HR-101.\n"
            "Up to 15 days of unused earned leave may be carried forward to the following calendar year after HR verification.\n"
            "Planned leave exceeding three consecutive working days requires manager approval at least 7 calendar days prior to departure.\n"
            "Standard office working hours are 9:30 AM to 6:30 PM local time, Monday through Friday.\n"
            "Daily attendance check-in must be recorded in the HRMS portal before 10:00 AM."
        ),
        (
            "Remote Work and Hybrid Guidelines (HR-204)\n\n"
            "Under policy HR-204, eligible full-time roles may work remotely up to two days per week with team lead approval.\n"
            "Employees working remotely must remain reachable on official company messaging channels during core collaboration hours from 10:00 AM to 4:00 PM.\n"
            "Eligible hybrid employees receive a monthly home broadband internet stipend of INR 1,500 under benefit code BEN-302.\n"
            "International remote work requires written approval from HR and Information Security at least 21 days before travel."
        ),
        (
            "Information Security and Access Control (SEC-101)\n\n"
            "Policy SEC-101 mandates multi-factor authentication on all corporate email, Git repositories, VPN, and cloud consoles.\n"
            "Company laptops must enforce full-disk encryption and automatic screen lock after 5 minutes of inactivity.\n"
            "Suspected phishing emails or unauthorized access incidents must be reported to Security Operations within 1 hour.\n"
            "Customer personally identifiable information must never be exported to unencrypted personal drives."
        ),
        (
            "Travel and Expense Reimbursement (FIN-205)\n\n"
            "Under policy FIN-205, pre-approved business travel, lodging, and client meals must be claimed within 30 calendar days with itemized tax receipts.\n"
            "Domestic meal allowances during outstation travel are capped at INR 1,200 per day for Tier-1 cities and INR 900 per day for Tier-2 cities.\n"
            "International travel requests require VP-level budget approval at least 14 days prior to booking."
        ),
        (
            "Code of Conduct and Ethics (HR-309)\n\n"
            "Policy HR-309 requires employees to disclose any external consulting, board membership, or vendor conflict of interest to Legal within 10 business days.\n"
            "All team members must complete annual compliance and anti-harassment training before December 15.\n"
            "Reports submitted to the anonymous ethics hotline are acknowledged by Compliance within 48 hours."
        ),
    ]
    doc = fitz.open()
    try:
        for text in pages:
            page = doc.new_page(width=595, height=842)
            page.insert_textbox(fitz.Rect(48, 56, 547, 780), text, fontsize=12, fontname="helv")
        doc.save(path)
    finally:
        doc.close()


def _create_hr_compensation_pdf(path: Path) -> None:
    digital_page = (
        "HR Compensation and Salary Revision Policy (COMP-401)\n\n"
        "RESTRICTED TO HUMAN RESOURCES ROLE ONLY.\n"
        "The annual salary revision cycle takes effect every April 1 based on the prior fiscal year performance rating under policy COMP-401.\n"
        "Standard salary revision merit bands are 8 percent for Meets Expectations, 12 percent for Exceeds Expectations, and 18 percent for Outstanding.\n"
        "Employees on active Performance Improvement Plans are ineligible for annual merit salary increments until PIP completion.\n"
        "Promotion adjustments range between 15 percent and 25 percent subject to HR Compensation Committee approval."
    )
    scanned_lines = [
        "Off-Cycle Salary Revision Governance (COMP-402)",
        "RESTRICTED HR DOCUMENT - DO NOT SHARE WITH GENERAL STAFF.",
        "Off-cycle salary revisions require written sign-off from both the CFO and HR Director.",
        "Retention bonuses are capped at 10 percent of base pay and vest over 12 months.",
        "Executive variable pay payouts are audited quarterly by People Operations.",
    ]

    img = Image.new("RGB", (1654, 1200), color="white")
    draw = ImageDraw.Draw(img)
    font = _load_font(36)
    y = 120
    for line in scanned_lines:
        draw.text((100, y), line, fill="black", font=font)
        y += 95

    temp_img = path.parent / "_tmp_hr_scan.png"
    img.save(temp_img, dpi=(200, 200))

    doc = fitz.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_textbox(fitz.Rect(48, 56, 547, 780), digital_page, fontsize=12, fontname="helv")
        p2 = doc.new_page(width=595, height=430)
        p2.insert_image(p2.rect, filename=str(temp_img))
        doc.save(path)
    finally:
        doc.close()
        temp_img.unlink(missing_ok=True)


def _create_employee_handbook_docx(path: Path) -> None:
    doc = Document()
    doc.add_heading("Employee Handbook", level=1)
    doc.add_paragraph(
        "Welcome to the company handbook covering onboarding, benefits, IT provisioning, and offboarding."
    )

    doc.add_heading("Onboarding and Probation", level=2)
    doc.add_paragraph(
        "New full-time hires complete a 90-day probation period under policy ONB-101 with a formal midpoint check-in at day 45."
    )
    doc.add_paragraph(
        "Standard IT laptop and account provisioning under SLA IT-108 completes within 2 business days of offer acceptance."
    )

    doc.add_heading("Health and Wellness Benefits", level=2)
    doc.add_paragraph(
        "Group medical insurance under policy BEN-301 covers the employee, spouse, and up to two dependent children up to INR 500,000 per year."
    )
    doc.add_paragraph(
        "Employees may claim up to INR 3,000 annually for preventive health checkups under benefit code BEN-303."
    )

    doc.add_heading("Learning and Certification", level=2)
    doc.add_paragraph(
        "Every full-time employee receives an annual learning and development budget of INR 25,000 under policy LND-112 for job-relevant certifications."
    )

    doc.add_heading("Offboarding and Notice Period", level=2)
    doc.add_paragraph(
        "Under policy OFF-210, the standard notice period is 60 calendar days for confirmed employees and 30 days during probation."
    )
    doc.add_paragraph(
        "All corporate laptops, access badges, and hardware tokens must be returned to IT Operations on the final working day."
    )

    doc.add_heading("Department Support Directory", level=2)
    table = doc.add_table(rows=6, cols=3)
    headers = ["Department", "Contact Alias", "Primary Scope"]
    for idx, header in enumerate(headers):
        table.cell(0, idx).text = header
    rows = [
        ["Human Resources", "people-ops@yohocorp.local", "Leave policies, onboarding, and employee relations"],
        ["IT Security", "secops@yohocorp.local", "VPN access, MFA resets, and laptop encryption"],
        ["Finance", "expenses@yohocorp.local", "Travel reimbursements and vendor invoices"],
        ["Engineering", "eng-platform@yohocorp.local", "Internal developer tooling and cloud environments"],
        ["Operations", "workplace@yohocorp.local", "Office facilities, badges, and seating"],
    ]
    for r_idx, row in enumerate(rows, start=1):
        for c_idx, val in enumerate(row):
            table.cell(r_idx, c_idx).text = val

    doc.save(path)


def _create_leave_records_xlsx(path: Path) -> None:
    wb = openpyxl.Workbook()

    ws_bal = wb.active
    ws_bal.title = "Leave_Balances"
    ws_bal.append(["emp_id", "name", "department", "role", "annual_remaining", "casual_remaining", "sick_remaining"])

    employees = [
        ("EMP-101", "Aarav Mehta", "Engineering", "Senior Backend Engineer", 14, 5, 6),
        ("EMP-102", "Priya Nair", "Sales", "Enterprise Account Manager", 9, 4, 5),
        ("EMP-103", "Karthik Rao", "Engineering", "ML Engineer", 16, 6, 4),
        ("EMP-104", "Sneha Iyer", "Finance", "Financial Analyst", 11, 3, 6),
        ("EMP-105", "Rohan Verma", "HR", "HR Business Partner", 15, 5, 5),
        ("EMP-106", "Ananya Das", "Operations", "Operations Lead", 12, 4, 3),
        ("EMP-107", "Vikram Joshi", "Engineering", "DevOps Engineer", 8, 2, 5),
        ("EMP-108", "Meera Krishnan", "Sales", "Solutions Architect", 13, 6, 6),
        ("EMP-109", "Siddharth Kapoor", "Finance", "Payroll Specialist", 10, 4, 4),
        ("EMP-110", "Divya Menon", "Engineering", "QA Lead", 17, 5, 6),
        ("EMP-111", "Arjun Pillai", "Operations", "Facilities Coordinator", 7, 3, 2),
        ("EMP-112", "Neha Kulkarni", "HR", "Talent Acquisition Lead", 14, 6, 5),
        ("EMP-113", "Rahul Bansal", "Engineering", "Data Engineer", 12, 4, 4),
        ("EMP-114", "Kavya Sharma", "Sales", "Regional Sales Manager", 6, 2, 3),
        ("EMP-115", "Nikhil Reddy", "Engineering", "Frontend Engineer", 15, 5, 5),
        ("EMP-116", "Pooja Malhotra", "Finance", "Tax Accountant", 11, 4, 6),
        ("EMP-117", "Aditya Sen", "Operations", "Procurement Analyst", 9, 3, 4),
        ("EMP-118", "Swati Deshmukh", "Engineering", "Security Engineer", 13, 5, 6),
    ]
    for row in employees:
        ws_bal.append(list(row))

    ws_req = wb.create_sheet(title="Leave_Requests")
    ws_req.append(["leave_id", "emp_id", "name", "leave_type", "days", "month", "status"])
    leave_types = ["Earned", "Casual", "Sick"]
    months = ["2026-08", "2026-09", "2026-10", "2026-11"]
    statuses = ["Approved", "Approved", "Pending", "Rejected"]
    for i in range(1, 25):
        emp = employees[(i - 1) % len(employees)]
        ws_req.append(
            [
                f"LR-{500 + i}",
                emp[0],
                emp[1],
                leave_types[i % len(leave_types)],
                (i % 4) + 1,
                months[i % len(months)],
                statuses[i % len(statuses)],
            ]
        )

    wb.save(path)


def ensure_sample_sources(sources_dir: Path = SOURCES_DIR) -> list[Path]:
    sources_dir.mkdir(parents=True, exist_ok=True)
    pdf1 = sources_dir / "company_policy_handbook.pdf"
    pdf2 = sources_dir / "hr_compensation_policy.pdf"
    docx1 = sources_dir / "employee_handbook.docx"
    xlsx1 = sources_dir / "leave_records.xlsx"

    if not pdf1.exists():
        _create_company_policy_pdf(pdf1)
    if not pdf2.exists():
        _create_hr_compensation_pdf(pdf2)
    if not docx1.exists():
        _create_employee_handbook_docx(docx1)
    if not xlsx1.exists():
        _create_leave_records_xlsx(xlsx1)

    return [pdf1, pdf2, docx1, xlsx1]


def _extract_pdf_items(path: Path) -> list[dict[str, str]]:
    _configure_tesseract()
    items: list[dict[str, str]] = []
    doc = fitz.open(path)
    try:
        for page_num, page in enumerate(doc, start=1):
            text = " ".join(page.get_text("text").split())
            if len(text) >= 20:
                items.append(
                    {
                        "text": text,
                        "source": path.name,
                        "page_or_section": f"Page {page_num}",
                    }
                )
            else:
                pix = page.get_pixmap(dpi=250)
                mode = "RGBA" if pix.alpha else "RGB"
                img = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
                ocr_text = " ".join(pytesseract.image_to_string(img, lang="eng").split())
                if ocr_text:
                    items.append(
                        {
                            "text": ocr_text,
                            "source": path.name,
                            "page_or_section": f"Page {page_num} (OCR)",
                        }
                    )
    finally:
        doc.close()
    return items


def _extract_docx_items(path: Path) -> list[dict[str, str]]:
    doc = Document(path)
    items: list[dict[str, str]] = []
    current_section = "General"
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            items.append(
                {
                    "text": " ".join(buffer),
                    "source": path.name,
                    "page_or_section": f"Section: {current_section}",
                }
            )
            buffer.clear()

    for para in doc.paragraphs:
        text = " ".join(para.text.split())
        if not text:
            continue
        style = (para.style.name if para.style else "").lower()
        if style.startswith("heading"):
            flush()
            current_section = text
        else:
            buffer.append(text)
    flush()

    for t_idx, table in enumerate(doc.tables, start=1):
        if not table.rows:
            continue
        headers = [" ".join(cell.text.split()) for cell in table.rows[0].cells]
        row_sentences: list[str] = []
        for row in table.rows[1:]:
            vals = [" ".join(cell.text.split()) for cell in row.cells]
            pairs = [f"{h}: {v}" for h, v in zip(headers, vals) if h and v]
            if pairs:
                row_sentences.append(", ".join(pairs) + ".")
        if row_sentences:
            items.append(
                {
                    "text": " ".join(row_sentences),
                    "source": path.name,
                    "page_or_section": f"Table {t_idx}",
                }
            )
    return items


def _fill_merged_excel_cells(path: Path, sheets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    wb = openpyxl.load_workbook(path, data_only=True)
    try:
        for name, df in sheets.items():
            if name not in wb.sheetnames:
                continue
            ws = wb[name]
            for m_range in ws.merged_cells.ranges:
                min_col, min_row, max_col, max_row = m_range.bounds
                anchor_val = ws.cell(row=min_row, column=min_col).value
                for r_idx in range(min_row, max_row + 1):
                    df_row = r_idx - 2
                    if 0 <= df_row < len(df):
                        for c_idx in range(min_col, max_col + 1):
                            df_col = c_idx - 1
                            if 0 <= df_col < len(df.columns) and pd.isna(df.iat[df_row, df_col]):
                                df.iat[df_row, df_col] = anchor_val
    finally:
        wb.close()
    return sheets


def _extract_excel_items(path: Path) -> list[dict[str, str]]:
    sheets = pd.read_excel(path, sheet_name=None)
    sheets = _fill_merged_excel_cells(path, sheets)
    items: list[dict[str, str]] = []

    for sheet_name, df in sheets.items():
        for row_idx, (_, row) in enumerate(df.iterrows(), start=1):
            cleaned = {str(col): ("" if pd.isna(val) else " ".join(str(val).split())) for col, val in row.items()}
            lower = {k.lower(): v for k, v in cleaned.items()}
            if {"emp_id", "name", "department", "annual_remaining"}.issubset(lower.keys()):
                sentence = (
                    f"Employee {lower['name']} ({lower['emp_id']}) in {lower['department']} ({lower.get('role', 'Staff')}) "
                    f"has {lower['annual_remaining']} annual leave, {lower.get('casual_remaining', '0')} casual leave, "
                    f"and {lower.get('sick_remaining', '0')} sick leave days remaining."
                )
            elif {"leave_id", "emp_id", "leave_type", "days", "status"}.issubset(lower.keys()):
                sentence = (
                    f"Leave request {lower['leave_id']}: {lower.get('name', '')} ({lower['emp_id']}) requested "
                    f"{lower['days']} days of {lower['leave_type']} leave for {lower.get('month', 'N/A')} (Status: {lower['status']})."
                )
            else:
                sentence = "; ".join(f"{k}: {v}" for k, v in cleaned.items() if v)
            if sentence:
                items.append(
                    {
                        "text": sentence,
                        "source": path.name,
                        "page_or_section": f"Sheet: {sheet_name} (Row {row_idx})",
                    }
                )
    return items


def _extract_html_items(path: Path) -> list[dict[str, str]]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "lxml")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    text = " ".join(soup.get_text(" ").split())
    if not text:
        return []
    title = soup.title.string.strip() if soup.title and soup.title.string else "Body"
    return [{"text": text, "source": path.name, "page_or_section": f"HTML: {title}"}]


def load_document(path: str | Path) -> list[dict[str, str]]:
    file_path = Path(path)
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_items(file_path)
    if ext == ".docx":
        return _extract_docx_items(file_path)
    if ext in {".xlsx", ".xls"}:
        return _extract_excel_items(file_path)
    if ext in {".html", ".htm"}:
        return _extract_html_items(file_path)
    raise ValueError(f"Unsupported document type: {ext}")


def compute_file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def chunk_text(text: str, chunk_size: int = 240, overlap: int = 40) -> list[str]:
    words = text.split()
    if not words:
        return []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for word in words:
        add_len = len(word) + (1 if cur else 0)
        if cur_len + add_len > chunk_size and cur:
            chunks.append(" ".join(cur))
            overlap_words: list[str] = []
            ov_len = 0
            for prev_w in reversed(cur):
                w_len = len(prev_w) + (1 if overlap_words else 0)
                if ov_len + w_len > overlap:
                    break
                overlap_words.append(prev_w)
                ov_len += w_len
            cur = list(reversed(overlap_words))
            cur_len = sum(len(w) for w in cur) + max(0, len(cur) - 1)
        cur.append(word)
        cur_len += add_len
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def _allowed_roles_for_source(filename: str) -> list[str]:
    if "hr_compensation" in filename.lower() or "salary" in filename.lower():
        return ["hr"]
    return ["employee", "hr"]


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _save_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def ingest_files(
    paths: list[Path],
    chunk_size: int = 240,
    overlap: int = 40,
    store_path: Path = CHUNKS_STORE_PATH,
    registry_path: Path = REGISTRY_PATH,
) -> dict[str, Any]:
    registry: dict[str, dict[str, Any]] = _load_json(registry_path, {})
    chunks: list[dict[str, Any]] = _load_json(store_path, [])

    indexed_files: list[str] = []
    skipped_files: list[str] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for path in paths:
        doc_hash = compute_file_hash(path)
        prev = registry.get(path.name)
        if prev and prev.get("doc_hash") == doc_hash:
            skipped_files.append(path.name)
            continue

        chunks = [c for c in chunks if c.get("source") != path.name]
        items = load_document(path)
        created_date = datetime.fromtimestamp(path.stat().st_ctime, tz=timezone.utc).date().isoformat()
        roles = _allowed_roles_for_source(path.name)

        file_chunks = 0
        for item in items:
            for piece in chunk_text(item["text"], chunk_size=chunk_size, overlap=overlap):
                file_chunks += 1
                chunks.append(
                    {
                        "chunk_id": f"{path.name}::c{file_chunks}",
                        "text": piece,
                        "source": item["source"],
                        "page_or_section": item["page_or_section"],
                        "created_date": created_date,
                        "last_synced_at": now_iso,
                        "allowed_roles": roles,
                        "doc_hash": doc_hash,
                    }
                )

        registry[path.name] = {
            "doc_hash": doc_hash,
            "chunk_count": file_chunks,
            "last_synced_at": now_iso,
        }
        indexed_files.append(path.name)

    _save_json(store_path, chunks)
    _save_json(registry_path, registry)
    return {
        "indexed_count": len(indexed_files),
        "skipped_count": len(skipped_files),
        "indexed_files": indexed_files,
        "skipped_files": skipped_files,
        "total_chunks": len(chunks),
    }


def _redis_available(host: str = "127.0.0.1", port: int = 6379, timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


@celery_app.task(name="ingest.run_batch")
def celery_ingest_task(file_paths: list[str]) -> dict[str, Any]:
    return ingest_files([Path(p) for p in file_paths])


def _run_local_job(task_id: str, file_paths: list[str]) -> None:
    _JOB_STATUS[task_id]["status"] = "RUNNING"
    try:
        result = ingest_files([Path(p) for p in file_paths])
        _JOB_STATUS[task_id].update({"status": "SUCCESS", "result": result})
    except Exception as exc:
        _JOB_STATUS[task_id].update({"status": "FAILURE", "error": str(exc)})


app = FastAPI(title="Enterprise Multi-Format Ingestion API")


@app.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
def enqueue_ingest(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    requested = (payload or {}).get("paths")
    if requested:
        paths = [Path(p) for p in requested]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            raise HTTPException(status_code=404, detail=f"Files not found: {missing}")
    else:
        paths = ensure_sample_sources()

    str_paths = [str(p) for p in paths]
    if _redis_available():
        async_res = celery_ingest_task.delay(str_paths)
        return {"task_id": async_res.id, "backend": "celery+redis", "status": "QUEUED"}

    task_id = str(uuid.uuid4())
    _JOB_STATUS[task_id] = {"status": "QUEUED", "backend": "threadpool_queue", "result": None}
    _EXECUTOR.submit(_run_local_job, task_id, str_paths)
    return {"task_id": task_id, "backend": "threadpool_queue", "status": "QUEUED"}


@app.get("/ingest/{task_id}")
def get_ingest_status(task_id: str) -> dict[str, Any]:
    if task_id in _JOB_STATUS:
        return {"task_id": task_id, **_JOB_STATUS[task_id]}
    if _redis_available():
        async_res = celery_app.AsyncResult(task_id)
        return {
            "task_id": task_id,
            "status": async_res.status,
            "result": async_res.result if async_res.ready() else None,
        }
    raise HTTPException(status_code=404, detail="Unknown task_id")


def _reset_state() -> None:
    CHUNKS_STORE_PATH.unlink(missing_ok=True)
    REGISTRY_PATH.unlink(missing_ok=True)
    if SOURCES_DIR.exists():
        for file in SOURCES_DIR.iterdir():
            if file.is_file():
                file.unlink()


def _append_docx_update(docx_path: Path) -> None:
    doc = Document(docx_path)
    doc.add_heading("Bereavement Leave Addendum", level=2)
    doc.add_paragraph(
        "Employees are granted 5 days of paid bereavement leave per occurrence under policy HR-215."
    )
    doc.save(docx_path)


def main() -> None:
    _reset_state()
    sources = ensure_sample_sources()

    print("Sample load_document checks:")
    for src in sources:
        loaded = load_document(src)
        ocr_count = sum(1 for item in loaded if "OCR" in item["page_or_section"])
        print(f"  {src.name}: {len(loaded)} items (ocr_pages={ocr_count})")

    client = TestClient(app)
    t0 = time.perf_counter()
    resp1 = client.post("/ingest", json={"paths": [str(p) for p in sources]})
    enqueue_ms = (time.perf_counter() - t0) * 1000
    assert resp1.status_code == 202
    job1 = resp1.json()
    print(f"\nPOST /ingest -> 202 Accepted in {enqueue_ms:.2f} ms | task_id={job1['task_id']} ({job1['backend']})")

    for _ in range(100):
        poll = client.get(f"/ingest/{job1['task_id']}").json()
        if poll["status"] in {"SUCCESS", "FAILURE"}:
            res1 = poll["result"]
            print(f"Run 1: indexed {res1['indexed_count']} files, {res1['total_chunks']} chunks")
            break
        time.sleep(0.05)

    res2 = ingest_files(sources)
    print(f"Run 2: {res2['skipped_count']} unchanged -> skipped")

    _append_docx_update(SOURCES_DIR / "employee_handbook.docx")
    res3 = ingest_files(sources)
    print(
        f"Run 3 ({res3['indexed_count']} changed): re-indexed {res3['indexed_count']} file "
        f"({', '.join(res3['indexed_files'])}); skipped {res3['skipped_count']} | total_chunks={res3['total_chunks']}"
    )


if __name__ == "__main__":
    main()
