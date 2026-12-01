from __future__ import annotations

import heapq
import json
import os
import sqlite3
import threading
import uuid
import shutil
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any

DB_PATH = os.getenv("JOB_DB_PATH", "/tmp/step-analysis-jobs/jobs.db")
JOB_FILES_DIR = Path(os.getenv("JOB_FILES_DIR", "/tmp/step-analysis-jobs/files"))
SLICE_TIMING_LIMIT = 500

_db_lock = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db() -> None:
    JOB_FILES_DIR.mkdir(parents=True, exist_ok=True)
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)

    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    filename TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    result_json TEXT,
                    error_code TEXT,
                    error_details TEXT,
                    consumed_at TEXT,
                    phase TEXT,
                    progress_percent INTEGER,
                    eta_seconds INTEGER
                )
                """
            )

            existing_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }

            for col_name, col_type in [
                ("phase", "TEXT"),
                ("progress_percent", "INTEGER"),
                ("eta_seconds", "INTEGER"),
            ]:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_type}")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS slice_timings (
                    id INTEGER PRIMARY KEY,
                    profile_bucket TEXT NOT NULL,
                    total_seconds REAL NOT NULL,
                    remaining_json TEXT NOT NULL
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def create_job(filename: str, request_payload: dict[str, Any], file_bytes: bytes) -> str:
    job_id = str(uuid.uuid4())
    created_at = utc_now_iso()

    job_dir = JOB_FILES_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    input_path = job_dir / "input.bin"
    filename_path = job_dir / "input_name.txt"

    input_path.write_bytes(file_bytes)
    filename_path.write_text(filename, encoding="utf-8")

    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, status, created_at, filename, request_json, phase, progress_percent, eta_seconds
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    "queued",
                    created_at,
                    filename,
                    json.dumps(request_payload, ensure_ascii=False),
                    "queued",
                    0,
                    None,
                ),
            )
            conn.commit()
        finally:
            conn.close()

    return job_id


def get_job(job_id: str) -> dict[str, Any] | None:
    with _db_lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        finally:
            conn.close()

    if not row:
        return None

    result = dict(row)
    if result.get("request_json"):
        result["request_json"] = json.loads(result["request_json"])
    if result.get("result_json"):
        result["result_json"] = json.loads(result["result_json"])
    return result


def claim_next_job() -> dict[str, Any] | None:
    """Atomically claim the oldest queued job.

    BEGIN IMMEDIATE serializes claimers at SQLite level, so this remains safe if
    the service is later started with multiple worker processes. Each worker processes one job at a time; multiple configured workers may claim jobs concurrently.
    """
    with _db_lock:
        conn = _connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                """
                SELECT * FROM jobs
                WHERE status = 'queued'
                ORDER BY created_at ASC, rowid ASC
                LIMIT 1
                """
            ).fetchone()

            if not row:
                conn.commit()
                return None

            job_id = row["job_id"]
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = ?, started_at = ?, phase = ?, progress_percent = ?, eta_seconds = ?
                WHERE job_id = ? AND status = 'queued'
                """,
                ("processing", utc_now_iso(), "queued", 1, None, job_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                return None

            updated = conn.execute(
                "SELECT * FROM jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    if not updated:
        return None

    result = dict(updated)
    result["request_json"] = json.loads(result["request_json"])
    return result

def mark_done(job_id: str, result_payload: dict[str, Any]) -> None:
    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, finished_at = ?, result_json = ?, error_code = NULL, error_details = NULL,
                    phase = ?, progress_percent = ?, eta_seconds = ?
                WHERE job_id = ?
                """,
                ("done", utc_now_iso(), json.dumps(result_payload, ensure_ascii=False), "done", 100, 0, job_id),
            )
            conn.commit()
        finally:
            conn.close()


def mark_error(job_id: str, error_code: str, details: str) -> None:
    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, finished_at = ?, error_code = ?, error_details = ?,
                    phase = ?, eta_seconds = ?
                WHERE job_id = ?
                """,
                ("error", utc_now_iso(), error_code, details, "error", 0, job_id),
            )
            conn.commit()
        finally:
            conn.close()


def mark_consumed(job_id: str) -> None:
    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                """
                UPDATE jobs
                SET consumed_at = ?
                WHERE job_id = ?
                """,
                (utc_now_iso(), job_id),
            )
            conn.commit()
        finally:
            conn.close()


def delete_job(job_id: str) -> bool:
    job_dir = JOB_FILES_DIR / job_id

    with _db_lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM jobs WHERE job_id = ?",
                (job_id,),
            )
            conn.commit()
            deleted = cur.rowcount > 0
        finally:
            conn.close()

    cleanup_job_files(job_id)
    return deleted



def cleanup_job_files(job_id: str) -> None:
    """Remove all uploaded/derived files for a terminal job.

    The SQLite row is intentionally kept until Odoo has consumed the terminal
    result (or retention cleanup removes it). This makes GET of a finished job
    idempotent while ensuring binary/temporary job data is deleted immediately.
    """
    job_dir = JOB_FILES_DIR / job_id
    if not job_dir.exists():
        return
    try:
        shutil.rmtree(job_dir)
    except FileNotFoundError:
        pass


def requeue_interrupted_jobs() -> int:
    """Requeue jobs left in processing state after an unclean service restart.

    Only jobs whose input file still exists can be resumed. Jobs without input
    data are marked as an error instead of remaining stuck forever.
    """
    with _db_lock:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT job_id FROM jobs WHERE status = 'processing'"
            ).fetchall()
            requeued = 0
            for row in rows:
                job_id = row["job_id"]
                input_path = JOB_FILES_DIR / job_id / "input.bin"
                if input_path.exists():
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'queued', started_at = NULL, phase = 'queued',
                            progress_percent = 0, eta_seconds = NULL
                        WHERE job_id = ? AND status = 'processing'
                        """,
                        (job_id,),
                    )
                    requeued += 1
                else:
                    conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'error', finished_at = ?, error_code = ?,
                            error_details = ?, phase = 'error', eta_seconds = 0
                        WHERE job_id = ? AND status = 'processing'
                        """,
                        (utc_now_iso(), 'JOB_INPUT_MISSING_AFTER_RESTART',
                         'Job input file is missing after service restart', job_id),
                    )
            conn.commit()
            return requeued
        finally:
            conn.close()


def cleanup_expired_terminal_jobs(retention_seconds: int) -> int:
    """Delete terminal SQLite rows older than the configured retention.

    Job files are already removed immediately when processing finishes. The
    short-lived terminal row exists only to make result delivery idempotent.
    """
    if retention_seconds <= 0:
        return 0

    from datetime import timedelta

    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=retention_seconds)).isoformat()
    with _db_lock:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT job_id FROM jobs
                WHERE status IN ('done', 'error')
                  AND finished_at IS NOT NULL
                  AND finished_at < ?
                """,
                (cutoff,),
            ).fetchall()
            job_ids = [row['job_id'] for row in rows]
            if job_ids:
                conn.executemany(
                    "DELETE FROM jobs WHERE job_id = ?",
                    [(job_id,) for job_id in job_ids],
                )
            conn.commit()
        finally:
            conn.close()

    for job_id in job_ids:
        cleanup_job_files(job_id)
    return len(job_ids)

def get_queue_position(job_id: str) -> int | None:
    job = get_job(job_id)
    if not job or job["status"] != "queued":
        return None

    created_at = job["created_at"]

    with _db_lock:
        conn = _connect()
        try:
            row = conn.execute(
                """
                SELECT COUNT(*) + 1 AS pos
                FROM jobs
                WHERE status = 'queued'
                  AND (
                    created_at < ?
                    OR (created_at = ? AND rowid < (SELECT rowid FROM jobs WHERE job_id = ?))
                  )
                """,
                (created_at, created_at, job_id),
            ).fetchone()
        finally:
            conn.close()

    return int(row["pos"]) if row else None


def estimate_queued_eta_seconds(position: int | None, worker_count: int) -> int | None:
    if position is None or worker_count < 1:
        return None

    with _db_lock:
        conn = _connect()
        try:
            samples = conn.execute(
                "SELECT total_seconds FROM slice_timings ORDER BY id DESC LIMIT 50"
            ).fetchall()
            active = conn.execute(
                "SELECT eta_seconds FROM jobs WHERE status = 'processing' ORDER BY started_at LIMIT ?",
                (worker_count,),
            ).fetchall()
        finally:
            conn.close()

    if len(samples) < 3:
        return None
    typical_duration = max(1, round(median(row["total_seconds"] for row in samples)))
    available = [typical_duration if row["eta_seconds"] is None else max(1, row["eta_seconds"]) for row in active]
    available.extend([0] * (worker_count - len(available)))
    heapq.heapify(available)
    for _ in range(position - 1):
        heapq.heapreplace(available, available[0] + typical_duration)
    return available[0] + typical_duration


def load_slice_timings(profile_bucket: str) -> list[dict[str, float]]:
    with _db_lock:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT remaining_json FROM slice_timings
                WHERE profile_bucket = ? ORDER BY id DESC LIMIT 25
                """,
                (profile_bucket,),
            ).fetchall()
        finally:
            conn.close()
    return [json.loads(row["remaining_json"]) for row in rows]


def save_slice_timing(profile_bucket: str, total_seconds: float, remaining: dict[str, float]) -> None:
    with _db_lock:
        conn = _connect()
        try:
            with conn:
                conn.execute(
                    "INSERT INTO slice_timings (profile_bucket, total_seconds, remaining_json) VALUES (?, ?, ?)",
                    (profile_bucket, total_seconds, json.dumps(remaining)),
                )
                conn.execute(
                    "DELETE FROM slice_timings WHERE id <= (SELECT MAX(id) - ? FROM slice_timings)",
                    (SLICE_TIMING_LIMIT,),
                )
        finally:
            conn.close()


def get_job_dir(job_id: str) -> Path:
    return JOB_FILES_DIR / job_id


def update_job_progress(
    job_id: str,
    *,
    phase: str | None = None,
    progress_percent: int | None = None,
    eta_seconds: int | None = None,
) -> None:
    fields = []
    values = []

    if phase is not None:
        fields.append("phase = ?")
        values.append(phase)

    if progress_percent is not None:
        fields.append("progress_percent = ?")
        values.append(int(progress_percent))

    if eta_seconds is not None:
        fields.append("eta_seconds = ?")
        values.append(int(eta_seconds))
    elif eta_seconds is None and phase is not None:
        fields.append("eta_seconds = ?")
        values.append(None)

    if not fields:
        return

    values.append(job_id)

    with _db_lock:
        conn = _connect()
        try:
            conn.execute(
                f"""
                UPDATE jobs
                SET {", ".join(fields)}
                WHERE job_id = ?
                """,
                tuple(values),
            )
            conn.commit()
        finally:
            conn.close()
