"""SQLite database schema and CRUD helpers for anotBLiss.

Enforces per-user data isolation for uploaded cases, manual annotations,
and BIT AI chat history.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import config


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(config.DB_PATH), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA journal_mode = WAL;")
    return conn


def init_db() -> None:
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                institute TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                disclaimer_accepted INTEGER NOT NULL DEFAULT 1,
                disclaimer_accepted_at TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_cases (
                id TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                organ TEXT NOT NULL,
                modality TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS manual_annotations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                slice_index INTEGER NOT NULL DEFAULT 0,
                shape_type TEXT NOT NULL,
                coords_json TEXT NOT NULL,
                label TEXT NOT NULL,
                note TEXT DEFAULT '',
                color TEXT DEFAULT '#E76F67',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_manual_annotations_user_case
                ON manual_annotations (user_id, case_id, slice_index);

            CREATE TABLE IF NOT EXISTS chat_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                slice_index INTEGER NOT NULL DEFAULT 0,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                model_used TEXT DEFAULT '',
                image_sent INTEGER NOT NULL DEFAULT 0,
                error_code TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chat_messages_user_case
                ON chat_messages (user_id, case_id);

            CREATE TABLE IF NOT EXISTS study_progress (
                user_id INTEGER NOT NULL,
                case_id TEXT NOT NULL,
                last_slice_index INTEGER NOT NULL DEFAULT 0,
                last_label_id INTEGER,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, case_id),
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


# ---- Users ----

def create_user(full_name: str, email: str, institute: str, password_hash: str) -> dict[str, Any]:
    now = utc_now_iso()
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO users (full_name, email, institute, password_hash, disclaimer_accepted, disclaimer_accepted_at, created_at)
            VALUES (?, ?, ?, ?, 1, ?, ?)
            """,
            (full_name.strip(), email.strip().lower(), institute.strip(), password_hash, now, now),
        )
        conn.commit()
        user_id = cur.lastrowid
        row = conn.execute("SELECT id, full_name, email, institute, created_at FROM users WHERE id = ?", (user_id,)).fetchone()
        return dict(row)
    finally:
        conn.close()


def get_user_by_email(email: str) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, full_name, email, institute, disclaimer_accepted, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# ---- User Uploaded Cases (Strictly Private) ----

def create_user_case(
    case_id: str,
    user_id: int,
    title: str,
    organ: str,
    modality: str,
    original_filename: str,
    stored_filename: str,
    width: int,
    height: int,
    notes: str = "",
) -> dict[str, Any]:
    now = utc_now_iso()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO user_cases
              (id, user_id, title, organ, modality, original_filename, stored_filename, width, height, notes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (case_id, user_id, title.strip(), organ, modality, original_filename, stored_filename, width, height, notes.strip(), now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM user_cases WHERE id = ? AND user_id = ?", (case_id, user_id)).fetchone()
        return dict(row)
    finally:
        conn.close()


def list_user_cases(user_id: int) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM user_cases WHERE user_id = ? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_user_case(case_id: str, user_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM user_cases WHERE id = ? AND user_id = ?",
            (case_id, user_id),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def delete_user_case(case_id: str, user_id: int) -> dict[str, Any] | None:
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM user_cases WHERE id = ? AND user_id = ?",
            (case_id, user_id),
        ).fetchone()
        if not row:
            return None
        conn.execute("DELETE FROM manual_annotations WHERE user_id = ? AND case_id = ?", (user_id, case_id))
        conn.execute("DELETE FROM chat_messages WHERE user_id = ? AND case_id = ?", (user_id, case_id))
        conn.execute("DELETE FROM study_progress WHERE user_id = ? AND case_id = ?", (user_id, case_id))
        conn.execute("DELETE FROM user_cases WHERE id = ? AND user_id = ?", (case_id, user_id))
        conn.commit()
        return dict(row)
    finally:
        conn.close()


# ---- Manual Annotations (Per-User) ----

def add_manual_annotation(
    user_id: int,
    case_id: str,
    slice_index: int,
    shape_type: str,
    coords: dict[str, Any],
    label: str,
    note: str = "",
    color: str = "#E76F67",
) -> dict[str, Any]:
    now = utc_now_iso()
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO manual_annotations
              (user_id, case_id, slice_index, shape_type, coords_json, label, note, color, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, case_id, int(slice_index), shape_type, json.dumps(coords), label.strip(), note.strip(), color, now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM manual_annotations WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _format_annotation(row)
    finally:
        conn.close()


def list_manual_annotations(user_id: int, case_id: str, slice_index: int | None = None) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        if slice_index is None:
            rows = conn.execute(
                "SELECT * FROM manual_annotations WHERE user_id = ? AND case_id = ? ORDER BY slice_index ASC, id ASC",
                (user_id, case_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM manual_annotations WHERE user_id = ? AND case_id = ? AND slice_index = ? ORDER BY id ASC",
                (user_id, case_id, int(slice_index)),
            ).fetchall()
        return [_format_annotation(r) for r in rows]
    finally:
        conn.close()


def delete_manual_annotation(user_id: int, annotation_id: int) -> bool:
    conn = get_connection()
    try:
        cur = conn.execute(
            "DELETE FROM manual_annotations WHERE id = ? AND user_id = ?",
            (int(annotation_id), user_id),
        )
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def _format_annotation(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["coords"] = json.loads(d.pop("coords_json", "{}"))
    return d


# ---- Chat History (Per-User, Per-Case) ----

def add_chat_message(
    user_id: int,
    case_id: str,
    slice_index: int,
    role: str,
    content: str,
    model_used: str = "",
    image_sent: bool = False,
    error_code: str = "",
) -> dict[str, Any]:
    now = utc_now_iso()
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO chat_messages
              (user_id, case_id, slice_index, role, content, model_used, image_sent, error_code, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (user_id, case_id, int(slice_index), role, content, model_used, 1 if image_sent else 0, error_code, now),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM chat_messages WHERE id = ?", (cur.lastrowid,)).fetchone()
        res = dict(row)
        res["image_sent"] = bool(res["image_sent"])
        return res
    finally:
        conn.close()


def list_chat_messages(user_id: int, case_id: str, limit: int = 100) -> list[dict[str, Any]]:
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT * FROM chat_messages
            WHERE user_id = ? AND case_id = ?
            ORDER BY id ASC
            LIMIT ?
            """,
            (user_id, case_id, int(limit)),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["image_sent"] = bool(d["image_sent"])
            out.append(d)
        return out
    finally:
        conn.close()


def clear_chat_messages(user_id: int, case_id: str) -> int:
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM chat_messages WHERE user_id = ? AND case_id = ?", (user_id, case_id))
        conn.commit()
        return cur.rowcount
    finally:
        conn.close()


def save_study_progress(user_id: int, case_id: str, slice_index: int, label_id: int | None = None) -> None:
    now = utc_now_iso()
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO study_progress (user_id, case_id, last_slice_index, last_label_id, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(user_id, case_id) DO UPDATE SET
              last_slice_index = excluded.last_slice_index,
              last_label_id = excluded.last_label_id,
              updated_at = excluded.updated_at
            """,
            (user_id, case_id, int(slice_index), label_id, now),
        )
        conn.commit()
    finally:
        conn.close()
