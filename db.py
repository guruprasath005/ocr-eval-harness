"""
Database layer for the OCR evaluation harness.

Everything the tool does is recorded here in a single SQLite file (ocr_eval.db).
SQLite is chosen deliberately: zero-config, cross-platform (Windows/Mac/Linux),
and the whole evaluation history lives in one portable file you can back up or
copy anywhere.

Schema
------
documents  : one case sheet  (e.g. "Case Sheet 1")
pages      : one page of a document = one image + its ground-truth text
ocr_runs   : one execution of a model over a page, with all metrics recorded
configs    : reusable endpoint presets (so you don't retype endpoint/model)
"""

import sqlite3
import os
from datetime import datetime, timezone

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_eval.db")


def _now():
    return datetime.now(timezone.utc).isoformat()


def get_conn():
    # timeout: wait (not fail) if the file is briefly locked by another write.
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    notes       TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pages (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id       INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page_number       INTEGER NOT NULL,
    image_filename    TEXT NOT NULL,      -- stored file name under uploads/
    original_name     TEXT DEFAULT '',    -- name of file as uploaded
    ground_truth_text TEXT DEFAULT '',
    created_at        TEXT NOT NULL,
    UNIQUE(document_id, page_number)
);

CREATE TABLE IF NOT EXISTS ocr_runs (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    page_id           INTEGER NOT NULL REFERENCES pages(id) ON DELETE CASCADE,
    -- what did the OCR
    api_type          TEXT NOT NULL,      -- 'openai' | 'ollama'
    endpoint          TEXT NOT NULL,
    model             TEXT NOT NULL,
    prompt            TEXT DEFAULT '',
    -- what came back
    ocr_text          TEXT DEFAULT '',
    status            TEXT NOT NULL,       -- 'ok' | 'error'
    error             TEXT DEFAULT '',
    latency_ms        INTEGER DEFAULT 0,
    -- metrics vs ground truth
    cer               REAL,                -- character error rate
    wer               REAL,                -- word error rate
    char_accuracy     REAL,                -- 1 - CER (clamped >= 0)
    word_accuracy     REAL,                -- 1 - WER (clamped >= 0)
    edit_distance_char INTEGER,
    edit_distance_word INTEGER,
    ref_char_len      INTEGER,
    ref_word_len      INTEGER,
    hyp_char_len      INTEGER,
    hyp_word_len      INTEGER,
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS configs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE,
    api_type    TEXT NOT NULL,
    endpoint    TEXT NOT NULL,
    model       TEXT NOT NULL,
    prompt      TEXT DEFAULT '',
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pages_doc  ON pages(document_id);
CREATE INDEX IF NOT EXISTS idx_runs_page  ON ocr_runs(page_id);
"""


def init_db():
    conn = get_conn()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


# ---------- documents ----------

def create_document(name, notes=""):
    conn = get_conn()
    cur = conn.execute(
        "INSERT INTO documents(name, notes, created_at) VALUES (?,?,?)",
        (name, notes, _now()),
    )
    conn.commit()
    doc_id = cur.lastrowid
    conn.close()
    return doc_id


def list_documents():
    conn = get_conn()
    rows = conn.execute(
        """SELECT d.*, COUNT(p.id) AS page_count
           FROM documents d LEFT JOIN pages p ON p.document_id = d.id
           GROUP BY d.id ORDER BY d.created_at DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def delete_document(doc_id):
    conn = get_conn()
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()


# ---------- pages ----------

def upsert_page(document_id, page_number, image_filename, original_name, ground_truth_text):
    """Insert a page, or update it if that (document, page_number) already exists."""
    conn = get_conn()
    existing = conn.execute(
        "SELECT id FROM pages WHERE document_id=? AND page_number=?",
        (document_id, page_number),
    ).fetchone()
    if existing:
        conn.execute(
            """UPDATE pages SET image_filename=?, original_name=?, ground_truth_text=?
               WHERE id=?""",
            (image_filename, original_name, ground_truth_text, existing["id"]),
        )
        page_id = existing["id"]
    else:
        cur = conn.execute(
            """INSERT INTO pages(document_id, page_number, image_filename,
                                 original_name, ground_truth_text, created_at)
               VALUES (?,?,?,?,?,?)""",
            (document_id, page_number, image_filename, original_name,
             ground_truth_text, _now()),
        )
        page_id = cur.lastrowid
    conn.commit()
    conn.close()
    return page_id


def update_ground_truth(page_id, text):
    conn = get_conn()
    conn.execute("UPDATE pages SET ground_truth_text=? WHERE id=?", (text, page_id))
    conn.commit()
    conn.close()


def list_pages(document_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM pages WHERE document_id=? ORDER BY page_number",
        (document_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_page(page_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM pages WHERE id=?", (page_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def delete_page(page_id):
    conn = get_conn()
    conn.execute("DELETE FROM pages WHERE id=?", (page_id,))
    conn.commit()
    conn.close()


# ---------- ocr runs ----------

def insert_run(run):
    conn = get_conn()
    cols = ",".join(run.keys())
    ph = ",".join("?" for _ in run)
    cur = conn.execute(
        f"INSERT INTO ocr_runs({cols}, created_at) VALUES ({ph}, ?)",
        (*run.values(), _now()),
    )
    conn.commit()
    run_id = cur.lastrowid
    conn.close()
    return run_id


def list_runs(page_id):
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM ocr_runs WHERE page_id=? ORDER BY created_at DESC",
        (page_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_run(run_id):
    conn = get_conn()
    row = conn.execute("SELECT * FROM ocr_runs WHERE id=?", (run_id,)).fetchone()
    conn.close()
    return dict(row) if row else None


def document_leaderboard(document_id):
    """Average metrics per model across all pages of a document."""
    conn = get_conn()
    rows = conn.execute(
        """SELECT r.model, r.api_type,
                  COUNT(*) AS runs,
                  AVG(r.cer) AS avg_cer,
                  AVG(r.wer) AS avg_wer,
                  AVG(r.char_accuracy) AS avg_char_acc,
                  AVG(r.word_accuracy) AS avg_word_acc,
                  AVG(r.latency_ms) AS avg_latency
           FROM ocr_runs r JOIN pages p ON p.id = r.page_id
           WHERE p.document_id=? AND r.status='ok'
           GROUP BY r.model, r.api_type
           ORDER BY avg_char_acc DESC""",
        (document_id,),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


# ---------- configs ----------

def save_config(name, api_type, endpoint, model, prompt):
    conn = get_conn()
    conn.execute(
        """INSERT INTO configs(name, api_type, endpoint, model, prompt, created_at)
           VALUES (?,?,?,?,?,?)
           ON CONFLICT(name) DO UPDATE SET
             api_type=excluded.api_type, endpoint=excluded.endpoint,
             model=excluded.model, prompt=excluded.prompt""",
        (name, api_type, endpoint, model, prompt, _now()),
    )
    conn.commit()
    conn.close()


def list_configs():
    conn = get_conn()
    rows = conn.execute("SELECT * FROM configs ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]
