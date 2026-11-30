"""Persistence helpers for Phase 2 catalogue snapshots (same SQLite database)."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from database import DB_PATH


@contextmanager
def _connection():
    """Open a SQLite connection and always commit/rollback and close it.

    sqlite3.Connection's context manager handles transactions, but does not
    close the connection. Explicitly closing is important on Windows, where
    an open connection can prevent TemporaryDirectory cleanup.
    """
    con = sqlite3.connect(DB_PATH)
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def init_snapshot_store():
    with _connection() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS phase2_catalogue_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL,
            created_at TEXT NOT NULL,
            product_count INTEGER NOT NULL,
            product_ids_json TEXT NOT NULL DEFAULT '[]',
            stock_values_json TEXT NOT NULL,
            catalogue_json TEXT NOT NULL DEFAULT '[]'
        )""")
        columns = {row[1] for row in con.execute("PRAGMA table_info(phase2_catalogue_snapshots)")}
        if "product_ids_json" not in columns:
            con.execute("ALTER TABLE phase2_catalogue_snapshots ADD COLUMN product_ids_json TEXT NOT NULL DEFAULT '[]'")
        if "catalogue_json" not in columns:
            con.execute("ALTER TABLE phase2_catalogue_snapshots ADD COLUMN catalogue_json TEXT NOT NULL DEFAULT '[]'")


def save_catalogue_snapshot(label, stock_values, product_ids=None, product_records=None):
    init_snapshot_store()
    ids = list(product_ids) if product_ids is not None else list(range(1, len(stock_values) + 1))
    if len(ids) != len(stock_values):
        raise ValueError("Product ID and stock arrays must have the same length")
    with _connection() as con:
        cur = con.execute(
            """INSERT INTO phase2_catalogue_snapshots
               (label,created_at,product_count,product_ids_json,stock_values_json,catalogue_json)
               VALUES(?,?,?,?,?,?)""",
            (label.strip(), datetime.now(timezone.utc).isoformat(),
             len(stock_values), json.dumps([int(x) for x in ids]),
             json.dumps([int(x) for x in stock_values]),
             json.dumps(product_records or [], default=str))
        )
        return cur.lastrowid


def get_catalogue_snapshots():
    init_snapshot_store()
    with _connection() as con:
        con.row_factory = sqlite3.Row
        return [dict(r) for r in con.execute(
            "SELECT snapshot_id,label,created_at,product_count FROM phase2_catalogue_snapshots ORDER BY snapshot_id DESC"
        )]


def load_catalogue_snapshot(snapshot_id):
    init_snapshot_store()
    with _connection() as con:
        row = con.execute(
            "SELECT product_ids_json,stock_values_json,catalogue_json FROM phase2_catalogue_snapshots WHERE snapshot_id=?",
            (int(snapshot_id),)
        ).fetchone()
    if row is None:
        raise ValueError("Snapshot not found")
    return {"product_ids": json.loads(row[0]), "stock_values": json.loads(row[1]),
            "catalogue": json.loads(row[2])}
