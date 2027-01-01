# src/database/db.py
"""The SQLite database of sample businesses, their GST returns and their bank entries.

Build it from the project folder:

    python src/data_pipeline/generate_synthetic_data.py

The SQL is in .sql files next to this one: schema.sql creates the tables, and queries/ has
one file for each question the dashboard asks.
"""
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parents[2] / "data" / "msme.db"
SQL_DIR = Path(__file__).resolve().parent
BUILD_COMMAND = "python src/data_pipeline/generate_synthetic_data.py"
DATA_VERSION = 2  # Raise it when the sample data changes, so that nobody goes on with an old copy


class DatabaseNotBuilt(Exception):
    """The database file doesn't exist yet, or is from an older version of this project."""


def connect(db_path=DB_PATH) -> sqlite3.Connection:
    """Opens the database read-only, so nothing that answers visitors can change the data."""
    if not Path(db_path).exists():
        raise DatabaseNotBuilt(f"Sample data not found. Run: {BUILD_COMMAND}")
    connection = sqlite3.connect(f"{Path(db_path).resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    if connection.execute("PRAGMA user_version").fetchone()[0] != DATA_VERSION:
        connection.close()
        raise DatabaseNotBuilt(f"The sample data is from an older version of this project. Run: {BUILD_COMMAND}")
    return connection


# ── Building ───────────────────────────────────────────────────────
def _insert(connection, table: str, rows: list[dict]):
    if not rows:
        return
    columns = list(rows[0])
    placeholders = ", ".join(f":{column}" for column in columns)
    connection.executemany(
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({placeholders})", rows
    )


def build_database(businesses: list[dict], gst_returns: list[dict],
                   bank_transactions: list[dict], db_path=DB_PATH):
    """Creates the database from scratch, replacing any earlier one.

    It is built in a temporary file and moved into place at the end, so a failed build
    never leaves a half-filled database behind.
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = db_path.with_suffix(".building")
    temporary.unlink(missing_ok=True)

    try:
        with closing(sqlite3.connect(temporary)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript((SQL_DIR / "schema.sql").read_text(encoding="utf-8"))
            connection.execute(f"PRAGMA user_version = {DATA_VERSION}")
            with connection:  # One transaction: either every row is saved or none is
                _insert(connection, "businesses", businesses)
                _insert(connection, "gst_returns", gst_returns)
                _insert(connection, "bank_transactions", bank_transactions)
        os.replace(temporary, db_path)
    finally:
        temporary.unlink(missing_ok=True)


# ── Reading ────────────────────────────────────────────────────────
def list_businesses(db_path=DB_PATH) -> list[dict]:
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            """SELECT business_id, name, industry, gstin, state, registration_year,
                      monthly_revenue_base,
                      monthly_revenue_base * 12 AS annual_revenue_estimate,
                      business_size, gst_registered, created_at
               FROM businesses
               ORDER BY business_id"""
        ).fetchall()
    # SQLite has no true/false type, so turn 1 and 0 back into True and False.
    return [{**dict(row), "gst_registered": bool(row["gst_registered"])} for row in rows]


def get_business(business_id: str, db_path=DB_PATH) -> dict | None:
    for business in list_businesses(db_path):
        if business["business_id"] == business_id:
            return business
    return None


def get_gst_returns(business_id: str, last: int = None, db_path=DB_PATH) -> list[dict]:
    """A business's GST returns, oldest first. Pass last=6 for only the six most recent."""
    with closing(connect(db_path)) as connection:
        rows = connection.execute(
            """SELECT * FROM (
                   SELECT * FROM gst_return_details
                   WHERE business_id = :business_id
                   ORDER BY period_start DESC
                   LIMIT :last
               )
               ORDER BY period_start""",
            {"business_id": business_id, "last": -1 if last is None else last},  # -1 means no limit
        ).fetchall()
    return [{**dict(row), "filed_on_time": bool(row["filed_on_time"])} for row in rows]


def load_query(name: str) -> str:
    """The SQL text of one file in queries/, for example load_query("monthly_sales")."""
    return (SQL_DIR / "queries" / f"{name}.sql").read_text(encoding="utf-8")


def run_query(name: str, business_id: str = None, db_path=DB_PATH, **filters) -> pd.DataFrame:
    """
    Runs one file in queries/ and returns the result as a table. Everything in filters goes in as a
    value, never as SQL. from_month and to_month, such as "2023-04", cover all months if they're left out.
    """
    values = {"business_id": business_id, "from_month": "0000-01", "to_month": "9999-12", **filters}
    with closing(connect(db_path)) as connection:
        cursor = connection.execute(load_query(name), values)
        columns = [column[0] for column in cursor.description]
        return pd.DataFrame([tuple(row) for row in cursor], columns=columns)
