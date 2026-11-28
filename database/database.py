"""
database/database.py - All SQLite operations for TweetSense.

Two tables:
    users        (id, username, email, full_name, password_hash, created_at)
    predictions  (id, user_id, tweet, sentiment, confidence,
                  prob_positive, prob_negative, created_at)

Every prediction query filters by user_id, so users never see each other's data.
Timestamps are stored in UTC and converted to config.TIMEZONE only for display.
"""
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

import pandas as pd

import config

PREDICTION_COLUMNS = [
    "id", "tweet", "sentiment", "confidence",
    "prob_positive", "prob_negative", "created_at",
]


def get_connection():
    """Open a new connection (one per operation keeps Streamlit threads safe)."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def init_db():
    """Create the tables if they do not exist yet (safe to call on every start)."""
    with closing(get_connection()) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email         TEXT NOT NULL UNIQUE COLLATE NOCASE,
                full_name     TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                created_at    TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id       INTEGER NOT NULL,
                tweet         TEXT NOT NULL,
                sentiment     TEXT NOT NULL CHECK (sentiment IN ('Positive', 'Negative')),
                confidence    REAL,
                prob_positive REAL,
                prob_negative REAL,
                created_at    TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_predictions_user
                ON predictions (user_id, created_at);
            """
        )


# ----------------------------------------------------------------------------
# Users
# ----------------------------------------------------------------------------
def create_user(username, email, full_name, password_hash):
    """Insert a new user. Raises sqlite3.IntegrityError if username/email exist."""
    with closing(get_connection()) as conn, conn:
        cur = conn.execute(
            "INSERT INTO users (username, email, full_name, password_hash, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (username, email, full_name, password_hash, _utc_now()),
        )
        return cur.lastrowid


def get_user_by_login(identifier):
    """Find a user by username OR email (case-insensitive). Returns dict or None."""
    with closing(get_connection()) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username = ? OR email = ?",
            (identifier, identifier),
        ).fetchone()
    return dict(row) if row else None


def username_exists(username):
    with closing(get_connection()) as conn:
        return conn.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone() is not None


def email_exists(email):
    with closing(get_connection()) as conn:
        return conn.execute(
            "SELECT 1 FROM users WHERE email = ?", (email,)
        ).fetchone() is not None


# ----------------------------------------------------------------------------
# Predictions
# ----------------------------------------------------------------------------
def add_prediction(user_id, tweet, result):
    """Store one prediction. `result` is the dict from utils.prediction."""
    with closing(get_connection()) as conn, conn:
        conn.execute(
            "INSERT INTO predictions "
            "(user_id, tweet, sentiment, confidence, prob_positive, prob_negative, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                tweet,
                result["label"],
                result.get("confidence"),
                result.get("prob_positive"),
                result.get("prob_negative"),
                _utc_now(),
            ),
        )


def _escape_like(text):
    """Escape % and _ so a user's search text is matched literally."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def get_predictions_df(user_id, search="", sentiment="All", limit=None):
    """
    Return the user's predictions (newest first) as a DataFrame.

    Extra columns added for the UI:
        created_local    - timezone-converted datetime (naive, for plotting)
        created_display  - friendly string such as '28 Nov 2026, 03:45 PM'
    """
    query = (
        "SELECT id, tweet, sentiment, confidence, prob_positive, prob_negative, created_at "
        "FROM predictions WHERE user_id = ?"
    )
    params = [user_id]

    if search and search.strip():
        query += " AND tweet LIKE ? ESCAPE '\\'"
        params.append(f"%{_escape_like(search.strip())}%")
    if sentiment in (config.POSITIVE, config.NEGATIVE):
        query += " AND sentiment = ?"
        params.append(sentiment)

    query += " ORDER BY created_at DESC, id DESC"
    if limit:
        query += " LIMIT ?"
        params.append(int(limit))

    with closing(get_connection()) as conn:
        rows = conn.execute(query, params).fetchall()

    df = pd.DataFrame([dict(r) for r in rows], columns=PREDICTION_COLUMNS)
    # Make sure numeric columns are real floats (NULL -> NaN) even if all are NULL.
    for column in ("confidence", "prob_positive", "prob_negative"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return _add_local_time(df)


def _add_local_time(df):
    """Add created_local / created_display columns (handles empty frames)."""
    if df.empty:
        df["created_local"] = pd.Series(dtype="datetime64[ns]")
        df["created_display"] = pd.Series(dtype="object")
        return df

    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo(config.TIMEZONE)
    except Exception:           # tzdata missing -> fall back to UTC
        tz = timezone.utc

    utc_times = pd.to_datetime(df["created_at"], utc=True)
    df["created_local"] = utc_times.dt.tz_convert(tz).dt.tz_localize(None)
    df["created_display"] = df["created_local"].dt.strftime("%d %b %Y, %I:%M %p")
    return df


def count_predictions(user_id):
    with closing(get_connection()) as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE user_id = ?", (user_id,)
        ).fetchone()[0]


def clear_predictions(user_id):
    """Delete ALL predictions of this user only. Returns the number deleted."""
    with closing(get_connection()) as conn, conn:
        cur = conn.execute("DELETE FROM predictions WHERE user_id = ?", (user_id,))
        return cur.rowcount
