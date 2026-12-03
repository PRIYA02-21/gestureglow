"""
GestureGlow — Learning Module Storage
======================================
SQLite-backed persistence for flashcard progress, quiz stats, XP, and badges.
No external dependencies beyond Python stdlib + sqlite3.

Tables:
  letter_progress  — per-letter mastery, seen count, correct count
  user_stats       — global XP, streak, badges (JSON), study time
"""

import sqlite3
import json
import os
from datetime import datetime

DB_PATH = "gestureglow.db"


def get_db():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db


def init_db():
    """Create tables if they don't exist. Safe to call on every startup."""
    db = get_db()
    db.executescript("""
        CREATE TABLE IF NOT EXISTS letter_progress (
            user_id      TEXT    NOT NULL DEFAULT 'default',
            letter       TEXT    NOT NULL,
            mastery      INTEGER NOT NULL DEFAULT 0,
            seen         INTEGER NOT NULL DEFAULT 0,
            correct      INTEGER NOT NULL DEFAULT 0,
            last_seen    TEXT,
            PRIMARY KEY (user_id, letter)
        );

        CREATE TABLE IF NOT EXISTS user_stats (
            user_id      TEXT    PRIMARY KEY DEFAULT 'default',
            xp           INTEGER NOT NULL DEFAULT 0,
            streak       INTEGER NOT NULL DEFAULT 0,
            best_streak  INTEGER NOT NULL DEFAULT 0,
            quiz_correct INTEGER NOT NULL DEFAULT 0,
            quiz_total   INTEGER NOT NULL DEFAULT 0,
            fc_reviewed  INTEGER NOT NULL DEFAULT 0,
            study_mins   INTEGER NOT NULL DEFAULT 0,
            badges       TEXT    NOT NULL DEFAULT '[]',
            last_active  TEXT
        );
    """)
    db.commit()
    db.close()
    print("✅  gestureglow.db initialised")


# ── Letter progress ──────────────────────────────────────────────────────────

def save_letter(letter: str, mastery: int, correct_delta: int = 0, user_id: str = 'default'):
    """Upsert one letter's mastery + increment seen/correct counters."""
    db = get_db()
    db.execute("""
        INSERT INTO letter_progress (user_id, letter, mastery, seen, correct, last_seen)
        VALUES (?, ?, ?, 1, ?, ?)
        ON CONFLICT(user_id, letter) DO UPDATE SET
            mastery   = excluded.mastery,
            seen      = seen + 1,
            correct   = correct + excluded.correct,
            last_seen = excluded.last_seen
    """, (user_id, letter, max(0, min(100, mastery)), correct_delta, datetime.utcnow().isoformat()))
    db.commit()
    db.close()


def load_all_letters(user_id: str = 'default') -> dict:
    """Return {letter: {mastery, seen, correct, last_seen}} for all stored letters."""
    db = get_db()
    rows = db.execute(
        "SELECT * FROM letter_progress WHERE user_id = ?", (user_id,)
    ).fetchall()
    db.close()
    return {r['letter']: dict(r) for r in rows}


# ── User stats ───────────────────────────────────────────────────────────────

def save_stats(
    xp: int,
    streak: int,
    badges: list,
    quiz_correct: int = 0,
    quiz_total: int = 0,
    fc_reviewed: int = 0,
    study_mins: int = 0,
    user_id: str = 'default'
):
    """Upsert global stats. best_streak is monotonically increasing."""
    db = get_db()
    db.execute("""
        INSERT INTO user_stats
            (user_id, xp, streak, best_streak, quiz_correct, quiz_total,
             fc_reviewed, study_mins, badges, last_active)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(user_id) DO UPDATE SET
            xp           = excluded.xp,
            streak       = excluded.streak,
            best_streak  = MAX(best_streak, excluded.streak),
            quiz_correct = excluded.quiz_correct,
            quiz_total   = excluded.quiz_total,
            fc_reviewed  = excluded.fc_reviewed,
            study_mins   = excluded.study_mins,
            badges       = excluded.badges,
            last_active  = excluded.last_active
    """, (
        user_id, xp, streak, streak,
        quiz_correct, quiz_total, fc_reviewed, study_mins,
        json.dumps(badges), datetime.utcnow().isoformat()
    ))
    db.commit()
    db.close()


def load_stats(user_id: str = 'default') -> dict:
    """Return stats dict (safe defaults if no row yet)."""
    db = get_db()
    row = db.execute(
        "SELECT * FROM user_stats WHERE user_id = ?", (user_id,)
    ).fetchone()
    db.close()
    if not row:
        return {
            "xp": 0, "streak": 0, "best_streak": 0,
            "quiz_correct": 0, "quiz_total": 0,
            "fc_reviewed": 0, "study_mins": 0,
            "badges": []
        }
    d = dict(row)
    d['badges'] = json.loads(d.get('badges', '[]'))
    return d