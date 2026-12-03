"""
GestureGlow — Shared singletons
=================================
The GestureRecognizer is expensive to construct (loads MediaPipe + LSTM).
We build it once here so every blueprint imports the same instance.

Usage in any route file:
    from extensions import recognizer
"""

from recognition_engine import GestureRecognizer
from storage import init_db


# ── Single recognizer instance for the whole app ─────────────────────────────
recognizer = GestureRecognizer()


def db_init():
    """Called once at startup from create_app()."""
    init_db()