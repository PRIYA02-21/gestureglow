"""
GestureGlow — Central configuration
=====================================
All thresholds, paths, and toggles in one place.
Import this anywhere with:  from config import Config
"""

import os


class Config:
    # ── Inference thresholds ─────────────────────────────────────────────────
    LSTM_THRESHOLD   = 0.80   # min confidence to trust LSTM result
    GEO_THRESHOLD    = 0.75   # min confidence for geometry fallback
    RECOGNIZE_MIN    = 0.70   # min confidence returned to the frontend

    # ── Model paths ──────────────────────────────────────────────────────────
    MODEL_DIR        = "models"
    MODEL_PATH       = os.path.join(MODEL_DIR, "lstm_best.h5")
    SCALER_PATH      = os.path.join(MODEL_DIR, "scaler.pkl")
    LABEL_MAP_PATH   = os.path.join(MODEL_DIR, "label_map.json")

    # ── Database ─────────────────────────────────────────────────────────────
    DB_PATH          = "gestureglow.db"

    # ── MediaPipe ────────────────────────────────────────────────────────────
    MP_MAX_HANDS            = 1
    MP_DETECTION_CONFIDENCE = 0.65
    MP_TRACKING_CONFIDENCE  = 0.65

    # ── Sign labels ──────────────────────────────────────────────────────────
    LETTERS  = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    PHRASES  = ["THANK YOU", "PLEASE", "YES", "NO", "SORRY", "HELP", "GOODBYE"]
    GESTURES = ["LOVE", "FAMILY"] + PHRASES
    ALL_SIGNS = LETTERS + PHRASES

    # ── App metadata ─────────────────────────────────────────────────────────
    VERSION  = "3.2.0"