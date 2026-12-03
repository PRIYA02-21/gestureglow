"""
GestureGlow — Core routes
===========================
Serves HTML pages and the health/engine-status API endpoints.
"""

from flask import Blueprint, render_template, jsonify
from extensions import recognizer
from config import Config

core_bp = Blueprint("core", __name__)


@core_bp.route("/")
def home():
    return render_template("index.html")


@core_bp.route("/learn")
def learn_page():
    return render_template("learn.html")


@core_bp.route("/api/health")
def health_check():
    lstm_ready = bool(recognizer.lstm and recognizer.lstm.ready)
    return jsonify({
        "status":          "healthy",
        "version":         Config.VERSION,
        "geometry_engine": True,
        "lstm_engine":     lstm_ready,
        "signs_supported": len(Config.ALL_SIGNS),
    })


@core_bp.route("/api/engine-status")
def engine_status():
    lstm = recognizer.lstm
    return jsonify({
        "geometry": {
            "active": True,
            "signs":  len(Config.ALL_SIGNS),
        },
        "lstm": {
            "active":         bool(lstm and lstm.ready),
            "buffer_fill":    round(lstm.buffer_fill, 2) if lstm else 0,
            "min_confidence": lstm.min_confidence if lstm else None,
            "model_path":     Config.MODEL_PATH,
        },
    })


@core_bp.route("/api/test")
def test_mediapipe():
    import numpy as np
    try:
        recognizer.recognize(np.zeros((480, 640, 3), dtype=np.uint8))
        return jsonify({"mediapipe_working": True, "test_passed": True})
    except Exception as e:
        return jsonify({"mediapipe_working": False, "error": str(e)}), 500