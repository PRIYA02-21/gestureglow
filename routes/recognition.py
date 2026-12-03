"""
GestureGlow — Recognition API routes
======================================
Mounted at /api by register_blueprints().

  POST /api/recognize
  POST /api/recognize-sequence
  POST /api/text-to-sign
  GET  /api/supported-gestures
"""

import base64
import time
import numpy as np

from io import BytesIO
from flask import Blueprint, request, jsonify
from PIL import Image
import cv2

from extensions import recognizer
from config import Config

recognition_bp = Blueprint("recognition", __name__)


def _decode_image(b64_str: str):
    """Decode a base64 data-url or raw base64 string into a BGR numpy frame."""
    data = b64_str.split(",")[1] if "," in b64_str else b64_str
    pil  = Image.open(BytesIO(base64.b64decode(data))).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


@recognition_bp.route("/recognize", methods=["POST"])
def recognize_gesture():
    try:
        data = request.get_json()
        if not data or "image" not in data:
            return jsonify({"error": "No image provided"}), 400

        frame = _decode_image(data["image"])
        gesture, confidence, _, engine = recognizer.recognize(frame)

        if not gesture or confidence < Config.RECOGNIZE_MIN:
            return jsonify({
                "success":     False,
                "message":     "No hand detected or confidence too low",
                "confidence":  float(confidence or 0),
                "engine_used": engine,
            })

        print(f"✅  {gesture:<14} ({confidence:.2f})  [{engine}]")
        return jsonify({
            "success":     True,
            "gesture":     gesture,
            "confidence":  float(confidence),
            "engine_used": engine,
            "timestamp":   time.strftime("%Y-%m-%d %H:%M:%S"),
        })

    except Exception as e:
        print(f"❌  /api/recognize: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@recognition_bp.route("/recognize-sequence", methods=["POST"])
def recognize_sequence():
    try:
        frames = request.get_json().get("frames", [])
        if not frames:
            return jsonify({"error": "No frames provided"}), 400

        raw = []
        for fd in frames:
            frame = _decode_image(fd)
            g, c, _, eng = recognizer.recognize(frame)
            if g and c >= Config.RECOGNIZE_MIN:
                raw.append({"gesture": g, "confidence": float(c), "engine": eng})

        deduped = []
        for r in raw:
            if not deduped or deduped[-1]["gesture"] != r["gesture"]:
                deduped.append(r)

        return jsonify({
            "success":            True,
            "gestures":           deduped,
            "sentence":           " ".join(r["gesture"] for r in deduped),
            "average_confidence": float(np.mean([r["confidence"] for r in deduped])) if deduped else 0,
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@recognition_bp.route("/text-to-sign", methods=["POST"])
def text_to_sign():
    try:
        text    = request.get_json().get("text", "").upper().strip()
        phrases = set(Config.PHRASES)
        seq     = []

        for word in text.split():
            if word in phrases:
                seq.append({"word": word, "signs": [word], "type": "gesture"})
            else:
                seq.append({"word": word,
                             "signs": [c for c in word if c.isalpha()],
                             "type": "fingerspell"})

        return jsonify({
            "success":       True,
            "sign_sequence": seq,
            "total_signs":   sum(len(s["signs"]) for s in seq),
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@recognition_bp.route("/supported-gestures")
def get_supported_gestures():
    return jsonify({
        "gestures": Config.GESTURES,
        "letters":  Config.LETTERS,
        "total":    len(Config.ALL_SIGNS),
    })