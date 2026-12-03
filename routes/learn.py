"""
GestureGlow — Learning module API routes
==========================================
Mounted at /api/learn by register_blueprints().

  GET  /api/learn/progress
  POST /api/learn/progress
  POST /api/learn/stats
  GET  /api/learn/leaderboard
"""

from flask import Blueprint, request, jsonify

try:
    from storage import save_letter, load_all_letters, save_stats, load_stats
    _storage_ok = True
except ImportError:
    _storage_ok = False

learn_bp = Blueprint("learn", __name__)


@learn_bp.route("/progress", methods=["GET"])
def get_progress():
    if not _storage_ok:
        return jsonify({"progress": {}, "stats": {}, "storage": False})
    return jsonify({
        "progress": load_all_letters(),
        "stats":    load_stats(),
        "storage":  True,
    })


@learn_bp.route("/progress", methods=["POST"])
def post_progress():
    try:
        data   = request.get_json()
        letter = data.get("letter", "").upper()
        if letter and _storage_ok:
            save_letter(
                letter,
                int(data.get("mastery", 0)),
                int(data.get("correct_delta", 0)),
            )
        return jsonify({"saved": True})
    except Exception as e:
        return jsonify({"saved": False, "error": str(e)}), 500


@learn_bp.route("/stats", methods=["POST"])
def post_stats():
    try:
        d = request.get_json()
        if _storage_ok:
            save_stats(
                xp           = int(d.get("xp", 0)),
                streak       = int(d.get("streak", 0)),
                badges       = d.get("badges", []),
                quiz_correct = int(d.get("quiz_correct", 0)),
                quiz_total   = int(d.get("quiz_total", 0)),
                fc_reviewed  = int(d.get("fc_reviewed", 0)),
                study_mins   = int(d.get("study_mins", 0)),
            )
        return jsonify({"saved": True})
    except Exception as e:
        return jsonify({"saved": False, "error": str(e)}), 500


@learn_bp.route("/leaderboard")
def get_leaderboard():
    stats   = load_stats()   if _storage_ok else {}
    letters = load_all_letters() if _storage_ok else {}
    return jsonify({"leaderboard": [{
        "rank":   1,
        "name":   "You",
        "xp":     stats.get("xp", 0),
        "streak": stats.get("streak", 0),
        "known":  sum(1 for v in letters.values() if v.get("mastery", 0) >= 75),
    }]})