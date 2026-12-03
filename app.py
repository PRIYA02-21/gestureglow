"""
GestureGlow — Entry point
=========================
Keeps app.py to ~30 lines.
All routes live in routes/.
All ML logic lives in recognition_engine.py.
All DB logic lives in storage.py.

Run:
    python app.py
"""

from flask import Flask
from flask_cors import CORS
from extensions import db_init
from routes import register_blueprints


def create_app():
    app = Flask(__name__)
    CORS(app)

    # ── Initialise database ──────────────────────────────────────────────────
    db_init()

    # ── Register all route blueprints ────────────────────────────────────────
    register_blueprints(app)

    return app


if __name__ == "__main__":
    print("\n🚀  GestureGlow  —  http://localhost:5000")
    print("📚  Learn        —  http://localhost:5000/learn\n")
    create_app().run(debug=True, host="0.0.0.0", port=5000)