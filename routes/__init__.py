"""
GestureGlow — Blueprint registry
==================================
Import and register every blueprint here.
app.py calls register_blueprints(app) once at startup.

To add a new feature:
  1. Create routes/my_feature.py with a Blueprint
  2. Import it here and add it to the list below
"""

from routes.core    import core_bp
from routes.recognition import recognition_bp
from routes.learn   import learn_bp


def register_blueprints(app):
    app.register_blueprint(core_bp)
    app.register_blueprint(recognition_bp, url_prefix="/api")
    app.register_blueprint(learn_bp,       url_prefix="/api/learn")