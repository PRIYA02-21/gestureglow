"""
GestureGlow — Recognition engine
==================================
Pure ML/CV logic — no Flask imports.
Imported by extensions.py which builds one shared instance.
"""

import cv2
import math
import numpy as np
import mediapipe as mp

from config import Config

try:
    from lstm_engine import LSTMEngine
    _lstm_available = True
except ImportError:
    _lstm_available = False


# ===========================================================================
# Hand geometry helpers
# ===========================================================================

class HandGeometry:
    def __init__(self, lm, handedness="Right"):
        self.lm       = lm
        self.is_right = handedness == "Right"
        self.wrist    = self._pt(0)
        self.thumb    = [self._pt(i) for i in range(1, 5)]
        self.index    = [self._pt(i) for i in range(5, 9)]
        self.middle   = [self._pt(i) for i in range(9, 13)]
        self.ring     = [self._pt(i) for i in range(13, 17)]
        self.pinky    = [self._pt(i) for i in range(17, 21)]
        self.knuckles = np.array([self._pt(5), self._pt(9), self._pt(13), self._pt(17)])

    def _pt(self, i):
        return np.array([self.lm[i].x, self.lm[i].y, self.lm[i].z])

    def finger_extended(self, fp, threshold=0.04):
        return np.linalg.norm(fp[3][:2] - self.wrist[:2]) > \
               np.linalg.norm(fp[1][:2] - self.wrist[:2]) + threshold

    def thumb_extended(self, threshold=0.04):
        tip = self.thumb[3]; mcp = self.thumb[1]; imcp = self.index[0]
        return np.linalg.norm(tip[:2] - imcp[:2]) > \
               np.linalg.norm(mcp[:2] - imcp[:2]) + threshold

    def finger_curl(self, fp):
        mcp, pip, dip, tip = fp
        v1 = pip[:2] - mcp[:2]; v2 = tip[:2] - pip[:2]
        n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
        if n1 < 1e-6 or n2 < 1e-6:
            return 0.0
        return math.acos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1)) / math.pi

    def dist(self, a, b):
        return np.linalg.norm(np.array(a)[:2] - np.array(b)[:2])

    def tips_touching(self, a, b, t=0.055):
        return self.dist(a[3], b[3]) < t

    def hand_pointing_up(self):
        return self.middle[3][1] < self.wrist[1] - 0.1

    def hand_pointing_sideways(self):
        return abs(self.middle[3][0] - self.wrist[0]) > abs(self.middle[3][1] - self.wrist[1])

    def fingers_spread(self):
        tips = [self.index[3], self.middle[3], self.ring[3], self.pinky[3]]
        s, c = 0, 0
        for i in range(len(tips)):
            for j in range(i + 1, len(tips)):
                s += self.dist(tips[i], tips[j]); c += 1
        return s / c if c else 0

    def index_hooked(self):
        return 0.3 < self.finger_curl(self.index) < 0.65

    def fingers_crossed(self):
        return self.index[3][0] > self.middle[3][0] if self.is_right \
               else self.index[3][0] < self.middle[3][0]


# ===========================================================================
# Geometry-based classifier
# ===========================================================================

class ASLClassifier:
    def classify(self, g: HandGeometry):
        ie = g.finger_extended(g.index)
        me = g.finger_extended(g.middle)
        re = g.finger_extended(g.ring)
        pe = g.finger_extended(g.pinky)
        te = g.thumb_extended()
        ic = g.finger_curl(g.index)
        mc = g.finger_curl(g.middle)
        rc = g.finger_curl(g.ring)

        if ie and me and re and pe and te and g.fingers_spread() > 0.12:  return "THANK YOU", 0.82
        if not ie and not me and not re and not pe and not te and ic > 0.6 and mc > 0.6: return "YES", 0.84
        if not ie and not me and not re and not pe and ic > 0.55 and mc > 0.55 and g.dist(g.thumb[3], g.index[0]) > 0.04: return "A", 0.88
        if ie and me and re and pe and not te and g.dist(g.index[3], g.pinky[3]) < 0.18: return "B", 0.86
        if not ie and not me and not re and not pe and 0.2 < ic < 0.65 and 0.2 < mc < 0.65 and g.dist(g.thumb[3], g.index[3]) > 0.06: return "C", 0.80
        if ie and not me and not re and not pe and g.tips_touching(g.thumb, g.middle, 0.07): return "D", 0.87
        if not ie and not me and not re and not pe and 0.4 < ic < 0.75 and 0.4 < mc < 0.75 and g.dist(g.thumb[3], g.index[0]) < 0.07: return "E", 0.79
        if me and re and pe and not ie and g.tips_touching(g.thumb, g.index, 0.065): return "F", 0.85
        if ie and not me and not re and not pe and te and g.hand_pointing_sideways() and g.dist(g.index[3], g.thumb[3]) > 0.08: return "G", 0.83
        if ie and me and not re and not pe and not te and g.dist(g.index[3], g.middle[3]) < 0.06: return "H", 0.82
        if not ie and not me and not re and pe and not te: return "I", 0.87
        if ie and me and not re and not pe and te and g.dist(g.thumb[3], g.middle[1]) < 0.09: return "K", 0.81
        if ie and not me and not re and not pe and te and g.dist(g.index[3], g.thumb[3]) > 0.12: return "L", 0.88
        if not ie and not me and not re and not pe and g.dist(g.thumb[3], g.middle[1]) < 0.06 and ic > 0.6: return "M", 0.78
        if not ie and not me and not re and not pe and g.dist(g.thumb[3], g.index[1]) < 0.06 and rc > 0.55: return "N", 0.77
        if g.tips_touching(g.thumb, g.index, 0.06) and g.tips_touching(g.thumb, g.middle, 0.07) and not pe: return "O", 0.84
        if ie and me and not re and not pe and te and not g.hand_pointing_up(): return "P", 0.79
        if ie and not me and not re and not pe and te and not g.hand_pointing_up() and not g.hand_pointing_sideways(): return "Q", 0.78
        if ie and me and not re and not pe and not te and g.fingers_crossed(): return "R", 0.84
        if not ie and not me and not re and not pe and g.dist(g.thumb[3], g.index[2]) < 0.07 and ic > 0.6: return "S", 0.83
        if not ie and not me and not re and not pe and g.dist(g.thumb[3], g.index[1]) < 0.065 and g.dist(g.thumb[3], g.middle[1]) < 0.085: return "T", 0.80
        if ie and me and not re and not pe and not te and g.dist(g.index[3], g.middle[3]) < 0.05 and not g.fingers_crossed(): return "U", 0.85
        if ie and me and not re and not pe and not te and g.dist(g.index[3], g.middle[3]) > 0.06: return "V", 0.87
        if ie and me and re and not pe and not te: return "W", 0.86
        if not me and not re and not pe and g.index_hooked(): return "X", 0.80
        if not ie and not me and not re and pe and te: return "Y", 0.87
        if ie and not me and not re and not pe and not te: return "Z", 0.75
        if ie and me and not re and not pe and g.dist(g.index[3], g.thumb[3]) < 0.06: return "NO", 0.82
        if ie and me and re and pe and not te: return "PLEASE", 0.79
        if not ie and not me and not re and not pe and not te: return "SORRY", 0.76
        if te and not ie and not me and not re and not pe: return "HELP", 0.83
        if ie and me and re and pe and g.fingers_spread() > 0.10: return "GOODBYE", 0.80
        return None, 0.0


# ===========================================================================
# Main recognizer — dual engine
# ===========================================================================

class GestureRecognizer:
    def __init__(self):
        mp_hands       = mp.solutions.hands
        self.hands     = mp_hands.Hands(
            static_image_mode        = True,
            max_num_hands            = Config.MP_MAX_HANDS,
            min_detection_confidence = Config.MP_DETECTION_CONFIDENCE,
            min_tracking_confidence  = Config.MP_TRACKING_CONFIDENCE,
        )
        self.mp_draw   = mp.solutions.drawing_utils
        self.mp_styles = mp.solutions.drawing_styles
        self.mp_hands  = mp_hands
        self.geo_clf   = ASLClassifier()
        self.lstm      = LSTMEngine(
            model_path  = Config.MODEL_PATH,
            scaler_path = Config.SCALER_PATH,
            label_path  = Config.LABEL_MAP_PATH,
            min_confidence = Config.LSTM_THRESHOLD,
        ) if _lstm_available else None

        print(f"✅  GestureRecognizer | LSTM: {'ON' if (self.lstm and self.lstm.ready) else 'OFF'}")

    # ── Internal helpers ────────────────────────────────────────────────────

    def _get_hand_data(self, image):
        rgb     = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        if not results.multi_hand_landmarks:
            return None, None, None, None
        hand_lm    = results.multi_hand_landmarks[0]
        handedness = results.multi_handedness[0].classification[0].label \
                     if results.multi_handedness else "Right"
        lm_vec = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_lm.landmark], dtype=np.float32
        ).flatten()
        return hand_lm.landmark, handedness, results, lm_vec

    # ── Public API ──────────────────────────────────────────────────────────

    def recognize(self, frame):
        """
        Returns: (gesture | None, confidence, annotated_frame, engine_used)
        engine_used: 'lstm' | 'geometry' | None
        """
        landmarks, handedness, results, lm_vec = self._get_hand_data(frame)
        annotated = frame.copy()

        if landmarks is None:
            if self.lstm:
                self.lstm.clear()
            return None, 0.0, annotated, None

        # Feed LSTM
        lstm_gesture, lstm_conf = None, 0.0
        if self.lstm and self.lstm.ready:
            self.lstm.push_frame(lm_vec)
            lstm_gesture, lstm_conf = self.lstm.predict()

        # Geometry engine
        geo = HandGeometry(landmarks, handedness)
        geo_gesture, geo_conf = self.geo_clf.classify(geo)

        # Decision
        if lstm_gesture and lstm_conf >= Config.LSTM_THRESHOLD:
            gesture, confidence, engine = lstm_gesture, lstm_conf, "lstm"
        elif geo_gesture and geo_conf >= Config.GEO_THRESHOLD:
            gesture, confidence, engine = geo_gesture, geo_conf, "geometry"
        elif lstm_gesture:
            gesture, confidence, engine = lstm_gesture, lstm_conf, "lstm"
        else:
            gesture, confidence, engine = None, 0.0, None

        # Draw landmarks
        if results and results.multi_hand_landmarks:
            for hlm in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    annotated, hlm, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_styles.get_default_hand_landmarks_style(),
                    self.mp_styles.get_default_hand_connections_style(),
                )

        return gesture, confidence, annotated, engine

    def __del__(self):
        if hasattr(self, "hands"):
            self.hands.close()