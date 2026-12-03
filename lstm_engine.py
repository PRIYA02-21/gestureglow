"""
GestureGlow — LSTM Inference Engine
=====================================
Drop-in module imported by app.py.

Usage:
    from lstm_engine import LSTMEngine

    engine = LSTMEngine()          # loads model + scaler on startup
    engine.push_frame(landmarks)   # call every frame
    gesture, confidence = engine.predict()   # None if buffer not full
"""

import os, json, time
import numpy as np
import joblib

MODEL_DIR  = "models"
SEQ_LEN    = 30
NUM_FEAT   = 63          # 21 landmarks × 3

LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PHRASES = ["THANK YOU", "PLEASE", "YES", "NO", "SORRY", "HELP", "GOODBYE"]
ALL_SIGNS = LETTERS + PHRASES


class LSTMEngine:
    """
    Wraps a trained Keras LSTM model with a sliding-window frame buffer.

    The engine maintains a deque of the last SEQ_LEN landmark vectors.
    Call push_frame() every time a new hand landmark vector is extracted,
    then call predict() to get a (gesture, confidence) pair.

    If the model file is missing it silently falls back (returns None).
    """

    def __init__(self,
                 model_path:  str  = None,
                 scaler_path: str  = None,
                 label_path:  str  = None,
                 min_confidence: float = 0.80):

        self.min_confidence = min_confidence
        self.ready          = False
        self._buffer        = []         # list of np.array (63,)
        self._label_map     = {}         # str → int
        self._inv_label     = {}         # int → str
        self._model         = None
        self._scaler        = None

        # Resolve default paths
        model_path  = model_path  or os.path.join(MODEL_DIR, "lstm_best.h5")
        scaler_path = scaler_path or os.path.join(MODEL_DIR, "scaler.pkl")
        label_path  = label_path  or os.path.join(MODEL_DIR, "label_map.json")

        if not os.path.exists(model_path):
            print(f"⚠️  LSTMEngine: model not found at '{model_path}'. "
                  f"Running without LSTM — geometry engine only.")
            return

        try:
            # Lazy import so app.py doesn't crash if TF isn't installed
            import tensorflow as tf
            self._model  = tf.keras.models.load_model(model_path)
            self._scaler = joblib.load(scaler_path)

            with open(label_path) as f:
                self._label_map = json.load(f)
            self._inv_label = {v: k for k, v in self._label_map.items()}

            # Warm-up pass so first real inference is fast
            dummy = np.zeros((1, SEQ_LEN, NUM_FEAT), dtype=np.float32)
            self._model.predict(dummy, verbose=0)

            self.ready = True
            print(f"✅  LSTMEngine ready — {len(self._label_map)} classes, "
                  f"min_conf={min_confidence}")
        except Exception as e:
            print(f"❌  LSTMEngine failed to load: {e}")

    # ── public API ───────────────────────────────────────────────────────────

    def push_frame(self, landmarks: np.ndarray):
        """
        Add one frame's landmark vector (shape 63,) to the sliding window.
        Older frames are dropped when the buffer exceeds SEQ_LEN.
        """
        if landmarks is None or len(landmarks) != NUM_FEAT:
            return
        self._buffer.append(landmarks.astype(np.float32))
        if len(self._buffer) > SEQ_LEN:
            self._buffer.pop(0)

    def predict(self) -> tuple:
        """
        Returns (gesture_str, confidence_float) or (None, 0.0).
        Requires the buffer to be full (SEQ_LEN frames).
        """
        if not self.ready or len(self._buffer) < SEQ_LEN:
            return None, 0.0

        seq    = np.array(self._buffer, dtype=np.float32)   # (30, 63)
        scaled = self._scaler.transform(seq)                 # normalise
        inp    = scaled[np.newaxis, ...]                     # (1, 30, 63)

        probs  = self._model.predict(inp, verbose=0)[0]      # (num_classes,)
        cls_id = int(np.argmax(probs))
        conf   = float(probs[cls_id])

        if conf < self.min_confidence:
            return None, conf

        label = self._inv_label.get(cls_id)
        return label, conf

    def clear(self):
        """Reset the frame buffer (e.g. between signing attempts)."""
        self._buffer.clear()

    @property
    def buffer_fill(self) -> float:
        """0.0 → 1.0  how full the window is."""
        return len(self._buffer) / SEQ_LEN

    # ── class-level helpers ──────────────────────────────────────────────────

    @staticmethod
    def landmarks_from_mediapipe(hand_landmarks) -> np.ndarray:
        """
        Convert a MediaPipe hand_landmarks object → flat (63,) array.
        Call this inside your existing recognizer loop.
        """
        return np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32
        ).flatten()