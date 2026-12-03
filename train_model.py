"""
GestureGlow — LSTM Training Pipeline  (Complete Guide)
=======================================================
Three-phase pipeline:
  Phase 1 — Collect  : record webcam landmark sequences per sign
  Phase 2 — Train    : build and train the LSTM model
  Phase 3 — Evaluate : confusion matrix + per-class accuracy

Quick start:
  pip install tensorflow mediapipe opencv-python scikit-learn numpy joblib

  # Collect 30 sequences for every sign (one at a time, press ENTER between each)
  python train_model.py collect-all --sequences 30

  # Or collect for a single sign
  python train_model.py collect --sign A --sequences 30

  # Train once you have data for at least a few signs
  python train_model.py train

  # Evaluate trained model
  python train_model.py eval

Directory layout produced:
  data/
    sequences/
      A/   seq_0000.npy … seq_0029.npy   ← each file is shape (30, 63)
      B/   …
      YES/ …
  models/
    lstm_best.h5      ← best val_accuracy checkpoint
    lstm_final.h5     ← model after all epochs
    scaler.pkl        ← StandardScaler fitted on training data
    label_map.json    ← {"A": 0, "B": 1, …, "YES": 26, …}
"""

import os, sys, json, argparse
import numpy as np
import cv2
import mediapipe as mp
import joblib

# ── Sign labels ──────────────────────────────────────────────────────────────
# 26 ASL letters + 7 common phrases = 33 total classes
LETTERS   = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
PHRASES   = ["THANK YOU", "PLEASE", "YES", "NO", "SORRY", "HELP", "GOODBYE"]
ALL_SIGNS = LETTERS + PHRASES

# ── Sequence parameters ──────────────────────────────────────────────────────
# SEQ_LEN = 30  → model sees 30 consecutive frames (~1 second at 30 fps)
# NUM_FEAT = 63 → 21 hand landmarks × 3 coordinates (x, y, z)
SEQ_LEN     = 30
NUM_FEAT    = 63
NUM_CLASSES = len(ALL_SIGNS)   # 33

DATA_DIR  = "data"
SEQ_DIR   = os.path.join(DATA_DIR, "sequences")
MODEL_DIR = "models"


# ============================================================================
# MEDIAPIPE HELPERS
# ============================================================================

def make_hands(static=True):
    """
    Create a MediaPipe Hands detector.
    static=True  → use for still images (no tracking between frames)
    static=False → use for video (faster, uses previous frame to init)
    """
    mp_hands = mp.solutions.hands
    return mp_hands.Hands(
        static_image_mode       = static,
        max_num_hands           = 1,        # single hand only
        min_detection_confidence= 0.6,
        min_tracking_confidence = 0.6,
    )


def extract_landmarks(frame, hands) -> np.ndarray | None:
    """
    Run MediaPipe on one BGR frame and return a flat (63,) float32 array.

    The 63 values are: [x0,y0,z0, x1,y1,z1, … x20,y20,z20]
    Coordinates are normalised to [0,1] by MediaPipe (relative to image size).
    z is relative depth — negative = closer to camera.

    Returns None if no hand is detected in the frame.
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hands.process(rgb)
    if not res.multi_hand_landmarks:
        return None
    lm = res.multi_hand_landmarks[0].landmark
    return np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32).flatten()


# ============================================================================
# PHASE 1 — DATA COLLECTION
# ============================================================================

def collect_data(sign: str, num_sequences: int = 30, cooldown: int = 2):
    """
    Interactive webcam data collector.

    For each sequence:
      1. Show a countdown (cooldown seconds) so you can get your hand ready
      2. Record exactly SEQ_LEN=30 frames with a detected hand
      3. Save as a (30, 63) .npy file

    HOW MANY SEQUENCES DO YOU NEED?
    ─────────────────────────────────
    • Minimum viable : 20 sequences per sign
    • Good accuracy  : 30–50 sequences per sign
    • Great accuracy : 50–100 sequences per sign (vary lighting, distance, angle)

    PRO TIPS FOR BETTER DATA:
    ─────────────────────────
    • Vary hand distance from camera (30 cm to 80 cm)
    • Vary slight angle — tilt hand 10–15° left/right/up/down
    • Try different lighting conditions if possible
    • If you wear glasses, film with and without
    • Keep the background plain (wall, blank sheet)
    """
    sign = sign.upper()
    assert sign in ALL_SIGNS, f"Unknown sign '{sign}'. Valid options:\n  {ALL_SIGNS}"

    save_dir = os.path.join(SEQ_DIR, sign)
    os.makedirs(save_dir, exist_ok=True)

    # Count existing files so we don't overwrite them
    existing = len([f for f in os.listdir(save_dir) if f.endswith(".npy")])
    print(f"\n🎯  Collecting {num_sequences} sequences for '{sign}'")
    print(f"    Existing sequences: {existing}  →  new ones start at #{existing}")
    print(f"    Press  Q  to quit early.\n")

    cap   = cv2.VideoCapture(0)
    hands = make_hands(static=False)   # static=False for real-time video

    for seq_idx in range(existing, existing + num_sequences):
        # ── Countdown so user can position their hand ──────────────────────
        for t in range(cooldown, 0, -1):
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)      # mirror so it feels natural
            cv2.putText(frame, f"'{sign}'  —  Ready in {t}s",
                        (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.1, (50, 220, 100), 2)
            cv2.putText(frame, f"Sequence {seq_idx+1} of {existing+num_sequences}",
                        (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            cv2.imshow("GestureGlow — Collector (Q to quit)", frame)
            cv2.waitKey(1000)

        # ── Record SEQ_LEN frames ──────────────────────────────────────────
        # We only store frames WHERE a hand was detected.
        # If the hand disappears mid-sequence, we keep waiting until we
        # have exactly 30 good frames — so it's OK to briefly lose the hand.
        sequence = []

        while len(sequence) < SEQ_LEN:
            ret, frame = cap.read()
            if not ret: break
            frame = cv2.flip(frame, 1)
            lm    = extract_landmarks(frame, hands)

            if lm is not None:
                sequence.append(lm)
                color = (50, 255, 100)     # green = hand detected
                cv2.putText(frame, f"RECORDING  [{len(sequence)}/{SEQ_LEN}]",
                            (20, 45), cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
            else:
                color = (50, 100, 220)     # blue = waiting for hand
                cv2.putText(frame, f"Show your hand…  [{len(sequence)}/{SEQ_LEN}]",
                            (20, 45), cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2)

            cv2.putText(frame, f"Sign: {sign}", (20, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
            cv2.imshow("GestureGlow — Collector (Q to quit)", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⏹  Quit early — partial data saved.")
                cap.release(); cv2.destroyAllWindows(); return

        # ── Save the sequence ──────────────────────────────────────────────
        if len(sequence) == SEQ_LEN:
            arr  = np.array(sequence, dtype=np.float32)   # shape (30, 63)
            path = os.path.join(save_dir, f"seq_{seq_idx:04d}.npy")
            np.save(path, arr)
            print(f"  ✅  seq_{seq_idx:04d}.npy  saved  {arr.shape}")
        else:
            print(f"  ⚠️  Incomplete sequence {seq_idx} — skipped")

    cap.release()
    cv2.destroyAllWindows()
    total = existing + num_sequences
    print(f"\n✅  Done! '{sign}' now has {total} sequences in {save_dir}")


# ============================================================================
# PHASE 2 — BUILD DATASET ARRAYS
# ============================================================================

def build_dataset():
    """
    Walk data/sequences/ and load every .npy file into X, y arrays.

    Returns:
        X         : np.ndarray, shape (N, 30, 63)  — all sequences
        y         : np.ndarray, shape (N,)          — integer class labels
        label_map : dict, e.g. {"A": 0, "B": 1, …}

    Why StandardScaler?
    ───────────────────
    MediaPipe landmark values are already in [0,1], but:
    • z-values can be slightly negative
    • Different features have very different magnitudes
    StandardScaler transforms each feature to mean=0, std=1 across
    the training set.  This makes LSTM training much more stable.
    The fitted scaler is saved to models/scaler.pkl so the same
    transform is applied at inference time in lstm_engine.py.
    """
    label_map = {sign: i for i, sign in enumerate(ALL_SIGNS)}
    X, y = [], []

    print("\n📂  Loading dataset from", SEQ_DIR)
    for sign in ALL_SIGNS:
        sign_dir = os.path.join(SEQ_DIR, sign)
        if not os.path.isdir(sign_dir):
            continue
        files = sorted(f for f in os.listdir(sign_dir) if f.endswith(".npy"))
        if not files:
            continue
        loaded = 0
        for fname in files:
            seq = np.load(os.path.join(sign_dir, fname))
            if seq.shape != (SEQ_LEN, NUM_FEAT):
                print(f"  ⚠️  Skipping {fname} — unexpected shape {seq.shape}")
                continue
            X.append(seq)
            y.append(label_map[sign])
            loaded += 1
        print(f"  {sign:<12}  {loaded:>4} sequences")

    if not X:
        return np.array([]), np.array([]), label_map

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), label_map


# ============================================================================
# PHASE 3 — TRAIN
# ============================================================================

def train():
    """
    Train a 3-layer LSTM classifier on the collected sequences.

    MODEL ARCHITECTURE EXPLAINED:
    ──────────────────────────────
    Input shape: (30, 63)
      └── LSTM(128, return_sequences=True)
          Processes the 30-frame sequence.
          return_sequences=True passes the hidden state at EVERY
          timestep to the next layer (needed for stacked LSTMs).
          BatchNorm + Dropout(0.3) reduce overfitting.
      └── LSTM(128, return_sequences=True)
          Second LSTM learns higher-level temporal patterns.
      └── LSTM(64, return_sequences=False)
          Final LSTM — only the LAST hidden state is passed forward.
          This "summarises" the entire 30-frame sequence into a
          single 64-dimensional vector.
      └── Dense(64, relu) → Dense(32, relu)
          Classifier head — two dense layers to map the summary
          vector to class probabilities.
      └── Dense(NUM_CLASSES, softmax)
          Output: probability for each of the 33 sign classes.

    TRAINING TRICKS:
    ──────────────────
    • EarlyStopping     — stops when val_loss stops improving (patience=18)
                          prevents wasted compute and overfitting
    • ModelCheckpoint   — saves only the BEST val_accuracy model
    • ReduceLROnPlateau — halves learning rate when val_loss plateaus
                          helps escape local minima

    HOW LONG DOES TRAINING TAKE?
    ──────────────────────────────
    With 30 seq/sign × 33 signs = 990 samples:
    • CPU only (no GPU):  ~3–8 minutes for 120 epochs
    • GPU (CUDA):         ~30–60 seconds
    With 50 seq/sign: multiply times by ~1.5x
    """
    # ── Import TF lazily so app.py doesn't crash if TF not installed ────────
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    # ── Step 1: Load dataset ─────────────────────────────────────────────────
    X, y, label_map = build_dataset()
    if len(X) == 0:
        print("\n❌  No sequences found. Run 'collect' or 'collect-all' first.")
        sys.exit(1)

    N, T, F = X.shape
    print(f"\n📊  Dataset shape : {X.shape}")
    print(f"    Classes found  : {len(set(y))} / {NUM_CLASSES}")
    print(f"    Samples        : {N}")

    if N < 30:
        print("\n⚠️  Very few samples — accuracy may be low.")
        print("    Aim for at least 20 sequences per sign class.\n")

    # ── Step 2: Normalise ────────────────────────────────────────────────────
    # Flatten to (N*T, F), fit scaler, reshape back
    scaler  = StandardScaler()
    X_flat  = X.reshape(-1, F)          # (N*30, 63)
    X_norm  = scaler.fit_transform(X_flat).reshape(N, T, F)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))
    print(f"✅  Scaler saved  →  {MODEL_DIR}/scaler.pkl")

    with open(os.path.join(MODEL_DIR, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)
    print(f"✅  Label map saved  →  {MODEL_DIR}/label_map.json")

    # ── Step 3: Split into train / val / test ────────────────────────────────
    # Stratify → ensures each split has proportional class representation
    try:
        X_tv, X_test, y_tv, y_test = train_test_split(
            X_norm, y, test_size=0.10, random_state=42, stratify=y)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv, test_size=0.15, random_state=42, stratify=y_tv)
    except ValueError:
        # Not enough samples per class to stratify — fall back to random split
        print("⚠️  Not enough samples per class for stratified split — using random split")
        X_tv, X_test, y_tv, y_test = train_test_split(
            X_norm, y, test_size=0.10, random_state=42)
        X_train, X_val, y_train, y_val = train_test_split(
            X_tv, y_tv, test_size=0.15, random_state=42)

    print(f"\n   Train : {len(X_train):>4}   Val : {len(X_val):>4}   Test : {len(X_test):>4}")

    # ── Step 4: Build model ──────────────────────────────────────────────────
    model = Sequential([
        # ── LSTM layer 1 ──────────────────────────────────────────────────
        # return_sequences=True → pass all 30 hidden states to next LSTM
        # recurrent_dropout=0.1 → regularise within the recurrent connections
        LSTM(128, return_sequences=True,
             input_shape=(SEQ_LEN, NUM_FEAT),
             recurrent_dropout=0.1),
        BatchNormalization(),    # normalise activations between layers
        Dropout(0.3),            # randomly zero 30% of units during training

        # ── LSTM layer 2 ──────────────────────────────────────────────────
        LSTM(128, return_sequences=True, recurrent_dropout=0.1),
        BatchNormalization(),
        Dropout(0.3),

        # ── LSTM layer 3 ──────────────────────────────────────────────────
        # return_sequences=False → only the FINAL hidden state goes forward
        # This collapses the 30-step sequence into one 64-dim vector
        LSTM(64, return_sequences=False, recurrent_dropout=0.1),
        BatchNormalization(),
        Dropout(0.3),

        # ── Classifier head ───────────────────────────────────────────────
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),

        # ── Output layer ──────────────────────────────────────────────────
        # softmax → outputs a probability for each class (sums to 1.0)
        Dense(NUM_CLASSES, activation="softmax"),
    ], name="GestureGlow_LSTM")

    # ── Step 5: Compile ──────────────────────────────────────────────────────
    # Adam is a good default optimiser for most sequence tasks.
    # sparse_categorical_crossentropy works with integer (not one-hot) labels.
    model.compile(
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss      = "sparse_categorical_crossentropy",
        metrics   = ["accuracy"],
    )
    model.summary()

    # ── Step 6: Callbacks ────────────────────────────────────────────────────
    best_path  = os.path.join(MODEL_DIR, "lstm_best.h5")
    final_path = os.path.join(MODEL_DIR, "lstm_final.h5")

    callbacks = [
        # Save model weights whenever val_accuracy improves
        ModelCheckpoint(
            best_path, monitor="val_accuracy",
            save_best_only=True, mode="max", verbose=1,
        ),
        # Stop training if val_loss hasn't improved for 18 epochs
        # restore_best_weights=True → reloads best checkpoint at the end
        EarlyStopping(
            monitor="val_loss", patience=18,
            restore_best_weights=True, verbose=1,
        ),
        # Halve the learning rate if val_loss plateaus for 6 epochs
        # Helps the model escape flat regions of the loss surface
        ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=6, min_lr=1e-6, verbose=1,
        ),
    ]

    # ── Step 7: Train ────────────────────────────────────────────────────────
    print(f"\n🧠  Training  —  {len(X_train)} train  |  {len(X_val)} val")
    print(f"    Max epochs : 120  (early stopping will likely fire before that)\n")

    history = model.fit(
        X_train, y_train,
        validation_data = (X_val, y_val),
        epochs          = 120,
        batch_size      = 32,
        callbacks       = callbacks,
        verbose         = 1,
    )

    # ── Step 8: Test evaluation ──────────────────────────────────────────────
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n📈  Test accuracy : {acc * 100:.2f}%   loss : {loss:.4f}")

    model.save(final_path)
    print(f"✅  Final model  →  {final_path}")
    print(f"✅  Best model   →  {best_path}")

    # ── Step 9: Per-class breakdown ──────────────────────────────────────────
    preds = np.argmax(model.predict(X_test, verbose=0), axis=1)
    inv   = {v: k for k, v in label_map.items()}

    print("\n  Per-class results on held-out test set:")
    print(f"  {'Sign':<14} {'Acc':>6}  Samples")
    print("  " + "─" * 28)
    for cls_id in sorted(set(y_test)):
        mask    = y_test == cls_id
        cls_acc = (preds[mask] == cls_id).mean()
        print(f"  {inv[cls_id]:<14} {cls_acc*100:>5.1f}%  ({mask.sum()} samples)")

    return history


# ============================================================================
# PHASE 4 — EVALUATE (confusion matrix + classification report)
# ============================================================================

def evaluate():
    """
    Load the trained model and print:
    • sklearn classification_report (precision, recall, F1 per class)
    • Condensed ASCII confusion matrix

    READING THE CONFUSION MATRIX:
    ───────────────────────────────
    Rows = true label, Columns = predicted label.
    A perfect classifier has non-zero values only on the diagonal.
    Off-diagonal entries show which pairs of signs are confused.
    Common confusions in ASL finger-spelling:
      U ↔ H  (two fingers side by side)
      M ↔ S  (closed fist variants)
      A ↔ S  (similar fist shape)
      R ↔ U  (two fingers, slightly different position)
    If confusion is high between two signs, collect MORE diverse data
    for those specific signs and retrain.
    """
    import tensorflow as tf
    from sklearn.metrics import classification_report, confusion_matrix

    model_path  = os.path.join(MODEL_DIR, "lstm_best.h5")
    scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

    if not os.path.exists(model_path):
        print(f"❌  No model at {model_path} — run 'train' first.")
        sys.exit(1)

    print("\n📂  Loading full dataset for evaluation …")
    X, y, label_map = build_dataset()
    if len(X) == 0:
        print("❌  No data found."); sys.exit(1)

    N, T, F = X.shape
    scaler  = joblib.load(scaler_path)
    X_norm  = scaler.transform(X.reshape(-1, F)).reshape(N, T, F)

    model  = tf.keras.models.load_model(model_path)
    preds  = np.argmax(model.predict(X_norm, verbose=0), axis=1)

    inv   = {v: k for k, v in label_map.items()}
    names = [inv[i] for i in range(len(label_map))]

    # Only report classes that actually appear in the dataset
    present = sorted(set(y))
    present_names = [inv[i] for i in present]

    print("\n" + classification_report(y, preds, labels=present, target_names=present_names))

    # Condensed confusion matrix (only present classes)
    cm = confusion_matrix(y, preds, labels=present)
    print("\nConfusion matrix  (rows=true, cols=pred):")
    abbr = [n[:4] for n in present_names]
    header = "".join(f"{a:>6}" for a in abbr)
    print(f"{'':13}{header}")
    for i, row in enumerate(cm):
        print(f"{present_names[i]:<13}" + "".join(f"{v:>6}" for v in row))

    # ── Quick advice based on results ────────────────────────────────────────
    overall_acc = (preds == y).mean()
    print(f"\n  Overall accuracy : {overall_acc*100:.1f}%")
    if overall_acc < 0.75:
        print("\n  💡 Accuracy < 75% — tips:")
        print("     • Collect more sequences per sign (aim for 40+)")
        print("     • Vary lighting, hand distance, and slight angle")
        print("     • Check that signs with <70% accuracy are distinct from each other")
    elif overall_acc < 0.90:
        print("\n  💡 Good start! To push past 90%:")
        print("     • Collect 50+ diverse sequences for each sign")
        print("     • Check the confusion matrix above for problem pairs")
        print("     • Consider increasing LSTM units from 128→256 for hard signs")
    else:
        print("\n  ✅ Great accuracy! Model is ready for use.")


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GestureGlow LSTM training pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Collect 30 sequences for letter A
  python train_model.py collect --sign A --sequences 30

  # Collect for ALL signs in one session (press ENTER between each sign)
  python train_model.py collect-all --sequences 30

  # Train the model (after collecting data for at least a few signs)
  python train_model.py train

  # Evaluate the trained model with confusion matrix
  python train_model.py eval
        """
    )
    sub = parser.add_subparsers(dest="cmd")

    # ── collect ───────────────────────────────────────────────────────────────
    c = sub.add_parser("collect", help="Record webcam sequences for ONE sign")
    c.add_argument("--sign",      required=True,
                   help="Sign to collect, e.g. A or 'THANK YOU'")
    c.add_argument("--sequences", type=int, default=30,
                   help="Number of sequences to record (default: 30)")
    c.add_argument("--cooldown",  type=int, default=2,
                   help="Seconds countdown between sequences (default: 2)")

    # ── collect-all ───────────────────────────────────────────────────────────
    ca = sub.add_parser("collect-all",
                        help="Record sequences for ALL signs in order")
    ca.add_argument("--sequences", type=int, default=30)
    ca.add_argument("--cooldown",  type=int, default=2)

    # ── train ─────────────────────────────────────────────────────────────────
    sub.add_parser("train", help="Train LSTM on all collected sequences")

    # ── eval ──────────────────────────────────────────────────────────────────
    sub.add_parser("eval",  help="Print classification report + confusion matrix")

    args = parser.parse_args()

    if args.cmd == "collect":
        collect_data(args.sign, args.sequences, args.cooldown)

    elif args.cmd == "collect-all":
        print(f"\n📋  Will collect for {len(ALL_SIGNS)} signs: {ALL_SIGNS}")
        print(f"    {args.sequences} sequences each → ~{len(ALL_SIGNS) * args.sequences} total")
        print(f"\n    Press ENTER before each sign, Q inside the window to skip a sign.\n")
        for sign in ALL_SIGNS:
            print(f"\n{'='*54}")
            print(f"  Next sign: {sign}")
            print(f"  Tip: {_sign_tip(sign)}")
            input(f"  Press ENTER when ready… ")
            collect_data(sign, args.sequences, args.cooldown)
        print("\n🎉  All signs collected! Run: python train_model.py train")

    elif args.cmd == "train":
        train()

    elif args.cmd == "eval":
        evaluate()

    else:
        parser.print_help()


def _sign_tip(sign: str) -> str:
    """Quick filming tip shown before collecting each sign."""
    tips = {
        "A": "Fist with thumb resting on side — not on top",
        "B": "Four fingers flat and together, thumb folded across palm",
        "C": "Curve all fingers together like holding a cup",
        "D": "Index up, form a D with thumb and middle tip",
        "E": "Bend all fingers down low, thumb tucked under",
        "F": "OK sign — index+thumb pinch, other three fan out",
        "G": "Index and thumb point sideways — like a gun shape",
        "H": "Index and middle together, pointing sideways",
        "I": "Only pinky extended — like a little 'i'",
        "J": "Like I, then trace a J arc in the air",
        "K": "V shape with thumb up between fingers",
        "L": "Index up, thumb out — natural L shape",
        "M": "Thumb tucked under ring+middle+index — three fingers cover it",
        "N": "Thumb under index and middle only",
        "O": "All fingertips touch thumb tip to make an O",
        "P": "K shape rotated so fingers point toward floor",
        "Q": "G shape rotated down — index+thumb point to ground",
        "R": "Cross index over middle — like crossing fingers for luck",
        "S": "Fist with thumb over top of fingers",
        "T": "Thumb pushes between index and middle knuckle",
        "U": "Index and middle together pointing up — don't spread them",
        "V": "Index and middle spread in a V — peace sign",
        "W": "Three fingers (index+middle+ring) spread wide",
        "X": "Hook the index finger — crook it forward",
        "Y": "Thumb and pinky out — hang loose / shaka",
        "Z": "Index out, draw a Z shape in the air",
        "THANK YOU": "Flat hand at chin, move forward and down (like blowing a kiss)",
        "PLEASE":    "Flat hand, rub clockwise circle on chest",
        "YES":       "Fist, bob it up and down like nodding",
        "NO":        "Index and middle close to thumb repeatedly",
        "SORRY":     "Fist, rub clockwise circle on chest (smaller than PLEASE)",
        "HELP":      "Thumbs up resting on open palm, lift together",
        "GOODBYE":   "Open hand, wave fingers up and down (not side to side)",
    }
    return tips.get(sign, "Hold the sign still and face the camera")