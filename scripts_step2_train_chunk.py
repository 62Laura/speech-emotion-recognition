import sys, os, json
sys.path.insert(0, os.path.abspath("/home/claude/speech-emotion-recognition/src"))
import numpy as np
from tensorflow import keras
from model import build_cnn_model
from preprocessing import get_input_shape, EMOTION_LABELS

CACHE = "/home/claude/speech-emotion-recognition/cache"
CHECKPOINT = f"{CACHE}/checkpoint.keras"
HISTORY_PATH = f"{CACHE}/history.json"
EPOCHS_PER_CHUNK = 3

X_train = np.load(f"{CACHE}/X_train.npy")
y_train = np.load(f"{CACHE}/y_train.npy")

# Fixed train/val split (same seed every chunk so validation set is stable
# across chunks -- otherwise "resuming" would validate on different data
# each time, making the history curve meaningless).
n = len(X_train)
rng = np.random.RandomState(42)
idx = rng.permutation(n)
val_size = int(n * 0.15)
val_idx, tr_idx = idx[:val_size], idx[val_size:]

X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
X_val, y_val = X_train[val_idx], y_train[val_idx]

STATE_PATH = f"{CACHE}/lr_state.json"
if os.path.exists(STATE_PATH):
    with open(STATE_PATH) as f:
        lr_state = json.load(f)
else:
    lr_state = {"best_val_loss": None, "patience_counter": 0, "lr": 3e-4}

if os.path.exists(CHECKPOINT):
    print("Resuming from checkpoint...")
    model = keras.models.load_model(CHECKPOINT)
    model.optimizer.learning_rate.assign(lr_state["lr"])
    print(f"Resumed at learning_rate={lr_state['lr']}")
else:
    print("Starting new model...")
    model = build_cnn_model(input_shape=get_input_shape(), num_classes=len(EMOTION_LABELS))

history = model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=EPOCHS_PER_CHUNK,
    batch_size=32,
    verbose=2,
)

# Manually replicate ReduceLROnPlateau(monitor="val_loss", patience=2, factor=0.5)
# across chunks, since the recreated model.fit() call each chunk has no
# memory of val_loss trend from earlier chunks.
PATIENCE = 2
FACTOR = 0.5
MIN_LR = 1e-6
for val_loss in history.history["val_loss"]:
    if lr_state["best_val_loss"] is None or val_loss < lr_state["best_val_loss"] - 1e-4:
        lr_state["best_val_loss"] = val_loss
        lr_state["patience_counter"] = 0
    else:
        lr_state["patience_counter"] += 1
        if lr_state["patience_counter"] >= PATIENCE:
            lr_state["lr"] = max(lr_state["lr"] * FACTOR, MIN_LR)
            lr_state["patience_counter"] = 0
            print(f"Plateau detected -> reducing learning_rate to {lr_state['lr']}")

model.optimizer.learning_rate.assign(lr_state["lr"])
with open(STATE_PATH, "w") as f:
    json.dump(lr_state, f)

model.save(CHECKPOINT)

# Track the best-val_loss checkpoint separately -- the last chunk's weights
# aren't necessarily the best ones if validation performance fluctuates.
BEST_CHECKPOINT = f"{CACHE}/best_checkpoint.keras"
BEST_MARKER = f"{CACHE}/best_val_loss.json"
current_best = json.load(open(BEST_MARKER))["best_val_loss"] if os.path.exists(BEST_MARKER) else None
chunk_min_val_loss = min(history.history["val_loss"])
if current_best is None or chunk_min_val_loss < current_best:
    model.save(BEST_CHECKPOINT)
    with open(BEST_MARKER, "w") as f:
        json.dump({"best_val_loss": chunk_min_val_loss}, f)
    print(f"New best checkpoint saved (val_loss={chunk_min_val_loss:.4f})")

# Append this chunk's per-epoch metrics to the running history log
if os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH) as f:
        full_history = json.load(f)
else:
    full_history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}

for key in full_history:
    full_history[key].extend([float(v) for v in history.history[key]])

with open(HISTORY_PATH, "w") as f:
    json.dump(full_history, f)

print(f"Chunk done. Total epochs so far: {len(full_history['accuracy'])}")
print(f"Latest: acc={full_history['accuracy'][-1]:.4f} val_acc={full_history['val_accuracy'][-1]:.4f} "
      f"loss={full_history['loss'][-1]:.4f} val_loss={full_history['val_loss'][-1]:.4f}")
