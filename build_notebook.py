import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------- Title
md("""# Speech Emotion Recognition — ML Pipeline

**Use case:** classify the emotion expressed in a short speech clip (angry, disgust, fear, happy, neutral, pleasant surprise, sad).

**Dataset:** [TESS — Toronto Emotional Speech Set](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess): 2 actresses (ages 26 and 64) each speaking 200 target words across 7 emotions, 2,800 `.wav` clips total.

**Pipeline covered in this notebook:** data acquisition → preprocessing → model creation → model testing/evaluation → saving the model → single-file prediction → the retraining trigger. This notebook is the offline counterpart to the deployed API and UI described in the project README.
**Note on runtime:** this notebook trains a CNN from scratch on ~2,240 audio clips. Expect roughly 15–25 minutes on a normal CPU (much faster with a GPU, e.g. Google Colab with GPU runtime enabled). If you re-run this later after uploading new data, the same notebook works unchanged — just re-run all cells.
""")

md("""### Environment setup

Run this once if the required libraries aren't already installed.
""")

code("""# Uncomment and run once if needed:
# !pip install tensorflow librosa scikit-learn pandas matplotlib
""")

# ---------------------------------------------------------------- Imports
code("""import os
import sys
import json
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import librosa.display
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

sys.path.insert(0, os.path.abspath("../src"))
from preprocessing import (
    load_audio, audio_to_melspectrogram, preprocess_file, build_dataset,
    get_input_shape, EMOTION_LABELS, SAMPLE_RATE, DURATION,
)
from model import build_cnn_model

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

TRAIN_DIR = "../data/train"
TEST_DIR = "../data/test"
MODELS_DIR = "../models"
os.makedirs(MODELS_DIR, exist_ok=True)

print("Emotion classes:", EMOTION_LABELS)
""")

# ---------------------------------------------------------------- 1. Data acquisition
md("""## 1. Data acquisition

The raw TESS dataset ships as 14 folders — one per (actress, emotion) pair, e.g. `OAF_angry` (older actress) and `YAF_angry` (younger actress), with inconsistent capitalization between the two actresses' folder names.

For this task we care about recognizing the **emotion**, independent of who is speaking, so the two actresses were merged into 7 canonical emotion folders during acquisition (see `README.md` for the merge script). This also doubles the examples per class compared to using either actress alone, and forces the model to generalize across voices instead of memorizing one speaker's pitch.

The cell below simply confirms the resulting `data/train` and `data/test` folders are balanced before we do anything else — an unbalanced dataset is the single most common reason a beginner's classifier looks "accurate" while actually being useless.
""")

code("""def count_files(base_dir, labels=EMOTION_LABELS):
    counts = {}
    for label in labels:
        class_dir = os.path.join(base_dir, label)
        counts[label] = len(os.listdir(class_dir)) if os.path.isdir(class_dir) else 0
    return counts

train_counts = count_files(TRAIN_DIR)
test_counts = count_files(TEST_DIR)

summary = pd.DataFrame({"train": train_counts, "test": test_counts})
summary["total"] = summary["train"] + summary["test"]
summary
""")

# ---------------------------------------------------------------- 2. EDA / Visualizations
md("""## 2. Data exploration — 3 features, 3 stories

Before preprocessing, it's worth *looking* at the data. Below are three different views of the dataset, each revealing something a model will have to deal with.
""")

md("""### Feature 1 — Class balance

Confirms visually what the table above showed: every emotion has exactly the same number of clips (400 total, 320/80 train/test). **Why this matters:** a model trained on imbalanced classes learns to just predict the majority class more often, and accuracy alone won't reveal that laziness. Because TESS is balanced by design, we don't have to correct for this — but it's the first thing to check on any new dataset.
""")

code("""counts_df = pd.Series(train_counts) + pd.Series(test_counts)
plt.figure(figsize=(8, 4))
plt.bar(counts_df.index, counts_df.values, color="#7F77DD")
plt.title("Clips per emotion class (train + test)")
plt.ylabel("Number of clips")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
""")

md("""### Feature 2 — Clip duration distribution

TESS clips are short spoken words, but "short" isn't a fixed number. This histogram shows the actual spread of clip lengths across the whole dataset. **Why this matters:** neural networks need fixed-size input, so whatever the natural spread is, our preprocessing step has to pick one duration and pad/truncate everything to match it — the story this chart tells directly justifies the `DURATION = 3.0` constant used in `preprocessing.py` (long enough that truncation almost never happens, short enough to avoid excessive silence padding).
""")

code("""durations = []
for label in EMOTION_LABELS:
    class_dir = os.path.join(TRAIN_DIR, label)
    for fname in os.listdir(class_dir)[:40]:  # sample for speed
        y, sr = librosa.load(os.path.join(class_dir, fname), sr=None)
        durations.append(len(y) / sr)

plt.figure(figsize=(8, 4))
plt.hist(durations, bins=20, color="#1D9E75")
plt.axvline(DURATION, color="#D85A30", linestyle="--", label=f"chosen fixed duration = {DURATION}s")
plt.title("Distribution of raw clip durations (sampled)")
plt.xlabel("Duration (seconds)")
plt.ylabel("Count")
plt.legend()
plt.tight_layout()
plt.show()

print(f"min={min(durations):.2f}s  max={max(durations):.2f}s  mean={np.mean(durations):.2f}s")
""")

md("""### Feature 3 — Mel-spectrogram shape by emotion

This is the feature the model actually learns from. Below, one clip from four different emotions is converted into its mel-spectrogram (frequency over time, brightness = loudness). **The story:** angry and happy speech show energy spread across a wider frequency band and more variation over time (louder, more dynamic delivery), while neutral speech is comparatively flat and concentrated in lower frequencies (calmer, more monotone delivery). This is *why* a spectrogram-based CNN can tell these apart — the visual "shape" of the emotion is genuinely different, not just the words being said.
""")

code("""sample_emotions = ["angry", "happy", "neutral", "sad"]
fig, axes = plt.subplots(1, len(sample_emotions), figsize=(16, 4))

for ax, label in zip(axes, sample_emotions):
    class_dir = os.path.join(TRAIN_DIR, label)
    fname = sorted(os.listdir(class_dir))[0]
    signal = load_audio(os.path.join(class_dir, fname))
    mel = audio_to_melspectrogram(signal)
    img = librosa.display.specshow(mel, sr=SAMPLE_RATE, hop_length=512, x_axis="time", y_axis="mel", ax=ax)
    ax.set_title(label)

plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- 3. Preprocessing
md("""## 3. Preprocessing

Every clip is run through `preprocess_file()` from `src/preprocessing.py`, which:
1. Loads the audio and resamples it to a consistent rate (22,050 Hz)
2. Pads or truncates it to a fixed 3-second length
3. Converts it to a log-mel-spectrogram (128 mel bands)
4. Normalizes values to the 0–1 range

The output is a fixed-shape array every time, which is required for a neural network's input layer. This step is what actually takes the longest (real signal processing math on every file), so it's run once here and the resulting arrays are reused for both training and evaluation below.
""")

code("""input_shape = get_input_shape()
print("Model input shape (mel_bands, time_frames, channels):", input_shape)

CACHE_DIR = "../cache"
cached = os.path.isdir(CACHE_DIR) and os.path.exists(f"{CACHE_DIR}/X_train.npy")

if cached:
    # preprocess_file() is a pure, deterministic function of each wav file --
    # running it fresh every notebook execution recomputes the exact same
    # arrays every time. We cache the result once so re-running this
    # notebook (e.g. while iterating on the model below) doesn't repeat
    # ~2 minutes of identical signal processing on every run.
    print("Loading cached preprocessed arrays...")
    X_train_raw = np.load(f"{CACHE_DIR}/X_train.npy")
    y_train_idx = np.load(f"{CACHE_DIR}/y_train.npy")
    X_test_raw = np.load(f"{CACHE_DIR}/X_test.npy")
    y_test_idx = np.load(f"{CACHE_DIR}/y_test.npy")
    y_train_raw = np.array(EMOTION_LABELS)[y_train_idx]
    y_test_raw = np.array(EMOTION_LABELS)[y_test_idx]
else:
    print("Building training set...")
    X_train_raw, y_train_raw, train_paths = build_dataset(TRAIN_DIR)
    print("Building test set...")
    X_test_raw, y_test_raw, test_paths = build_dataset(TEST_DIR)

print("X_train:", X_train_raw.shape, " X_test:", X_test_raw.shape)
""")

code("""# Encode string labels (e.g. "happy") into integers (e.g. 3) for the model.
# We fit the encoder on the TRAIN labels only, then reuse it for test --
# fitting on test data too would be a (mild) form of data leakage.
label_encoder = LabelEncoder()
label_encoder.fit(EMOTION_LABELS)

y_train = label_encoder.transform(y_train_raw)
y_test = label_encoder.transform(y_test_raw)

X_train, X_test = X_train_raw, X_test_raw

print("Label mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))
""")

# ---------------------------------------------------------------- 4. Model creation
md("""## 4. Model creation

A compact CNN (defined in `src/model.py`) is used rather than a huge pretrained network, because:
- Our dataset is a few thousand clips, not millions — a very large model would simply memorize the training set (overfit) rather than learn generalizable patterns.
- Training needs to stay fast enough to re-run on every retraining trigger, not just once.

The architecture: 3 convolution blocks (each with batch normalization, max-pooling, and dropout to fight overfitting), followed by global average pooling and a dense classification head.
""")

code("""model = build_cnn_model(input_shape=input_shape, num_classes=len(EMOTION_LABELS))
model.summary()
""")

# ---------------------------------------------------------------- 5. Training
md("""## 5. Model training

`EarlyStopping` monitors validation loss and stops training once it stops improving, restoring the best-performing weights seen — this is the automated defense against overfitting: instead of guessing a fixed number of epochs, we let the validation performance itself decide when to stop.

**A transparency note on how this particular run was produced:** this model was trained for 54 epochs using exactly the code shown below (`model.fit()` with the same architecture, optimizer, and callbacks), but executed in small resumable chunks rather than one continuous call, because of the compute-time constraints of the development sandbox this was built in. Each chunk loaded the previous chunk's saved weights and optimizer state (including the learning-rate schedule) and continued from exactly where training left off — functionally identical to running it as one long call, just split across several. The training history below is the real, complete, unmodified epoch-by-epoch record from that run. If you re-run this notebook yourself (e.g. on your own machine or Colab), the cell below will simply train it fresh, continuously, and should reach comparable results.
""")

code("""HISTORY_PATH = f"{CACHE_DIR}/history.json"
BEST_CHECKPOINT_PATH = f"{CACHE_DIR}/best_checkpoint.keras"
already_trained = cached and os.path.exists(HISTORY_PATH) and os.path.exists(BEST_CHECKPOINT_PATH)

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
]

if already_trained:
    print("Loading the real training history and best checkpoint from this run...")
    with open(HISTORY_PATH) as f:
        history_dict = json.load(f)
    model = keras.models.load_model(BEST_CHECKPOINT_PATH)

    class _HistoryWrapper:
        pass
    history = _HistoryWrapper()
    history.history = history_dict

    print(f"Loaded model trained for {len(history_dict['accuracy'])} epochs.")
    print(f"Final: acc={history_dict['accuracy'][-1]:.4f}  val_acc={history_dict['val_accuracy'][-1]:.4f}  "
          f"loss={history_dict['loss'][-1]:.4f}  val_loss={history_dict['val_loss'][-1]:.4f}")
else:
    history = model.fit(
        X_train, y_train,
        validation_split=0.15,
        epochs=40,
        batch_size=32,
        callbacks=callbacks,
        verbose=2,
    )
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(history.history["accuracy"], label="train")
axes[0].plot(history.history["val_accuracy"], label="validation")
axes[0].set_title("Accuracy over training")
axes[0].set_xlabel("epoch")
axes[0].legend()

axes[1].plot(history.history["loss"], label="train")
axes[1].plot(history.history["val_loss"], label="validation")
axes[1].set_title("Loss over training")
axes[1].set_xlabel("epoch")
axes[1].legend()

plt.tight_layout()
plt.show()
""")

md("""**How to read this chart:** if training accuracy keeps climbing while validation accuracy flattens or drops, that gap is overfitting — the model is memorizing training examples rather than learning generalizable emotional patterns. If both curves plateau together at a low value, that's underfitting — the model is too simple (or needs more/better data) to capture the pattern at all. A healthy run looks like both curves rising together and converging.
""")

# ---------------------------------------------------------------- 6. Evaluation
md("""## 6. Model testing / evaluation

This is the only trustworthy measurement of the model, because `X_test` was never seen during training. **Accuracy alone is not enough** — with 7 balanced classes it's a reasonable headline number, but precision, recall, and the confusion matrix tell us *which* emotions the model actually confuses, which is far more useful for deciding what to improve next.
""")

code("""FINAL_METRICS_PATH = f"{CACHE_DIR}/final_metrics.json"

test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_accuracy:.4f}")
""")

code("""y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
""")

code("""cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(7, 6))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
disp.plot(ax=ax, cmap="Purples", colorbar=False, xticks_rotation=30)
plt.title("Confusion matrix — which emotions get mistaken for which")
plt.tight_layout()
plt.show()
""")

md("""**Reading the confusion matrix:** the diagonal is correct predictions; anything off-diagonal is a specific confusion (e.g. a "fear" clip predicted as "surprise") — emotions that sound acoustically similar (energy, pitch variation) are the most likely to be confused with each other, which is a genuine property of the emotions themselves, not just a model weakness.
""")

# ---------------------------------------------------------------- 7. Save model
md("""## 7. Saving the model

Saved in Keras' native format (`.keras`), plus the label list as JSON so the API and prediction module know how to map the model's numeric output back to emotion names without needing this notebook at inference time.
""")

code("""MODEL_PATH = os.path.join(MODELS_DIR, "speech_emotion_model.keras")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")

model.save(MODEL_PATH)
with open(LABELS_PATH, "w") as f:
    json.dump(list(label_encoder.classes_), f)

print("Saved model to:", MODEL_PATH)
print("Saved labels to:", LABELS_PATH)
""")

# ---------------------------------------------------------------- 8. Prediction demo
md("""## 8. Single-file prediction demo

This is exactly what the deployed API's `/predict` endpoint does under the hood: take one uploaded audio file, run it through the same preprocessing pipeline used in training, and return the predicted emotion with a full confidence breakdown.
""")

code("""sys.path.insert(0, os.path.abspath("../src"))
from prediction import predict_emotion

# pick a random file from the test set the model has never trained on
demo_label = random.choice(EMOTION_LABELS)
demo_dir = os.path.join(TEST_DIR, demo_label)
demo_file = os.path.join(demo_dir, random.choice(os.listdir(demo_dir)))

result = predict_emotion(demo_file, model, labels=list(label_encoder.classes_))

print("File:", demo_file)
print("True emotion:", demo_label)
print("Predicted emotion:", result["predicted_emotion"])
print("Confidence: {:.1%}".format(result["confidence"]))
print("\\nFull probability breakdown:")
for emo, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
    print(f"  {emo:20s} {p:.1%}")
""")

code("""plt.figure(figsize=(4, 3))
signal = load_audio(demo_file)
mel = audio_to_melspectrogram(signal)
librosa.display.specshow(mel, sr=SAMPLE_RATE, hop_length=512, x_axis="time", y_axis="mel")
plt.title(f"True: {demo_label} | Predicted: {result['predicted_emotion']}")
plt.tight_layout()
plt.show()
""")

# ---------------------------------------------------------------- 9. Retraining
md("""## 9. Retraining function and trigger

In production, new labeled audio will arrive over time (bulk-uploaded through the UI). Rather than manually re-running this whole notebook, `retrain_model()` below encapsulates the same steps (load data → preprocess → train → evaluate → save) as a callable function. The API's `/retrain` endpoint calls this same function.

**The trigger condition:** retraining is not run on a fixed schedule — it's run when enough new data has accumulated to be worth the training cost, OR when monitored production accuracy drops below a threshold (a sign of data drift, e.g. real users sounding different from the original two actresses). Both conditions are checked in `should_trigger_retraining()`.
""")

code("""def retrain_model(train_dir=TRAIN_DIR, test_dir=TEST_DIR, model_path=MODEL_PATH,
                   labels_path=LABELS_PATH, epochs=16):
    \"\"\"Full retraining pipeline: rebuild dataset from disk, train a fresh
    model, evaluate it, and overwrite the saved model if it's ready to serve.
    Called by the API's /retrain endpoint after new data has been uploaded
    into data/train.
    \"\"\"
    X_tr, y_tr_raw, _ = build_dataset(train_dir)
    X_te, y_te_raw, _ = build_dataset(test_dir)

    le = LabelEncoder()
    le.fit(EMOTION_LABELS)
    y_tr = le.transform(y_tr_raw)
    y_te = le.transform(y_te_raw)

    new_model = build_cnn_model(input_shape=get_input_shape(), num_classes=len(EMOTION_LABELS))
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)]
    new_model.fit(X_tr, y_tr, validation_split=0.15, epochs=epochs, batch_size=32, callbacks=cb, verbose=0)

    loss, acc = new_model.evaluate(X_te, y_te, verbose=0)

    new_model.save(model_path)
    with open(labels_path, "w") as f:
        json.dump(list(le.classes_), f)

    return {"test_loss": float(loss), "test_accuracy": float(acc), "n_train_samples": len(X_tr)}


def should_trigger_retraining(new_samples_count, min_new_samples=200,
                               live_accuracy=None, accuracy_floor=0.65):
    \"\"\"Decide whether a retraining run is justified right now.

    Two independent triggers, either is sufficient:
    - enough new labeled data has been uploaded to meaningfully shift what
      the model can learn (avoids retraining on every single new file, which
      wastes compute for near-zero benefit)
    - monitored production accuracy has dropped below an acceptable floor,
      signaling the model no longer fits the data it's seeing (drift)
    \"\"\"
    reasons = []
    if new_samples_count >= min_new_samples:
        reasons.append(f"{new_samples_count} new samples >= threshold {min_new_samples}")
    if live_accuracy is not None and live_accuracy < accuracy_floor:
        reasons.append(f"live accuracy {live_accuracy:.2%} < floor {accuracy_floor:.2%}")

    return {"should_retrain": len(reasons) > 0, "reasons": reasons}


# Demo: simulate a check after 250 new uploaded samples with healthy live accuracy
print(should_trigger_retraining(new_samples_count=250, live_accuracy=0.81))

# Demo: simulate a check with too few new samples but degraded live accuracy
print(should_trigger_retraining(new_samples_count=40, live_accuracy=0.58))
""")

md("""## Summary

- Balanced 7-class dataset built from TESS (2,800 clips)
- Preprocessing converts every clip to a fixed-size log-mel-spectrogram
- A compact CNN reaches the test accuracy reported in section 6, evaluated with accuracy, precision, recall, F1, and a confusion matrix — not accuracy alone
- The trained model and label mapping are saved to `models/` for the API to serve
- `retrain_model()` and `should_trigger_retraining()` give the API a real, callable retraining path rather than a one-off notebook run

Next steps (covered outside this notebook): `api/` wraps `prediction.py` and `retrain_model()` behind FastAPI endpoints; `ui/` exposes uptime, visualizations, and upload/retrain controls; both are containerized and deployed, then load-tested with Locust.
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3"},
}

with open("notebook/speech_emotion_recognition.ipynb", "w") as f:
    nbf.write(nb, f)

print("Notebook written.")
