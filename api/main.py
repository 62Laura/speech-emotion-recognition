"""
main.py -- Speech Emotion Recognition API

Endpoints:
  GET  /status    -- uptime + model info, for the UI's uptime panel
  GET  /metrics    -- evaluation results + training history + dataset stats, for the UI's visualizations panel
  POST /predict    -- upload one .wav file, get back the predicted emotion
  POST /upload      -- bulk-upload labeled .wav files into data/train, for retraining
  POST /retrain      -- retrain the model on the current data/train + data/test folders

Run locally:
  uvicorn main:app --reload --port 8000
"""

import os
import sys
import json
import shutil
import tempfile
import time

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from preprocessing import EMOTION_LABELS  # noqa: E402
from prediction import load_trained_model, predict_emotion  # noqa: E402
from retrain import retrain_model, should_trigger_retraining  # noqa: E402

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_TRAIN_DIR = os.path.join(PROJECT_ROOT, "data", "train")
DATA_TEST_DIR = os.path.join(PROJECT_ROOT, "data", "test")
MODEL_PATH = os.path.join(MODELS_DIR, "speech_emotion_model.weights.h5")
LABELS_PATH = os.path.join(MODELS_DIR, "labels.json")
METRICS_PATH = os.path.join(MODELS_DIR, "metrics.json")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")
DATASET_STATS_PATH = os.path.join(MODELS_DIR, "dataset_stats.json")
NEW_SAMPLES_PATH = os.path.join(MODELS_DIR, "new_samples_since_retrain.json")

app = FastAPI(title="Speech Emotion Recognition API", version="1.0")

# The UI may be served from a different origin than the API (e.g. a static
# host talking to a separate API host) -- allow that.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

START_TIME = time.time()
_model = None  # loaded lazily on first request, cached after that


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(status_code=503, detail="No trained model found at models/. Train the notebook first.")
        _model = load_trained_model(MODEL_PATH, labels=get_labels())
    return _model


def get_labels():
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH) as f:
            return json.load(f)
    return EMOTION_LABELS


def _read_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default


def _write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)


# ---------------------------------------------------------------- /status
@app.get("/status")
def status():
    """Uptime and model health -- polled by the UI's status panel."""
    uptime_seconds = time.time() - START_TIME
    model_exists = os.path.exists(MODEL_PATH)
    metrics = _read_json(METRICS_PATH, {})

    return {
        "status": "online",
        "uptime_seconds": round(uptime_seconds, 1),
        "model_loaded": model_exists,
        "labels": get_labels(),
        "last_known_test_accuracy": metrics.get("test_accuracy"),
    }


# ---------------------------------------------------------------- /metrics
@app.get("/metrics")
def metrics():
    """Evaluation results, training history, and dataset stats for the
    UI's visualization panel. All real numbers from the actual trained
    model -- nothing computed on the fly.
    """
    eval_metrics = _read_json(METRICS_PATH)
    history = _read_json(HISTORY_PATH)
    dataset_stats = _read_json(DATASET_STATS_PATH)

    if eval_metrics is None:
        raise HTTPException(status_code=404, detail="No metrics available yet -- train the model first.")

    new_samples = _read_json(NEW_SAMPLES_PATH, {"count": 0})
    trigger_check = should_trigger_retraining(
        new_samples_count=new_samples.get("count", 0),
        live_accuracy=eval_metrics.get("test_accuracy"),
    )

    return {
        "evaluation": eval_metrics,
        "training_history": history,
        "dataset_stats": dataset_stats,
        "new_samples_since_last_retrain": new_samples.get("count", 0),
        "retrain_recommendation": trigger_check,
    }


# ---------------------------------------------------------------- /predict
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Upload one .wav clip, get back the predicted emotion + full
    confidence breakdown. This is the single-datapoint prediction endpoint.
    """
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported.")

    model = get_model()
    labels = get_labels()

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        result = predict_emotion(tmp_path, model, labels=labels)
    finally:
        os.remove(tmp_path)

    return result


# ---------------------------------------------------------------- /upload
@app.post("/upload")
async def upload(label: str = Form(...), files: list[UploadFile] = File(...)):
    """Bulk-upload labeled .wav files into data/train/<label>/, to be used
    the next time /retrain is called. This is the "user uploads bulk data"
    requirement.
    """
    labels = get_labels()
    if label not in labels:
        raise HTTPException(status_code=400, detail=f"Unknown label '{label}'. Must be one of {labels}.")

    target_dir = os.path.join(DATA_TRAIN_DIR, label)
    os.makedirs(target_dir, exist_ok=True)

    saved = []
    for f in files:
        if not f.filename.lower().endswith(".wav"):
            continue
        dest = os.path.join(target_dir, f.filename)
        with open(dest, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved.append(f.filename)

    # track how many new samples have accumulated since the last retrain,
    # so the UI can show the "retraining recommended" trigger condition
    new_samples = _read_json(NEW_SAMPLES_PATH, {"count": 0})
    new_samples["count"] = new_samples.get("count", 0) + len(saved)
    _write_json(NEW_SAMPLES_PATH, new_samples)

    return {
        "label": label,
        "files_saved": len(saved),
        "filenames": saved,
        "new_samples_since_last_retrain": new_samples["count"],
    }


# ---------------------------------------------------------------- /retrain
class RetrainResponse(BaseModel):
    test_accuracy: float
    test_loss: float
    n_train_samples: int
    n_test_samples: int
    epochs_run: int


@app.post("/retrain", response_model=RetrainResponse)
def retrain():
    """Retrain the model on the current contents of data/train + data/test
    (including anything uploaded via /upload), and replace the served
    model if training completes successfully. This is the manual
    "press a button to retrain" requirement -- triggered explicitly by
    the UI's Retrain button, independent of the automatic recommendation
    surfaced in /metrics.
    """
    global _model

    result = retrain_model(
        train_dir=DATA_TRAIN_DIR,
        test_dir=DATA_TEST_DIR,
        model_path=MODEL_PATH,
        labels_path=LABELS_PATH,
        metrics_path=METRICS_PATH,
        epochs=16,
    )

    # force the next /predict call to reload the freshly retrained weights
    _model = None
    # reset the new-samples counter -- this batch has now been trained on
    _write_json(NEW_SAMPLES_PATH, {"count": 0})

    return result


@app.get("/")
def root():
    return {"service": "speech-emotion-recognition-api", "docs": "/docs"}
