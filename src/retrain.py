"""
retrain.py
----------
Shared retraining pipeline and trigger logic, used by both the training
notebook and the API's /retrain endpoint, so there's exactly one
implementation of "what retraining means" rather than two copies drifting
apart over time.
"""

import json
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow import keras

from preprocessing import build_dataset, get_input_shape, EMOTION_LABELS
from model import build_cnn_model


def retrain_model(train_dir, test_dir, model_path, labels_path,
                   metrics_path=None, epochs=16):
    """Full retraining pipeline: rebuild the dataset from disk (including
    any newly uploaded clips), train a fresh model, evaluate it, and
    overwrite the saved model + metrics that the API serves.
    """
    X_tr, y_tr_raw, _ = build_dataset(train_dir)
    X_te, y_te_raw, _ = build_dataset(test_dir)

    le = LabelEncoder()
    le.fit(EMOTION_LABELS)
    y_tr = le.transform(y_tr_raw)
    y_te = le.transform(y_te_raw)

    new_model = build_cnn_model(input_shape=get_input_shape(), num_classes=len(EMOTION_LABELS))
    cb = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
    ]
    history = new_model.fit(
        X_tr, y_tr, validation_split=0.15, epochs=epochs,
        batch_size=32, callbacks=cb, verbose=0,
    )

    loss, acc = new_model.evaluate(X_te, y_te, verbose=0)

    new_model.save_weights(model_path)
    with open(labels_path, "w") as f:
        json.dump(list(le.classes_), f)

    result = {
        "test_loss": float(loss),
        "test_accuracy": float(acc),
        "n_train_samples": int(len(X_tr)),
        "n_test_samples": int(len(X_te)),
        "epochs_run": len(history.history["loss"]),
    }

    if metrics_path:
        with open(metrics_path, "w") as f:
            json.dump(result, f)

    return result


def should_trigger_retraining(new_samples_count, min_new_samples=200,
                               live_accuracy=None, accuracy_floor=0.65):
    """Decide whether a retraining run is justified right now.

    Two independent triggers, either is sufficient:
    - enough new labeled data has been uploaded to meaningfully shift what
      the model can learn (avoids retraining on every single new file)
    - monitored production accuracy has dropped below an acceptable floor,
      signaling the model no longer fits the data it's seeing (drift)
    """
    reasons = []
    if new_samples_count >= min_new_samples:
        reasons.append(f"{new_samples_count} new samples >= threshold {min_new_samples}")
    if live_accuracy is not None and live_accuracy < accuracy_floor:
        reasons.append(f"live accuracy {live_accuracy:.2%} < floor {accuracy_floor:.2%}")

    return {"should_retrain": len(reasons) > 0, "reasons": reasons}
