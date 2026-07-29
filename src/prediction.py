"""
prediction.py
-------------
Loads a trained model and label encoder, and runs inference on a single
uploaded audio file. This is the module the API calls for the /predict
endpoint, and that the notebook calls to demonstrate single-file prediction.
"""

import json
import numpy as np
from tensorflow import keras

from preprocessing import preprocess_file, get_input_shape, EMOTION_LABELS
from model import build_cnn_model


def load_trained_model(weights_path, num_classes=None, labels=EMOTION_LABELS):
    """Rebuild the CNN architecture in code and load saved weights into it,
    rather than deserializing a full saved model.

    Why: Keras's full-model save format (.keras) embeds the exact class
    definitions of every layer/initializer, and that serialized config is
    NOT guaranteed compatible across different Keras versions -- a model
    saved with one Keras version can fail to load with a slightly
    different installed version (this bit us in practice: a model saved
    with Keras 3.15 failed to load under Keras 3.10 with a cryptic
    "unexpected keyword argument" error deep in an initializer). Weights
    are just numeric arrays with no such fragility, so rebuilding the
    architecture from build_cnn_model() and loading weights on top is the
    more portable approach -- this is exactly why model.py exists as a
    separate, importable module rather than being defined only inline in
    the notebook.
    """
    if num_classes is None:
        num_classes = len(labels)
    model = build_cnn_model(input_shape=get_input_shape(), num_classes=num_classes)
    model.load_weights(weights_path)
    return model


def predict_emotion(filepath, model, labels=EMOTION_LABELS):
    """Run the full pipeline on one audio file: preprocess -> predict -> label.

    Returns a dict with the predicted label and the full probability
    distribution across all emotions, which is more useful to a UI than
    just the top label -- it lets you show "72% happy, 15% neutral, ..."
    instead of a single overconfident guess.
    """
    x = preprocess_file(filepath)
    x = np.expand_dims(x, axis=0)  # model expects a batch dimension

    probs = model.predict(x, verbose=0)[0]
    top_idx = int(np.argmax(probs))

    return {
        "predicted_emotion": labels[top_idx],
        "confidence": float(probs[top_idx]),
        "probabilities": {label: float(p) for label, p in zip(labels, probs)},
    }


def save_labels(labels, path):
    with open(path, "w") as f:
        json.dump(labels, f)


def load_labels(path):
    with open(path) as f:
        return json.load(f)
