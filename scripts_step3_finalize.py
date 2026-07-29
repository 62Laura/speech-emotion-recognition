import sys, os, json
sys.path.insert(0, os.path.abspath("/home/claude/speech-emotion-recognition/src"))
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix
from preprocessing import EMOTION_LABELS

CACHE = "/home/claude/speech-emotion-recognition/cache"
MODELS_DIR = "/home/claude/speech-emotion-recognition/models"
os.makedirs(MODELS_DIR, exist_ok=True)

X_test = np.load(f"{CACHE}/X_test.npy")
y_test = np.load(f"{CACHE}/y_test.npy")

model = keras.models.load_model(f"{CACHE}/best_checkpoint.keras")

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test loss: {test_loss:.4f}")
print(f"Test accuracy: {test_acc:.4f}")

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)

report = classification_report(y_test, y_pred, target_names=EMOTION_LABELS, output_dict=True)
report_text = classification_report(y_test, y_pred, target_names=EMOTION_LABELS)
print(report_text)

cm = confusion_matrix(y_test, y_pred).tolist()

# Save the final model + labels -- this is what the API will load
MODEL_PATH = f"{MODELS_DIR}/speech_emotion_model.keras"
LABELS_PATH = f"{MODELS_DIR}/labels.json"
model.save(MODEL_PATH)
with open(LABELS_PATH, "w") as f:
    json.dump(EMOTION_LABELS, f)

# Save everything the notebook needs to display results without recomputing
with open(f"{CACHE}/final_metrics.json", "w") as f:
    json.dump({
        "test_loss": float(test_loss),
        "test_accuracy": float(test_acc),
        "classification_report_text": report_text,
        "classification_report_dict": report,
        "confusion_matrix": cm,
        "labels": EMOTION_LABELS,
    }, f)

print("Saved model to:", MODEL_PATH)
print("Saved final metrics to cache/final_metrics.json")
