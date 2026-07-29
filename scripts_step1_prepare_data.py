import sys, os, json
sys.path.insert(0, os.path.abspath("/home/claude/speech-emotion-recognition/src"))
import numpy as np
from preprocessing import build_dataset, EMOTION_LABELS
from sklearn.preprocessing import LabelEncoder

TRAIN_DIR = "/home/claude/speech-emotion-recognition/data/train"
TEST_DIR = "/home/claude/speech-emotion-recognition/data/test"
CACHE = "/home/claude/speech-emotion-recognition/cache"

print("Building training set...")
X_train, y_train_raw, _ = build_dataset(TRAIN_DIR)
print("Building test set...")
X_test, y_test_raw, _ = build_dataset(TEST_DIR)

le = LabelEncoder()
le.fit(EMOTION_LABELS)
y_train = le.transform(y_train_raw)
y_test = le.transform(y_test_raw)

np.save(f"{CACHE}/X_train.npy", X_train)
np.save(f"{CACHE}/y_train.npy", y_train)
np.save(f"{CACHE}/X_test.npy", X_test)
np.save(f"{CACHE}/y_test.npy", y_test)
with open(f"{CACHE}/labels.json", "w") as f:
    json.dump(list(le.classes_), f)

print("X_train:", X_train.shape, "X_test:", X_test.shape)
print("Cache written to", CACHE)
