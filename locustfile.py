import os
import random
from locust import HttpUser, task, between

SAMPLE_DIR = os.path.join(os.path.dirname(__file__), "data", "test")
EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "pleasant_surprise", "sad"]


def _pick_sample_files():
    files = []
    for emotion in EMOTIONS:
        folder = os.path.join(SAMPLE_DIR, emotion)
        if os.path.isdir(folder):
            wavs = [f for f in os.listdir(folder) if f.lower().endswith(".wav")]
            if wavs:
                files.append(os.path.join(folder, wavs[0]))
    return files


SAMPLE_FILES = _pick_sample_files()
if not SAMPLE_FILES:
    print("WARNING: no sample .wav files found under data/test/ -- "
          "run this from the project root with the dataset present.")


class EmotionRecognitionUser(HttpUser):
    wait_time = between(1, 3)

    @task(5)
    def predict(self):
        if not SAMPLE_FILES:
            return
        filepath = random.choice(SAMPLE_FILES)
        with open(filepath, "rb") as f:
            self.client.post(
                "/predict",
                files={"file": (os.path.basename(filepath), f, "audio/wav")},
                name="/predict",
            )

    @task(2)
    def status(self):
        self.client.get("/status", name="/status")

    @task(1)
    def metrics(self):
        self.client.get("/metrics", name="/metrics")