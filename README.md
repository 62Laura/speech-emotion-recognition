# Speech Emotion Recognition

An end-to-end machine learning pipeline that classifies the emotion expressed in a short speech clip — angry, disgust, fear, happy, neutral, pleasant surprise, or sad — from raw audio. Built on the [TESS dataset](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) (2 actresses, 7 emotions, 2,800 clips), using a CNN trained on log-mel-spectrograms, served through a FastAPI backend, with a web dashboard for prediction, visualization, and retraining.

## Links

| | |
|---|---|
| **Video demo** | `https://youtu.be/YFBF6G-3t5M` |
| **Live API** | https://speech-emotion-recognition-nnf7.onrender.com |
| **API docs (interactive)** | https://speech-emotion-recognition-nnf7.onrender.com/docs |
| **Live dashboard (UI)** | https://speech-emotion-recognition-1-3z1g.onrender.com/ |
| **GitHub repo** | https://github.com/62Laura/speech-emotion-recognition |

> **Note on the free-tier deployment:** the API runs on Render's free tier, which spins the container down after ~15 minutes of inactivity. The *first* request after idle time can take 30-90 seconds to wake it back up — this is expected behavior, not a bug. Subsequent requests are fast.

## Project description

This project covers the full ML lifecycle rather than just a trained model:

1. **Data acquisition** — TESS dataset, reorganized from its raw actress-based folders into 7 balanced emotion classes (400 clips each), 80/20 train/test split.
2. **Preprocessing** — each clip is resampled, padded/truncated to a fixed 3-second length, and converted into a 128-band log-mel-spectrogram, turning audio classification into an image classification problem.
3. **Model** — a compact CNN (3 convolutional blocks with batch norm, max-pooling, and dropout), trained for 54 epochs with early stopping and learning-rate decay on plateau.
4. **Evaluation** — accuracy, precision, recall, F1, and a confusion matrix, on a held-out test set the model never trained on. Real result: **82.14% test accuracy**.
5. **API** — a FastAPI service exposing `/predict`, `/upload`, `/retrain`, `/status`, and `/metrics`.
6. **UI** — a single-page dashboard for live prediction, dataset/training visualizations, bulk data upload, and triggering retraining.
7. **Deployment** — containerized with Docker, deployed to Render (API) and as a static site (UI).
8. **Load testing** — Locust simulating concurrent traffic against the deployed API (results below).

## Repository structure

```
speech-emotion-recognition/
├── notebook/
│   └── speech_emotion_recognition.ipynb   # full pipeline, executed with real results
├── src/
│   ├── preprocessing.py                    # audio -> spectrogram pipeline
│   ├── model.py                            # CNN architecture
│   ├── prediction.py                       # inference
│   └── retrain.py                          # retraining + trigger logic
├── api/
│   └── main.py                             # FastAPI app
├── ui/
│   └── index.html                          # dashboard (single file, no build step)
├── data/
│   ├── train/                              # 7 emotion folders, 320 clips each
│   └── test/                               # 7 emotion folders, 80 clips each
├── models/
│   ├── speech_emotion_model.weights.h5     # trained model weights
│   ├── labels.json
│   ├── metrics.json                        # real evaluation results
│   └── training_history.json               # real per-epoch training history
├── Dockerfile
├── docker-compose.yml                      # scales the API to N containers behind nginx
├── nginx/nginx.conf
├── locustfile.py                           # load test script
└── requirements.txt
```

## Setup — running it yourself

### 1. Clone the repo

```
git clone https://github.com/62Laura/speech-emotion-recognition.git
cd speech-emotion-recognition
```

### 2. Set up the environment

```
python3 -m venv venv
venv/bin/python3 -m pip install --upgrade pip
venv/bin/python3 -m pip install -r api/requirements.txt
```

### 3. Run the notebook (optional — the model is already trained and included)

```
venv/bin/python3 -m pip install jupyter
venv/bin/python3 -m jupyter notebook notebook/speech_emotion_recognition.ipynb
```
Run All Cells. Expect ~15-25 minutes on CPU.

### 4. Run the API locally

```
cd api
../venv/bin/python3 -m uvicorn main:app --reload --port 8000
```

### 5. Open the dashboard

```
open ui/index.html
```
By default it points at the deployed API. To use your local API instead, change the URL in the top-right box to `http://localhost:8000`.

### 6. Run with Docker

```
docker build -t emotion-api .
docker run -p 8000:8000 emotion-api
```

### 7. Scale to multiple containers (for load testing)

```
docker compose up --build --scale api=3 -d
```
nginx load-balances across however many `api` replicas are running, reachable at `http://localhost:8080`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/status` | Uptime, model health, current accuracy |
| GET | `/metrics` | Evaluation results, training history, dataset stats |
| POST | `/predict` | Upload one `.wav` clip, get the predicted emotion |
| POST | `/upload` | Bulk-upload labeled `.wav` clips for retraining |
| POST | `/retrain` | Retrain on the current contents of `data/train` |

## Load testing results (Locust)

Three separate test runs, all using identical Locust settings (10 simulated users, ramp-up rate 2/second, ~60 seconds), so the numbers are directly comparable within each pair.

### Run 1 — deployed API (Render, free tier, 1 instance)

| Endpoint | Requests | Failures | Median (ms) | 95th %ile (ms) | Avg (ms) |
|---|---|---|---|---|---|
| POST /predict | 27 | 0 | 5,300 | 15,000 | 5,890 |
| GET /status | 6 | 0 | 6,600 | 20,000 | 10,885 |
| GET /metrics | 4 | 0 | 3,900 | 6,700 | 4,481 |
| **Aggregated** | **37** | **0 (0%)** | **5,400** | **19,000** | **6,548** |

<img width="1080" height="534" alt="Screenshot 2026-07-29 at 14 48 09" src="https://github.com/user-attachments/assets/1c56c791-73f5-4073-a744-06fe8b79a444" />

### Run 2 vs Run 3 — local Docker Compose, 1 container vs. 3 containers (the real comparison)

Same machine, same network (localhost), same nginx load balancer in front — only the container count changes. This isolates the effect of scaling from confounds like network latency or hardware differences.

| Metric (`/predict`) | 1 container | 3 containers | Change |
|---|---|---|---|
| Median | 150 ms | 140 ms | ~unchanged |
| 95th percentile | 15,000 ms | 290 ms | **~52x faster** |
| 99th percentile | 18,000 ms | 390 ms | **~46x faster** |
| Average | 1,202 ms | 160 ms | **~7.5x faster** |
| Failures | 0% | 0% | stable at both scales |

<img width="1064" height="536" alt="locust-1-container" src="https://github.com/user-attachments/assets/07a3c885-5a7a-442a-9309-ca2fbed87e62" />

<img width="1069" height="569" alt="locust-3-containers" src="https://github.com/user-attachments/assets/62fda673-2d99-4fa4-888d-fa515ddf22fb" />


**Findings:**

- **0% failure rate in every run** — the API stayed correct and stable under concurrent load at every scale tested, local and deployed.
- **Scaling containers doesn't speed up a single request — it prevents requests from queueing behind each other.** The median latency barely moved between 1 and 3 containers, but the 95th/99th percentiles collapsed by 40-50x. With 1 container, some requests arriving during a burst had to wait for an earlier request's TensorFlow inference to finish before their own could even start; with 3 containers, that queueing mostly disappears. This is a textbook concurrency bottleneck, not a per-prediction performance problem.
- **The deployed Render instance (Run 1) is far slower than the local single-container test (Run 2)**, even though both are technically "1 container." This isn't a fair like-for-like comparison, though — Render's free tier provides limited, shared, likely throttled CPU, while local testing runs on the host machine's full, dedicated CPU. The gap here reflects compute tier and network round-trip differences, not the container-count effect being measured in Runs 2 vs 3.
- **Practical implication:** for production traffic with any meaningful concurrency, running multiple container replicas behind a load balancer (as set up in `docker-compose.yml` + `nginx/`) is essential — a single instance's tail latency under load is bad enough to be a real user-facing problem, while the fix (more replicas) is inexpensive and effective.

## Known limitations

- Trained on TESS alone: 2 actresses, scripted words, controlled recording conditions. Real-world accuracy (different voices, accents, background noise, spontaneous speech) is likely lower than the 82% test accuracy reported here.
- `happy` and `pleasant_surprise` are the most commonly confused pair (see the notebook's confusion matrix) — both are high-energy positive emotions with acoustically similar signatures.
- The deployed API's `data/train` starts empty in the Docker image (to keep the image lightweight); `/retrain` requires uploading data via `/upload` first.
