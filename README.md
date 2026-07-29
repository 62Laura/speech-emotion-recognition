# Speech Emotion Recognition

An end-to-end machine learning pipeline that classifies the emotion expressed in a short speech clip — angry, disgust, fear, happy, neutral, pleasant surprise, or sad — from raw audio. Built on the [TESS dataset](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess) (2 actresses, 7 emotions, 2,800 clips), using a CNN trained on log-mel-spectrograms, served through a FastAPI backend, with a web dashboard for prediction, visualization, and retraining.

## Links

| | |
|---|---|
| **Video demo** | `TODO: YouTube link here` |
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

Tested with 10 concurrent simulated users against the deployed API (Render free tier), running `/predict`, `/status`, and `/metrics` in a realistic traffic mix.

| Endpoint | Requests | Failures | Median (ms) | 95th %ile (ms) | Avg (ms) |
|---|---|---|---|---|---|
| POST /predict | 27 | 0 | 5,300 | 15,000 | 5,890 |
| GET /status | 6 | 0 | 6,600 | 20,000 | 10,885 |
| GET /metrics | 4 | 0 | 3,900 | 6,700 | 4,481 |
| **Aggregated** | **37** | **0 (0%)** | **5,400** | **19,000** | **6,548** |

**Findings:**
- **0% failure rate** — the API remained stable and correct under concurrent load, no crashes or dropped requests.
- **Latency is high** (multi-second median) — this is a genuine characteristic of the current deployment, not a code defect: Render's free tier provides very limited, shared CPU, and TensorFlow inference is CPU-intensive. The whole container appears CPU-starved during concurrent `/predict` calls, which is why even lightweight endpoints like `/status` slow down at the same time.
- **Bottleneck is compute tier, not architecture** — the `docker-compose.yml` + nginx setup in this repo supports scaling to multiple containers specifically to address this; a production deployment on a paid tier with more CPU, or horizontally scaled containers, would be expected to reduce these latencies substantially.
<img width="1080" height="534" alt="Screenshot 2026-07-29 at 14 48 09" src="https://github.com/user-attachments/assets/cb5601ab-60ce-475c-a673-d726fc65084a" />


## Known limitations

- Trained on TESS alone: 2 actresses, scripted words, controlled recording conditions. Real-world accuracy (different voices, accents, background noise, spontaneous speech) is likely lower than the 82% test accuracy reported here.
- `happy` and `pleasant_surprise` are the most commonly confused pair (see the notebook's confusion matrix) — both are high-energy positive emotions with acoustically similar signatures.
- The deployed API's `data/train` starts empty in the Docker image (to keep the image lightweight); `/retrain` requires uploading data via `/upload` first.
