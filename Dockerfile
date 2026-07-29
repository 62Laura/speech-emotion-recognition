# Speech Emotion Recognition API
#
# Builds a container that serves the trained model behind the FastAPI app
# in api/main.py. Includes the baseline data/train + data/test folders so
# /retrain has something to train on even in a fresh container -- newly
# uploaded clips via /upload are added on top of this baseline.

FROM python:3.11-slim

WORKDIR /app

# libsndfile1 is required by librosa/soundfile to actually read .wav files --
# without it, every preprocessing call fails at import/runtime, not build time,
# which is a nasty surprise to debug in a container if you forget it.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first (separately from copying code) so Docker can
# cache this layer -- code changes won't force a full dependency reinstall.
COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

# Now bring in the actual application
COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/
COPY data/ ./data/

EXPOSE 8000

WORKDIR /app/api
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
