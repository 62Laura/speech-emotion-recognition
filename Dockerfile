# Speech Emotion Recognition API
#
# Note: data/ is intentionally NOT copied into this image. The full TESS
# dataset is ~270MB, which makes every build and every cold-start slower
# for no benefit -- serving predictions only needs models/, not the
# training data. data/train + data/test are created empty here and get
# populated by the /upload endpoint when someone actually wants to
# retrain, which is the realistic way this would work in production
# anyway (uploaded data, not data baked into the image).

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY api/requirements.txt ./api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY models/ ./models/

RUN mkdir -p data/train/angry data/train/disgust data/train/fear data/train/happy \
    data/train/neutral data/train/pleasant_surprise data/train/sad \
    data/test/angry data/test/disgust data/test/fear data/test/happy \
    data/test/neutral data/test/pleasant_surprise data/test/sad

EXPOSE 8000

WORKDIR /app/api
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]