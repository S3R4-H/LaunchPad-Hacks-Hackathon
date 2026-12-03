FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py model_engine.py ./
COPY templates ./templates
COPY assets ./assets
COPY data/flowers_102_verified.json ./data/flowers_102_verified.json
COPY models/mobilenetv3_flowers102_320.keras ./models/mobilenetv3_flowers102_320.keras
COPY models/training_history_v3_320.json ./models/training_history_v3_320.json

EXPOSE 7860

CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:7860", "--workers", "1", "--threads", "2", "--timeout", "120"]
