# Container for Google Cloud Run or any container host.
#   docker build -t behind-the-average . && docker run -p 7860:7860 behind-the-average
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# only what the app needs at runtime: code, processed data (~20 MB) and the trained model
COPY src ./src
COPY app ./app
COPY data/processed ./data/processed
COPY models ./models
ENV PYTHONUNBUFFERED=1 PORT=7860
EXPOSE 7860
CMD gunicorn --chdir app app:server --workers 1 --threads 4 --timeout 120 --bind 0.0.0.0:$PORT
