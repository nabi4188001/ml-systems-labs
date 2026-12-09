# Optional (Task 7): container for the inference service.
#   docker build -t fashion-api lab10
#   docker run -p 8000:8000 fashion-api
FROM python:3.11-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app/ app/
COPY model/ model/
COPY data/drift_reference.npz data/

ENV LOG_DIR=/srv/logs TORCH_THREADS=1
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
