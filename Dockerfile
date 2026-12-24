FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY ml ml
COPY static static
COPY artifacts/model.joblib artifacts/model.joblib
COPY artifacts/reports artifacts/reports
COPY data/input_template.csv data/input_template.csv
RUN useradd --create-home --uid 10001 predictiq
USER predictiq
EXPOSE 8012
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8012/api/v1/health',timeout=3)"
CMD ["uvicorn","app.main:app","--host","0.0.0.0","--port","8012"]
