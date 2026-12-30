FROM python:3.12-slim-bookworm AS export
WORKDIR /build
ENV TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1
RUN pip install --no-cache-dir tensorflow-cpu==2.21.0 keras==3.15.1 numpy==2.4.6
COPY export_lite.py .
COPY models/*.keras models/
RUN python export_lite.py

FROM python:3.12-slim-bookworm
WORKDIR /app
ENV DIGITRESCUE_LITE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt
COPY --from=export /build/models/*.tflite models/
COPY app.py pipeline.py reports.py ./
COPY templates/ templates/
COPY static/ static/
COPY results/*.csv results/
USER 10001
EXPOSE 7860
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-7860} --workers 1 --timeout 90 app:app"]
