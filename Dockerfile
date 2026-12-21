FROM python:3.13-slim

WORKDIR /app

COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY src/ src/
COPY conf/ conf/

ARG MODEL_REPO=cmertenok/flower-classifier
RUN hf download ${MODEL_REPO} --local-dir models

ENV PYTHONPATH=/app/src

RUN useradd --create-home appuser
USER appuser

EXPOSE 8000

CMD ["uvicorn", "flower_classifier.flower_web:app", "--host", "0.0.0.0", "--port", "8000"]