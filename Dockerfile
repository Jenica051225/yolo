FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system app \
    && useradd --system --gid app --create-home app

ENV YOLO_CONFIG_DIR=/app/.config/Ultralytics

COPY requirements-cpu.txt requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-cpu.txt \
    && python -m pip install -r requirements.txt

COPY app ./app
RUN mkdir -p /app/outputs /app/.config/Ultralytics \
    && chown -R app:app /app

USER app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
