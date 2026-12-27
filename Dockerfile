FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AI_PORT=8000

WORKDIR /app

# vision dependencies and paddleocr join in phase 4 P4 10 for ocr handler
ARG INSTALL_SPEECH_MODELS=0

# the small reader that checks letters and numbers of a page
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-ara tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-service.txt requirements-speech.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt \
    && if [ "$INSTALL_SPEECH_MODELS" = "1" ]; then \
        pip install --no-cache-dir -r requirements-speech.txt; fi

COPY src ./src
COPY contracts ./contracts
COPY configs ./configs

RUN useradd --system --no-create-home service
USER service

EXPOSE ${AI_PORT}

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-m", "src.service.healthcheck"]

CMD ["python", "-m", "src.service"]
