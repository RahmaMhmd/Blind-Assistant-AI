# the tested data of the small reader. the archives stay in this stage
FROM python:3.12-slim AS letters

WORKDIR /letters

RUN printf '%s\n' \
        '4c99e2da3702a8a95526a78f3c631869ca14bb42cba3c62c07336dec56934689  ara.tgz' \
        'c9bddf2e2f0a214ac7918f3f4a3caf45e09ce8674fe26662ae7787ac8927f7bb  eng.tgz' > archives.sha256 \
    && printf '%s\n' \
        'e7d6494e2ef249ee97ad151eb01e0e6ae3aaf429256442ad6af534862a2a8c0f  tessdata/ara.traineddata' \
        '5dc5d8d640a212c9d6184921ba103b186f50e0fed9ee716c53e6b312b400d747  tessdata/eng.traineddata' > files.sha256 \
    && python -c "from urllib.request import urlretrieve as get; [get(f'https://registry.npmjs.org/@tesseract.js-data/{x}/-/{x}-1.0.0.tgz', f'{x}.tgz') for x in ('ara', 'eng')]" \
    && sha256sum -c archives.sha256 \
    && mkdir tessdata \
    && for lang in ara eng; do \
        tar -xzf "$lang.tgz" "package/4.0.0_best_int/$lang.traineddata.gz" \
        && gunzip -c "package/4.0.0_best_int/$lang.traineddata.gz" > "tessdata/$lang.traineddata" \
        || exit 1; done \
    && sha256sum -c files.sha256 \
    && chmod 755 tessdata && chmod 644 tessdata/*

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AI_PORT=8000 \
    AI_OCR_LETTERS_DATA=/app/models/ocr/tessdata

WORKDIR /app

# vision dependencies and paddleocr join in phase 4 P4 10 for ocr handler
ARG INSTALL_SPEECH_MODELS=0

# the small reader that checks letters and numbers of a page
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-service.txt requirements-speech.txt ./
RUN pip install --no-cache-dir -r requirements-service.txt \
    && if [ "$INSTALL_SPEECH_MODELS" = "1" ]; then \
        pip install --no-cache-dir -r requirements-speech.txt; fi

COPY src ./src
COPY contracts ./contracts
COPY configs ./configs
COPY --from=letters /letters/tessdata ./models/ocr/tessdata

RUN useradd --system --no-create-home service
USER service

EXPOSE ${AI_PORT}

HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD ["python", "-m", "src.service.healthcheck"]

CMD ["python", "-m", "src.service"]
