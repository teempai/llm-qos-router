FROM docker.io/library/python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY llm_qos_router ./llm_qos_router

RUN pip install --no-cache-dir .

EXPOSE 4000

CMD ["llm-qos-router"]
