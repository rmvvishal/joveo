# Container for the public web demo (Hugging Face Spaces, Render, etc.).
# Keys come from the host's secret settings as environment variables, never from the image.
FROM python:3.12-slim

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user talent_scout ./talent_scout
COPY --chown=user samples ./samples

# Public-demo safeguards: a small free Adzuna quota must survive strangers.
ENV PORT=7860 \
    LLM_FALLBACK_MODEL=google_genai:gemini-3.5-flash-lite \
    ADZUNA_MAX_CALLS=3 \
    ADZUNA_GLOBAL_MAX_CALLS=8 \
    DEMO_DAILY_RUNS=10 \
    DEMO_IP_COOLDOWN_SECONDS=120 \
    ADZUNA_CACHE_DIR=/tmp/adzuna-cache \
    MEMORY_DB=/tmp/scout_memory.db \
    CHECKPOINT_DB=/tmp/scout_checkpoints.db

EXPOSE 7860
CMD ["sh", "-c", "uvicorn talent_scout.web:app --host 0.0.0.0 --port ${PORT}"]
