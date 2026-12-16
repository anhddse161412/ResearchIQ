FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY streamlit_app.py ./

RUN uv sync --frozen --no-dev

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

EXPOSE 8000 8501

CMD ["uv", "run", "uvicorn", "researchiq.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
