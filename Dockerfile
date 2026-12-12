FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY streamlit_app.py ./

RUN uv sync --frozen --no-dev

EXPOSE 8000 8501

CMD ["uv", "run", "uvicorn", "researchiq.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
