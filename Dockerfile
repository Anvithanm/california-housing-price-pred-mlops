FROM python:3.11-slim

WORKDIR /app

# System deps for xgboost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY api ./api
COPY config ./config

RUN pip install --no-cache-dir -e .

# A model artifact is expected at /app/models/model.joblib.
# Either bake it in (COPY models ./models) or mount it at runtime:
#   docker run -p 8000:8000 -v $(pwd)/models:/app/models housing-api
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
