"""FastAPI prediction service for the California housing model.

Run locally:  uvicorn api.main:app --reload
Docs:         http://localhost:8000/docs
"""
from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from housing.predict import load_model, predict

app = FastAPI(
    title="California Housing Price API",
    description="Serves the XGBoost model trained from the MLOps pipeline.",
    version="0.1.0",
)


class HousingFeatures(BaseModel):
    """Input features expected by the model (the 5 selected features)."""

    MedInc: float = Field(..., description="Median income in block group", example=3.5)
    AveRooms: float = Field(..., description="Average number of rooms", example=5.2)
    AveBedrms: float = Field(..., description="Average number of bedrooms", example=1.0)
    AveOccup: float = Field(..., description="Average household occupancy", example=3.0)
    BedroomsPerRoom: float = Field(..., description="Engineered: AveBedrms / AveRooms", example=0.2)


class PredictionResponse(BaseModel):
    predicted_median_house_value: float


@app.get("/health")
def health() -> dict:
    """Liveness check that also confirms the model artifact loads."""
    try:
        artifact = load_model()
        return {"status": "ok", "features": artifact["features"]}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(payload: HousingFeatures) -> PredictionResponse:
    """Return the predicted median house value for one record."""
    try:
        value = predict([payload.model_dump()])[0]
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained yet. Run training first.")
    return PredictionResponse(predicted_median_house_value=value)
