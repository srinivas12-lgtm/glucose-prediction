from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List
from datetime import datetime

router = APIRouter()

class Observation(BaseModel):
    timestamp: datetime
    glucose: float

class PredictionRequest(BaseModel):
    model: str
    horizon_minutes: int
    observations: List[Observation]

class PredictionResponse(BaseModel):
    prediction_horizon_minutes: int
    predicted_glucose: float
    model: str
    model_version: str

@router.post("/predict", response_model=PredictionResponse)
def predict_glucose(request: PredictionRequest):
    if len(request.observations) < 12:
        raise HTTPException(status_code=400, detail="Insufficient historical data. Need at least 60 mins of data (12 observations).")
    
    # Mock prediction logic (Integration point for TFT/LSTM)
    last_val = request.observations[-1].glucose
    trend = request.observations[-1].glucose - request.observations[0].glucose
    
    predicted_val = last_val + (trend * 0.1)
    
    return PredictionResponse(
        prediction_horizon_minutes=request.horizon_minutes,
        predicted_glucose=predicted_val,
        model=request.model,
        model_version="v1.0"
    )
