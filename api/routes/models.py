from fastapi import APIRouter

router = APIRouter()

@router.get("/model-info")
def get_model_info():
    return {
        "active_models": [
            {"id": "tft-v1", "name": "TFT", "horizon_minutes": [30, 60]},
            {"id": "lstm-v1", "name": "LSTM", "horizon_minutes": [30, 60]}
        ]
    }
