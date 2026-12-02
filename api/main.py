from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import prediction, health, models

app = FastAPI(title="GlucoPredict AI", description="AI-Based Blood Glucose Forecasting System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, tags=["Health"])
app.include_router(prediction.router, tags=["Prediction"])
app.include_router(models.router, tags=["Models"])

@app.get("/")
def read_root():
    return {"message": "Welcome to GlucoPredict AI Backend"}
