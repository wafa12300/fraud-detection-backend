from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import os

# =========================
# APP INIT
# =========================
app = FastAPI(title="Fraud Detection API")

# =========================
# CORS (React permission)
# =========================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # في production تحط domain متاع frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =========================
# LOAD MODEL + SCALER
# =========================
MODEL_PATH = "models/model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = None
scaler = None

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded")

if os.path.exists(SCALER_PATH):
    scaler = joblib.load(SCALER_PATH)
    print("✅ Scaler loaded")

# =========================
# INPUT FORMAT
# =========================
class InputData(BaseModel):
    amount: float
    time: float
    country_risk: float

# =========================
# PREDICT ENDPOINT
# =========================
@app.post("/predict")
def predict(data: InputData):

    # input vector
    x = np.array([[data.amount, data.time, data.country_risk]])

    # scaling if exists
    if scaler is not None:
        x = scaler.transform(x)

    # prediction
    if model is not None:
        score = float(model.predict(x)[0])
    else:
        # fallback logic (for testing only)
        score = float(np.mean(x))

    # threshold decision
    threshold = 0.7
    fraud = score > threshold

    return {
        "fraud_score": score,
        "fraud": fraud
    }

# =========================
# HEALTH CHECK
# =========================
@app.get("/")
def home():
    return {"message": "🚀 Fraud Detection API is running"}