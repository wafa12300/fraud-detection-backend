from fastapi import FastAPI
from pydantic import BaseModel
import torch
import torch.nn as nn

app = FastAPI()

# ✅ Route home (corrige ton 404)
@app.get("/")
def home():
    return {"message": "Fraud Detection API is running 🚀"}

# ✅ Modèle de données
class Transaction(BaseModel):
    user_id: int
    amount: float
    merchant: str
    location: str

# ✅ Modèle AutoEncoder
class AutoEncoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8)
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

# ✅ Initialisation modèle
model = AutoEncoder(4)
model.eval()

# ✅ Fonction de prédiction
def predict_model(transaction: Transaction):
    features = torch.tensor([
        transaction.user_id / 1000,
        transaction.amount / 10000,
        len(transaction.merchant),
        len(transaction.location)
    ], dtype=torch.float32)

    with torch.no_grad():
        pred = model(features)
        score = torch.mean((features - pred) ** 2).item()
        prediction = "fraud" if score > 0.7 else "legit"

    return score, prediction

# ✅ Endpoint /predict
@app.post("/predict")
def predict(transaction: Transaction):
    score, prediction = predict_model(transaction)
    return {
        "user_id": transaction.user_id,
        "amount": transaction.amount,
        "merchant": transaction.merchant,
        "location": transaction.location,
        "score": score,
        "prediction": prediction
    }