from fastapi import FastAPI
from pydantic import BaseModel
import joblib

# Create FastAPI application
app = FastAPI()

# Load trained model
model = joblib.load("model.pkl")

# Define input schema
class HouseData(BaseModel):
    area: float
    
# Home route
@app.get("/")
def home():
    return {"message": "ML Prediction API is running"}

# Prediction endpoint
