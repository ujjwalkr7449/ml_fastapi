from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import joblib
import logging
import uuid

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
@app.post("/predict")
def predict(data: HouseData):

    # Get input
    area = data.area

    # Make prediction
    prediction = model.predict([[area]])

    # Return result
    return {
        "area": area,
        "predicted_price": round(float(prediction[0]), 2)
    }

