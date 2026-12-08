from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from pathlib import Path
import sqlite3
import joblib
import logging
import uuid

# -----------------------------
# Configuration
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
DB_PATH = BASE_DIR / "predictions.db"

MODEL_VERSION = "1.0.0"
model = None

# Logging configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# -----------------------------
# Database
# -----------------------------

def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT,
                area REAL,
                prediction REAL,
                model_version TEXT
            )
        """)
def save_prediction(request_id, area, prediction):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO predictions
            (request_id, area, prediction, model_version)
            VALUES (?, ?, ?, ?)
            """,
            (request_id, area, prediction, MODEL_VERSION)
        )
        
# Load model when app starts

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model

    if not MODEL_PATH.exists():
        raise RuntimeError("Model file not found. Train the model first.")

    model = joblib.load(MODEL_PATH)
    init_db()

    logger.info("ML model loaded successfully")

    yield

    logger.info("API shutting down")
# -----------------------------
# FastAPI application
# -----------------------------

app = FastAPI(
    title="ML Prediction API",
    description="Production-style House Price Prediction API",
    version=MODEL_VERSION,
    lifespan=lifespan
)

# CORS configuration
# -----------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)
# -----------------------------
# Input schemas
# -----------------------------

class HouseData(BaseModel):
    area: float = Field(
        gt=0,
        le=100000,
        description="House area in square feet"
    )
class BatchHouseData(BaseModel):
    areas: list[float] = Field(
        min_length=1,
        max_length=100
    )
# -----------------------------
# Helper function
# -----------------------------

def get_model():
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not available"
        )

    return model

# -----------------------------
# Home endpoint
# -----------------------------

@app.get("/")
def home():
    return {
        "message": "ML Prediction API is running",
        "version": MODEL_VERSION
    }
# -----------------------------
# Health check
# -----------------------------

@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "unavailable",
        "model_loaded": model is not None
    }
# -----------------------------
# Model information
# -----------------------------

@app.get("/model-info")
def model_info():
    get_model()

    return {
        "model_name": "Linear Regression",
        "model_version": MODEL_VERSION,
        "framework": "Scikit-learn"
    }
# -----------------------------
# Batch prediction
# -----------------------------

@app.post("/predict/batch")
def batch_predict(data: BatchHouseData):

    ml_model = get_model()

    if any(area <= 0 or area > 100000 for area in data.areas):
        raise HTTPException(
            status_code=422,
            detail="Every area must be between 0 and 100000"
        )

    try:
        results = ml_model.predict(
            [[area] for area in data.areas]
        )

        request_id = str(uuid.uuid4())

        predictions = []

        for area, result in zip(data.areas, results):
            prediction = float(result)

            save_prediction(
                request_id,
                area,
                prediction
            )

            predictions.append({
                "area": area,
                "predicted_price": round(prediction, 2)
            })

        return {
            "request_id": request_id,
            "predictions": predictions,
            "model_version": MODEL_VERSION
        }

    except Exception:
        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Batch prediction failed"
        )

# -----------------------------
# Prediction history
# -----------------------------

@app.get("/history")
def prediction_history(limit: int = 10):

    if not 1 <= limit <= 100:
        raise HTTPException(
            status_code=422,
            detail="Limit must be between 1 and 100"
        )
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row

        rows = conn.execute(
            """
            SELECT * FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()
         return {
        "total": len(rows),
        "history": [dict(row) for row in rows]
    }



