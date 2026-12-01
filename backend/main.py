"""FastAPI backend serving the PulsePredict ML API and interactive frontend."""

from pathlib import Path
from typing import List, Literal, Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.data_generator import save_dataset
from backend.ml_engine import ChurnModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "customers.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "churn_model.json"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="PulsePredict — Customer Churn ML API",
    description="Full-stack Python + NumPy ML engine with real-time explainable predictions.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CustomerInput(BaseModel):
    customer_id: Optional[str] = Field(default="CUST-NEW", description="Optional customer identifier")
    tenure_months: int = Field(..., ge=0, le=120, description="Months the customer has been active")
    monthly_charges: float = Field(..., ge=5.0, le=500.0, description="Monthly billing amount ($)")
    support_tickets: int = Field(..., ge=0, le=50, description="Support tickets opened in last 90 days")
    weekly_usage_hours: float = Field(..., ge=0.0, le=168.0, description="Average weekly product usage hours")
    late_payments: int = Field(..., ge=0, le=24, description="Number of late payments in last 12 months")
    contract_type: Literal["month-to-month", "one-year", "two-year"] = Field(
        ..., description="Subscription contract term"
    )
    has_autopay: int = Field(..., ge=0, le=1, description="1 if AutoPay is enabled, 0 otherwise")


class BatchPredictRequest(BaseModel):
    customers: List[CustomerInput] = Field(..., min_items=1, max_items=500)


class RetrainRequest(BaseModel):
    learning_rate: float = Field(default=0.15, gt=0.001, le=2.0)
    epochs: int = Field(default=400, ge=50, le=2000)
    l2_lambda: float = Field(default=0.01, ge=0.0, le=1.0)


def _load_or_train_model() -> ChurnModel:
    if MODEL_PATH.exists():
        return ChurnModel.load(MODEL_PATH)
    if not DATA_PATH.exists():
        save_dataset(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    model = ChurnModel()
    model.fit(df)
    model.save(MODEL_PATH)
    return model


MODEL: ChurnModel = _load_or_train_model()

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_file)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model_loaded": MODEL is not None,
        "roc_auc": MODEL.metrics.get("roc_auc"),
    }


@app.get("/api/model-info")
def get_model_info() -> dict:
    return {
        "algorithm": "L2-Regularized Logistic Regression (NumPy From-Scratch)",
        "metrics": MODEL.metrics,
        "hyperparams": MODEL.hyperparams,
        "dataset_summary": MODEL.dataset_summary,
        "loss_history": MODEL.loss_history,
        "feature_importance": MODEL.global_feature_importance(),
    }


@app.post("/api/predict")
def predict_single(customer: CustomerInput) -> dict:
    result = MODEL.predict_one(customer.dict())
    result["customer_id"] = customer.customer_id
    return result


@app.post("/api/predict-batch")
def predict_batch(payload: BatchPredictRequest) -> dict:
    results = []
    high_risk = 0
    medium_risk = 0
    low_risk = 0

    for item in payload.customers:
        pred = MODEL.predict_one(item.dict())
        tier = pred["risk_tier"]
        if tier == "High":
            high_risk += 1
        elif tier == "Medium":
            medium_risk += 1
        else:
            low_risk += 1

        results.append(
            {
                "customer_id": item.customer_id,
                "churn_probability": pred["churn_probability"],
                "churn_percentage": pred["churn_percentage"],
                "risk_tier": tier,
                "top_driver": pred["top_drivers"][0]["label"] if pred["top_drivers"] else "N/A",
                "primary_action": pred["recommendations"][0] if pred["recommendations"] else "",
            }
        )

    results.sort(key=lambda r: r["churn_probability"], reverse=True)
    avg_prob = round(sum(r["churn_probability"] for r in results) / len(results), 4)

    return {
        "summary": {
            "total": len(results),
            "high_risk": high_risk,
            "medium_risk": medium_risk,
            "low_risk": low_risk,
            "avg_churn_probability": avg_prob,
        },
        "predictions": results,
    }


@app.post("/api/retrain")
def retrain_model(config: RetrainRequest) -> dict:
    global MODEL
    if not DATA_PATH.exists():
        save_dataset(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    new_model = ChurnModel()
    new_model.fit(
        df,
        learning_rate=config.learning_rate,
        epochs=config.epochs,
        l2_lambda=config.l2_lambda,
    )
    new_model.save(MODEL_PATH)
    MODEL = new_model
    return {
        "status": "retrained",
        "metrics": MODEL.metrics,
        "hyperparams": MODEL.hyperparams,
        "loss_history": MODEL.loss_history,
        "feature_importance": MODEL.global_feature_importance(),
    }
