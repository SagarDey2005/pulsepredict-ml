"""From-scratch NumPy + Pandas Machine Learning pipeline for Customer Churn.

Implements:
- Feature engineering and one-hot encoding
- Z-score feature standardization
- Stratified train/test splitting
- L2-regularized Logistic Regression trained via gradient descent
- Full evaluation suite (Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix)
- Per-prediction feature attribution explainability
- JSON model serialization
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "weekly_usage_hours",
    "late_payments",
    "has_autopay",
    "contract_month_to_month",
    "contract_one_year",
    "contract_two_year",
    "charges_per_usage_hr",
]

FEATURE_LABELS = {
    "tenure_months": "Account Tenure (Months)",
    "monthly_charges": "Monthly Charges ($)",
    "support_tickets": "Support Tickets (90d)",
    "weekly_usage_hours": "Weekly Usage Hours",
    "late_payments": "Late Payments (12m)",
    "has_autopay": "AutoPay Enabled",
    "contract_month_to_month": "Month-to-Month Contract",
    "contract_one_year": "One-Year Contract",
    "contract_two_year": "Two-Year Contract",
    "charges_per_usage_hr": "Cost per Usage Hour",
}


def engineer_features(df: pd.DataFrame) -> np.ndarray:
    """Transform raw customer records into the numeric model feature matrix."""
    work = df.copy()
    contract = work["contract_type"].astype(str).str.lower().str.strip()
    work["contract_month_to_month"] = (contract == "month-to-month").astype(float)
    work["contract_one_year"] = (contract == "one-year").astype(float)
    work["contract_two_year"] = (contract == "two-year").astype(float)
    work["charges_per_usage_hr"] = work["monthly_charges"].astype(float) / (
        work["weekly_usage_hours"].astype(float).clip(lower=0.5) * 4.0
    )
    return work[FEATURE_COLUMNS].astype(float).to_numpy()


def stratified_split(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Perform a reproducible stratified train/test split."""
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    test_idx: List[int] = []

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)
        split_at = int(len(indices) * (1.0 - test_size))
        train_idx.extend(indices[:split_at].tolist())
        test_idx.extend(indices[split_at:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid activation."""
    z_clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_roc_auc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    """Compute ROC-AUC using the exact rank-sum (Mann-Whitney U) formula."""
    y_true = y_true.astype(int)
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return 0.5

    order = np.argsort(y_scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(y_scores) + 1, dtype=float)

    # Handle tied scores by averaging ranks
    sorted_scores = y_scores[order]
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        if j > i:
            avg_rank = (i + 1 + j + 1) / 2.0
            ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    pos_rank_sum = np.sum(ranks[y_true == 1])
    auc = (pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """Compute classification metrics and confusion matrix."""
    y_pred = (y_prob >= threshold).astype(int)
    y_true = y_true.astype(int)

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    total = max(len(y_true), 1)
    accuracy = (tp + tn) / total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    roc_auc = compute_roc_auc(y_true, y_prob)

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "test_samples": int(len(y_true)),
    }


class ChurnModel:
    """L2-regularized Logistic Regression classifier with standardization & explainability."""

    def __init__(self) -> None:
        self.weights: np.ndarray = np.zeros(len(FEATURE_COLUMNS), dtype=float)
        self.bias: float = 0.0
        self.mean: np.ndarray = np.zeros(len(FEATURE_COLUMNS), dtype=float)
        self.std: np.ndarray = np.ones(len(FEATURE_COLUMNS), dtype=float)
        self.metrics: Dict[str, Any] = {}
        self.loss_history: List[Dict[str, float]] = []
        self.hyperparams: Dict[str, Any] = {}
        self.dataset_summary: Dict[str, Any] = {}

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std

    def fit(
        self,
        df: pd.DataFrame,
        learning_rate: float = 0.15,
        epochs: int = 400,
        l2_lambda: float = 0.01,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Train the model on a customer DataFrame and record evaluation metrics."""
        X_raw = engineer_features(df)
        y = df["churned"].astype(int).to_numpy()

        X_train_raw, X_test_raw, y_train, y_test = stratified_split(
            X_raw, y, test_size=test_size, seed=seed
        )

        # Fit scaler strictly on training data to prevent data leakage
        self.mean = X_train_raw.mean(axis=0)
        self.std = X_train_raw.std(axis=0)
        self.std = np.where(self.std < 1e-8, 1.0, self.std)

        X_train = self._standardize(X_train_raw)
        X_test = self._standardize(X_test_raw)

        n_samples, n_features = X_train.shape
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.loss_history = []

        record_every = max(epochs // 25, 1)

        for epoch in range(1, epochs + 1):
            logits = X_train @ self.weights + self.bias
            probs = sigmoid(logits)

            error = probs - y_train
            grad_w = (X_train.T @ error) / n_samples + l2_lambda * self.weights
            grad_b = float(np.mean(error))

            self.weights -= learning_rate * grad_w
            self.bias -= learning_rate * grad_b

            if epoch == 1 or epoch == epochs or epoch % record_every == 0:
                eps = 1e-12
                bce = -np.mean(
                    y_train * np.log(np.clip(probs, eps, 1 - eps))
                    + (1 - y_train) * np.log(np.clip(1 - probs, eps, 1 - eps))
                )
                reg = 0.5 * l2_lambda * float(np.sum(self.weights**2))
                self.loss_history.append(
                    {"epoch": epoch, "loss": round(float(bce + reg), 4)}
                )

        test_probs = sigmoid(X_test @ self.weights + self.bias)
        self.metrics = evaluate_predictions(y_test, test_probs)
        self.hyperparams = {
            "learning_rate": learning_rate,
            "epochs": epochs,
            "l2_lambda": l2_lambda,
            "test_size": test_size,
        }
        self.dataset_summary = {
            "total_records": int(len(df)),
            "train_records": int(len(y_train)),
            "test_records": int(len(y_test)),
            "churn_rate": round(float(y.mean()), 4),
        }
        return self.metrics

    def predict_one(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """Predict churn probability, risk tier, feature attributions, and retention tips."""
        df = pd.DataFrame([record])
        X_raw = engineer_features(df)
        X_scaled = self._standardize(X_raw)[0]

        contributions = self.weights * X_scaled
        logit = float(np.sum(contributions) + self.bias)
        prob = float(sigmoid(np.array([logit]))[0])

        if prob >= 0.65:
            risk_tier = "High"
        elif prob >= 0.35:
            risk_tier = "Medium"
        else:
            risk_tier = "Low"

        attributions = [
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "impact": round(float(contributions[idx]), 4),
                "direction": "increases_risk" if contributions[idx] > 0 else "reduces_risk",
            }
            for idx, col in enumerate(FEATURE_COLUMNS)
        ]
        attributions.sort(key=lambda item: abs(item["impact"]), reverse=True)

        recommendations = self._build_recommendations(record, prob)

        return {
            "churn_probability": round(prob, 4),
            "churn_percentage": round(prob * 100, 1),
            "risk_tier": risk_tier,
            "prediction": int(prob >= 0.5),
            "top_drivers": attributions[:6],
            "recommendations": recommendations,
        }

    @staticmethod
    def _build_recommendations(record: Dict[str, Any], prob: float) -> List[str]:
        tips: List[str] = []
        if str(record.get("contract_type", "")).lower() == "month-to-month":
            tips.append("Offer a 15% annual contract upgrade incentive to lock in tenure.")
        if int(record.get("support_tickets", 0)) >= 3:
            tips.append("Escalate account to a dedicated customer success manager for root-cause review.")
        if int(record.get("late_payments", 0)) >= 2 or int(record.get("has_autopay", 1)) == 0:
            tips.append("Encourage AutoPay enrollment with a one-time billing credit to reduce payment friction.")
        if float(record.get("weekly_usage_hours", 10.0)) < 6.0:
            tips.append("Trigger an onboarding/feature-adoption walkthrough to lift weekly product engagement.")
        if not tips:
            if prob < 0.35:
                tips.append("Account looks healthy — enroll in referral or advocacy program.")
            else:
                tips.append("Schedule a proactive quarterly check-in to review value delivered.")
        return tips[:3]

    def global_feature_importance(self) -> List[Dict[str, Any]]:
        """Return standardized weights sorted by absolute magnitude."""
        items = [
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "weight": round(float(self.weights[idx]), 4),
                "direction": "increases_risk" if self.weights[idx] > 0 else "reduces_risk",
            }
            for idx, col in enumerate(FEATURE_COLUMNS)
        ]
        items.sort(key=lambda x: abs(x["weight"]), reverse=True)
        return items

    def save(self, path: Path) -> None:
        """Persist trained model parameters and metadata to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_columns": FEATURE_COLUMNS,
            "weights": self.weights.tolist(),
            "bias": self.bias,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "metrics": self.metrics,
            "loss_history": self.loss_history,
            "hyperparams": self.hyperparams,
            "dataset_summary": self.dataset_summary,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ChurnModel":
        """Load a trained model from JSON."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        model = cls()
        model.weights = np.array(payload["weights"], dtype=float)
        model.bias = float(payload["bias"])
        model.mean = np.array(payload["mean"], dtype=float)
        model.std = np.array(payload["std"], dtype=float)
        model.metrics = payload["metrics"]
        model.loss_history = payload["loss_history"]
        model.hyperparams = payload["hyperparams"]
        model.dataset_summary = payload["dataset_summary"]
        return model
