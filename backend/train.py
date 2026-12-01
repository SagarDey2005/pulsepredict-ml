"""CLI entry point to generate data (if needed), train, evaluate, and save the model."""

from pathlib import Path
import pandas as pd

from backend.data_generator import save_dataset
from backend.ml_engine import ChurnModel


def train_and_save(
    learning_rate: float = 0.15,
    epochs: int = 400,
    l2_lambda: float = 0.01,
) -> ChurnModel:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "customers.csv"
    model_path = project_root / "models" / "churn_model.json"

    if not data_path.exists():
        save_dataset(data_path)

    df = pd.read_csv(data_path)
    model = ChurnModel()
    metrics = model.fit(
        df,
        learning_rate=learning_rate,
        epochs=epochs,
        l2_lambda=l2_lambda,
    )
    model.save(model_path)

    print("=== PulsePredict Model Training Complete ===")
    print(f"Dataset: {data_path} ({len(df)} records)")
    print(f"Saved model: {model_path}")
    print(
        f"Accuracy: {metrics['accuracy']:.4f} | Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | F1: {metrics['f1_score']:.4f} | ROC-AUC: {metrics['roc_auc']:.4f}"
    )
    return model


if __name__ == "__main__":
    train_and_save()
