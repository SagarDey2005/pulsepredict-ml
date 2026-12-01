"""End-to-end verification tests for the ML pipeline and FastAPI endpoints."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def run_all_tests() -> None:
    # 1. Frontend HTML loads
    r_home = client.get("/")
    assert r_home.status_code == 200, f"Expected 200 on /, got {r_home.status_code}"
    assert "PulsePredict" in r_home.text

    # 2. Health check
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert health["roc_auc"] > 0.80, f"ROC-AUC too low: {health['roc_auc']}"

    # 3. Model metadata & metrics
    r_info = client.get("/api/model-info")
    assert r_info.status_code == 200
    info = r_info.json()
    assert len(info["loss_history"]) >= 10
    assert len(info["feature_importance"]) == 10

    # 4. Single prediction — high-risk vs low-risk sanity check
    high_risk_payload = {
        "customer_id": "TEST-HIGH",
        "tenure_months": 3,
        "monthly_charges": 115.0,
        "support_tickets": 6,
        "weekly_usage_hours": 2.0,
        "late_payments": 3,
        "contract_type": "month-to-month",
        "has_autopay": 0,
    }
    low_risk_payload = {
        "customer_id": "TEST-LOW",
        "tenure_months": 60,
        "monthly_charges": 45.0,
        "support_tickets": 0,
        "weekly_usage_hours": 25.0,
        "late_payments": 0,
        "contract_type": "two-year",
        "has_autopay": 1,
    }
    p_high = client.post("/api/predict", json=high_risk_payload).json()
    p_low = client.post("/api/predict", json=low_risk_payload).json()
    assert p_high["churn_probability"] > 0.70, f"Expected high risk, got {p_high}"
    assert p_low["churn_probability"] < 0.25, f"Expected low risk, got {p_low}"
    assert len(p_high["top_drivers"]) == 6
    assert len(p_high["recommendations"]) >= 1

    # 5. Batch prediction
    r_batch = client.post(
        "/api/predict-batch",
        json={"customers": [high_risk_payload, low_risk_payload]},
    )
    assert r_batch.status_code == 200
    batch = r_batch.json()
    assert batch["summary"]["total"] == 2
    assert batch["predictions"][0]["customer_id"] == "TEST-HIGH"

    # 6. Live retraining
    r_retrain = client.post(
        "/api/retrain",
        json={"learning_rate": 0.2, "epochs": 300, "l2_lambda": 0.01},
    )
    assert r_retrain.status_code == 200
    retrain = r_retrain.json()
    assert retrain["status"] == "retrained"
    assert retrain["metrics"]["roc_auc"] > 0.80

    print(
        f"ALL 6 END-TO-END TESTS PASSED! "
        f"(Accuracy={info['metrics']['accuracy']:.4f}, ROC-AUC={info['metrics']['roc_auc']:.4f})"
    )


if __name__ == "__main__":
    run_all_tests()
