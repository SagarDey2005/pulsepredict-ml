# PulsePredict — Full-Stack Python & Explainable ML Web App

PulsePredict is an end-to-end **Customer Churn Prediction & Explainability Platform** built with **Python**, a **from-scratch NumPy + Pandas machine learning pipeline**, a **FastAPI REST backend**, and an **interactive HTML/CSS/JS frontend dashboard**.

## Project Architecture

```text
pulsepredict-ml/
├── backend/
│   ├── data_generator.py   # Reproducible 2,000-row SaaS/telecom churn dataset generator
│   ├── ml_engine.py        # From-scratch L2-regularized Logistic Regression, scaler, metrics & attributions
│   ├── train.py            # CLI script to generate data, train, evaluate, and serialize model JSON
│   └── main.py             # FastAPI server hosting REST endpoints + static frontend
├── frontend/
│   ├── index.html          # Single-page interactive dashboard (Predictor, Model Lab, Batch Scoring)
│   ├── styles.css          # Modern dark responsive UI
│   └── app.js              # Connects UI controls, SVG gauge, and HTML5 canvas loss chart to FastAPI
├── tests/
│   └── test_app.py         # End-to-end FastAPI TestClient & ML metric verification suite
├── requirements.txt
├── run.sh                  # One-command launcher (macOS/Linux)
└── run.bat                 # One-command launcher (Windows)
```

## Quick Start (Run in One Command)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Train, test, and start the full-stack app:**
   - **macOS / Linux:**
     ```bash
     chmod +x run.sh && ./run.sh
     ```
   - **Windows:**
     ```bat
     run.bat
     ```
   - **Or run manually:**
     ```bash
     python -m backend.train
     python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
     ```
3. Open **http://127.0.0.1:8000** in your browser (interactive Swagger API docs at **http://127.0.0.1:8000/docs**).

## Key ML & Engineering Highlights

- **From-Scratch ML Math (`backend/ml_engine.py`)**: Implements feature engineering (`charges_per_usage_hr`, one-hot contract encoding), leak-free z-score standardization fit only on the training split, stratified 80/20 splitting, vectorized gradient descent for L2-regularized binary cross-entropy, and exact rank-sum ROC-AUC.
- **Per-Prediction Explainability**: Computes each feature's exact standardized log-odds contribution (`w_i * x_i_scaled`) to surface why a specific customer is flagged as Low, Medium, or High risk alongside targeted retention recommendations.
- **Full-Stack Interactivity**: Single-customer live scoring with SVG risk gauge, interactive **Model Lab** displaying confusion matrix, training loss curve, global feature weights, **live hyperparameter retraining** (`POST /api/retrain`), and **Batch Cohort Scoring** (`POST /api/predict-batch`).
