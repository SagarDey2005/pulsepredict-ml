"""Synthetic yet realistic SaaS/Telecom customer churn dataset generator.

Generates reproducible customer records with domain-grounded relationships
between engagement, billing friction, contract length, and churn probability.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_dataset(n_samples: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible customer churn dataset."""
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 73, size=n_samples)
    monthly_charges = np.round(rng.uniform(19.0, 125.0, size=n_samples), 2)
    support_tickets = rng.poisson(lam=1.8, size=n_samples).clip(0, 12)
    weekly_usage_hours = np.round(rng.gamma(shape=3.0, scale=4.5, size=n_samples).clip(0.5, 45.0), 1)
    late_payments = rng.poisson(lam=0.9, size=n_samples).clip(0, 8)
    contract_type = rng.choice(
        ["month-to-month", "one-year", "two-year"],
        size=n_samples,
        p=[0.52, 0.28, 0.20],
    )
    has_autopay = rng.choice([0, 1], size=n_samples, p=[0.42, 0.58])

    # Latent log-odds model reflecting realistic customer behavior
    contract_effect = np.where(
        contract_type == "month-to-month",
        1.15,
        np.where(contract_type == "one-year", -0.35, -1.25),
    )

    logits = (
        0.35
        - 0.042 * tenure_months
        + 0.022 * (monthly_charges - 60.0)
        + 0.42 * support_tickets
        - 0.11 * weekly_usage_hours
        + 0.52 * late_payments
        + contract_effect
        - 0.58 * has_autopay
        + rng.normal(0.0, 0.55, size=n_samples)
    )
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    churned = (rng.uniform(0.0, 1.0, size=n_samples) < probabilities).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i + 1001:04d}" for i in range(n_samples)],
            "tenure_months": tenure_months,
            "monthly_charges": monthly_charges,
            "support_tickets": support_tickets,
            "weekly_usage_hours": weekly_usage_hours,
            "late_payments": late_payments,
            "contract_type": contract_type,
            "has_autopay": has_autopay,
            "churned": churned,
        }
    )
    return df


def save_dataset(output_path: Path, n_samples: int = 2000, seed: int = 42) -> Path:
    """Generate and persist the CSV dataset."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset(n_samples=n_samples, seed=seed)
    df.to_csv(output_path, index=False)
    return output_path


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    target = project_root / "data" / "customers.csv"
    save_dataset(target)
    print(f"Saved dataset to {target}")
