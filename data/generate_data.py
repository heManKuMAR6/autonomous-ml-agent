# data/generate_data.py

"""
SAMPLE DATASET GENERATOR

Generates a realistic customer churn dataset with:
- Numerical features: age, tenure, monthly charges etc.
- Categorical features: contract type, payment method etc.
- Missing values: intentionally added to test our Feature Engineering Agent
- Class imbalance: more non-churned than churned (realistic)

Why inject missing values and noise?
Because a clean dataset isn't realistic. Our Feature Engineering
Agent needs something real to work with — handling nulls,
encoding categoricals, and scaling numerics.
"""

import pandas as pd
import numpy as np
import os

np.random.seed(42)
N = 1000  # number of customers


def generate_churn_dataset():

    print("[Data Generator] Creating customer churn dataset...")

    # ── Numerical Features ──
    age = np.random.randint(18, 75, N)
    tenure_months = np.random.randint(1, 72, N)
    monthly_charges = np.round(np.random.uniform(20, 120, N), 2)
    total_charges = np.round(monthly_charges * tenure_months + np.random.normal(0, 50, N), 2)
    num_products = np.random.randint(1, 5, N)
    support_calls = np.random.randint(0, 10, N)
    satisfaction_score = np.random.randint(1, 6, N)

    # ── Categorical Features ──
    contract_type = np.random.choice(
        ["Month-to-Month", "One Year", "Two Year"],
        N, p=[0.5, 0.3, 0.2]
    )
    payment_method = np.random.choice(
        ["Credit Card", "Bank Transfer", "Electronic Check", "Mailed Check"],
        N
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber Optic", "No"],
        N, p=[0.4, 0.4, 0.2]
    )
    gender = np.random.choice(["Male", "Female"], N)

    # ── Target: Churn ──
    # Higher churn probability for:
    # - Month-to-Month contracts
    # - High support calls
    # - Low satisfaction scores
    churn_prob = (
        0.1
        + 0.3 * (contract_type == "Month-to-Month")
        + 0.02 * support_calls
        - 0.05 * satisfaction_score
        + 0.001 * monthly_charges
    )
    churn_prob = np.clip(churn_prob, 0, 1)
    churn = (np.random.uniform(0, 1, N) < churn_prob).astype(int)

    # ── Build DataFrame ──
    df = pd.DataFrame({
        "customer_id": [f"CUST_{i:04d}" for i in range(N)],
        "age": age,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "total_charges": total_charges,
        "num_products": num_products,
        "support_calls": support_calls,
        "satisfaction_score": satisfaction_score,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "gender": gender,
        "churn": churn
    })

    # ── Inject Missing Values (realistic) ──
    # ~5% missing in these columns
    for col in ["monthly_charges", "satisfaction_score", "internet_service"]:
        missing_idx = np.random.choice(df.index, size=int(N * 0.05), replace=False)
        df.loc[missing_idx, col] = np.nan

    # ── Save ──
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/churn_dataset.csv", index=False)

    print(f"[Data Generator] Dataset created: {N} rows, {df.shape[1]} columns")
    print(f"[Data Generator] Churn rate: {churn.mean():.1%}")
    print(f"[Data Generator] Missing values injected in: monthly_charges, satisfaction_score, internet_service")
    print(f"[Data Generator] Saved to: data/churn_dataset.csv")


if __name__ == "__main__":
    generate_churn_dataset()