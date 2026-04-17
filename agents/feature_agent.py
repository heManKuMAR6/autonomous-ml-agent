from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder, StandardScaler
from core.state import AgentState

def feature_agent(state: AgentState) -> AgentState:
    print("\n[Feature Agent] Engineering features...")

    df = pd.read_csv(state["dataset_path"])

    # Drop ID column
    df = df.drop(columns=["customer_id"], errors="ignore")

    # Fill missing numerics with median
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].fillna(df[col].median())

    # Fill missing categoricals with mode
    cat_cols = df.select_dtypes(include=["object"]).columns
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    # Encode categoricals
    le = LabelEncoder()
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    # Scale numerics (except target)
    feature_cols = [c for c in numeric_cols if c != "churn"]
    scaler = StandardScaler()
    df[feature_cols] = scaler.fit_transform(df[feature_cols])

    # Save processed dataset
    os.makedirs("data", exist_ok=True)
    processed_path = "data/processed_churn.csv"
    df.to_csv(processed_path, index=False)

    print(f"[Feature Agent] Saved processed dataset: {df.shape}")

    return {
        "dataset_path": processed_path,
        "feature_columns": [c for c in df.columns if c != "churn"],
        "current_agent": "feature_engineering"
    }