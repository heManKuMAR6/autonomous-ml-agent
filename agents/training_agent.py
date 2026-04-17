from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier
from core.state import AgentState

def training_agent(state: AgentState) -> AgentState:
    print("\n[Training Agent] Training models...")

    df = pd.read_csv(state["dataset_path"])
    X = df[state["feature_columns"]]
    y = df[state["target_column"]]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0)
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        probs = model.predict_proba(X_test)[:, 1]

        result = {
            "model": name,
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "f1_score": round(f1_score(y_test, preds), 4),
            "roc_auc": round(roc_auc_score(y_test, probs), 4),
            "cv_score": round(cross_val_score(model, X, y, cv=5, scoring="roc_auc").mean(), 4)
        }
        results.append(result)
        print(f"[Training Agent] {name} → AUC: {result['roc_auc']} | F1: {result['f1_score']}")

    return {
        "model_results": results,
        "current_agent": "training"
    }