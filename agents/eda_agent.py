from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import AgentState

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def eda_agent(state: AgentState) -> AgentState:
    print("\n[EDA Agent] Analyzing dataset...")

    df = pd.read_csv(state["dataset_path"])

    summary = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isnull().sum().to_dict(),
        "numeric_stats": df.describe().to_dict(),
        "churn_distribution": df["churn"].value_counts().to_dict() if "churn" in df.columns else {}
    }

    summary_str = json.dumps(summary, indent=2, default=str)

    messages = [
        SystemMessage(content="You are an expert data scientist performing EDA. Be concise and insightful."),
        HumanMessage(content=f"""Analyze this dataset summary and provide key insights:
        
{summary_str}

Identify:
1. Data quality issues
2. Important patterns
3. Features likely predictive of churn
4. Recommended preprocessing steps""")
    ]

    response = llm.invoke(messages)
    print("[EDA Agent] Analysis complete")

    return {
        "df_summary": response.content,
        "feature_columns": [c for c in df.columns if c not in ["customer_id", "churn"]],
        "target_column": "churn",
        "current_agent": "eda"
    }