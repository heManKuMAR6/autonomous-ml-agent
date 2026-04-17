from dotenv import load_dotenv
load_dotenv()

import json
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import AgentState

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def evaluation_agent(state: AgentState) -> AgentState:
    print("\n[Evaluation Agent] Evaluating results...")

    results_str = json.dumps(state["model_results"], indent=2)

    messages = [
        SystemMessage(content="You are an expert ML engineer evaluating model performance."),
        HumanMessage(content=f"""Compare these model results and recommend the best one:

{results_str}

Consider: accuracy, f1_score, roc_auc, cv_score.
State which model wins and why in 3-4 sentences.""")
    ]

    response = llm.invoke(messages)

    # Pick best by ROC AUC
    best = max(state["model_results"], key=lambda x: x["roc_auc"])

    print(f"[Evaluation Agent] Best model: {best['model']}")

    return {
        "best_model": best["model"],
        "current_agent": "evaluation"
    }