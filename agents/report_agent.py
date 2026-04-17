from dotenv import load_dotenv
load_dotenv()

import json
import os
from datetime import datetime
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from core.state import AgentState

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

def report_agent(state: AgentState) -> AgentState:
    print("\n[Report Agent] Generating final report...")

    messages = [
        SystemMessage(content="You are a senior data scientist writing an executive ML report."),
        HumanMessage(content=f"""Write a professional ML pipeline report based on:

EDA Insights:
{state['df_summary']}

Model Results:
{json.dumps(state['model_results'], indent=2)}

Best Model: {state['best_model']}

Include: Executive Summary, Data Quality, Model Comparison, Recommendation, Next Steps.""")
    ]

    response = llm.invoke(messages)

    # Save report to file
    os.makedirs("reports", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"reports/ml_report_{timestamp}.md"

    with open(report_path, "w") as f:
        f.write(response.content)

    print(f"[Report Agent] Report saved: {report_path}")

    return {
        "final_report": response.content,
        "current_agent": "report"
    }