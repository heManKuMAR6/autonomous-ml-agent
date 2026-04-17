from langgraph.graph import StateGraph, END
from core.state import AgentState
from agents.eda_agent import eda_agent
from agents.feature_agent import feature_agent
from agents.training_agent import training_agent
from agents.evaluation_agent import evaluation_agent
from agents.report_agent import report_agent

def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("eda", eda_agent)
    graph.add_node("feature_engineering", feature_agent)
    graph.add_node("training", training_agent)
    graph.add_node("evaluation", evaluation_agent)
    graph.add_node("report", report_agent)

    graph.add_edge("eda", "feature_engineering")
    graph.add_edge("feature_engineering", "training")
    graph.add_edge("training", "evaluation")
    graph.add_edge("evaluation", "report")
    graph.add_edge("report", END)

    graph.set_entry_point("eda")

    compiled = graph.compile()
    print("[Graph] Autonomous ML Pipeline compiled successfully")
    return compiled

ml_graph = build_graph()