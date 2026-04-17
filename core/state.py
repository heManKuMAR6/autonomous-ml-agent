
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    dataset_path: str
    df_summary: str
    feature_columns: list
    target_column: str
    model_results: Annotated[list, operator.add]
    best_model: str
    final_report: str
    current_agent: str