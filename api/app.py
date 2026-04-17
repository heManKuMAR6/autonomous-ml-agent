from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from core.graph import ml_graph
import uvicorn

app = FastAPI(
    title="Autonomous ML Pipeline Agent",
    description="LangGraph-powered agent that autonomously runs end-to-end ML pipelines",
    version="1.0.0"
)

class PipelineRequest(BaseModel):
    dataset_path: str = "data/churn_dataset.csv"

class PipelineResponse(BaseModel):
    best_model: str
    model_results: list
    report_summary: str

@app.get("/health")
def health():
    return {"status": "healthy", "service": "autonomous-ml-agent"}

@app.post("/run", response_model=PipelineResponse)
async def run_pipeline(request: PipelineRequest):
    print(f"\n[API] Starting ML pipeline on: {request.dataset_path}")

    initial_state = {
        "dataset_path": request.dataset_path,
        "df_summary": "",
        "feature_columns": [],
        "target_column": "churn",
        "model_results": [],
        "best_model": "",
        "final_report": "",
        "current_agent": ""
    }

    result = ml_graph.invoke(initial_state)

    return PipelineResponse(
        best_model=result["best_model"],
        model_results=result["model_results"],
        report_summary=result["final_report"][:500] + "..."
    )

if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=8001, reload=True)