# Autonomous ML Pipeline Agent

A LangGraph-powered agentic system that autonomously executes end-to-end machine learning pipelines — from raw data to trained models and executive reports — without human intervention.

## Agent Pipeline
Raw Dataset (CSV)
↓
[EDA Agent]                 → Analyzes data quality, patterns, distributions
↓
[Feature Engineering Agent] → Handles nulls, encodes categoricals, scales numerics
↓
[Training Agent]            → Trains Logistic Regression, Random Forest, XGBoost
↓
[Evaluation Agent]          → Compares models, selects best by ROC-AUC
↓
[Report Agent]              → Generates executive markdown report
↓
REST API Response (FastAPI)

## Results on Customer Churn Dataset

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 74.5% | 0.370 | 0.714 |
| Random Forest | 75.0% | 0.342 | 0.759 |
| XGBoost | 70.0% | 0.375 | 0.661 |

**Best Model: Random Forest (AUC: 0.759)**

## Tech Stack

- **LangGraph** — Multi-agent orchestration and state management
- **LangChain + OpenAI** — LLM-powered EDA analysis and report generation
- **Scikit-learn** — ML models and evaluation metrics
- **XGBoost** — Gradient boosting classifier
- **FastAPI** — Production REST API
- **Pandas + NumPy** — Data processing and feature engineering

## Key Features

- Fully autonomous — no human intervention required
- Handles missing values, categorical encoding, feature scaling automatically
- Trains and compares multiple models in a single pipeline run
- LLM-generated EDA insights and executive reports saved to disk
- REST API endpoint for integration into any system

## Project Structure
autonomous_ml_agent/
├── agents/
│   ├── eda_agent.py          # Data analysis and insight generation
│   ├── feature_agent.py      # Preprocessing and feature engineering
│   ├── training_agent.py     # Multi-model training and evaluation
│   ├── evaluation_agent.py   # Model comparison and selection
│   └── report_agent.py       # Executive report generation
├── core/
│   ├── state.py              # Shared AgentState schema
│   └── graph.py              # LangGraph pipeline definition
├── data/
│   ├── generate_data.py      # Sample dataset generator
│   └── churn_dataset.csv     # Generated dataset
├── reports/                  # Auto-generated ML reports
├── api/
│   └── app.py                # FastAPI REST API
└── requirements.txt

## Setup

```bash
git clone https://github.com/heManKuMAR6/autonomous-ml-agent.git
cd autonomous_ml_agent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
brew install libomp  # Mac only — required for XGBoost
echo "OPENAI_API_KEY=your_key_here" > .env
python3 data/generate_data.py
python3 -m uvicorn api.app:app --reload --port 8001
```

## Usage

```bash
curl -X POST http://localhost:8001/run \
  -H "Content-Type: application/json" \
  -d '{"dataset_path": "data/churn_dataset.csv"}'
```

Interactive docs: `http://localhost:8001/docs`