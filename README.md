# Enterprise Knowledge Copilot

RAG + Agentic AI system using LangGraph

## Setup
pip install -r requirements.txt

## Build Index
python scripts/build_index.py

## Run
python main.py

# Virtual Env
python -m venv .venv
.venv\Scripts\activate

deactivate

$env:PYTHONPATH="."