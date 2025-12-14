# Agentic Financial News Interpreter

**Author:** Adam Sorenson
**Date:** December 2025
**Course:** AI Foundations - Final Project

## Overview

This project implements an **agentic pipeline** for interpreting financial news and predicting stock price impact. The system uses a modular architecture where specialized "agents" handle different tasks in the analysis pipeline.

## What Makes This "Agentic"?

An agentic system is characterized by:
- **Autonomy**: Each agent operates independently with its own logic
- **Specialization**: Agents have specific capabilities and responsibilities
- **Communication**: Agents pass structured data between each other
- **Orchestration**: A master agent coordinates the workflow

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    ORCHESTRATOR AGENT                       │
│               (Coordinates entire pipeline)                 │
└─────────────────────────────────────────────────────────────┘
                              │
    ┌─────────────────────────┼─────────────────────────┐
    ▼                         ▼                         ▼
┌───────────┐           ┌───────────┐           ┌───────────┐
│   DATA    │    ──►    │ SENTIMENT │    ──►    │  FEATURE  │
│  INGEST   │           │  ANALYSIS │           │ENGINEERING│
└───────────┘           └───────────┘           └───────────┘
                                                      │
                              ┌────────────────────────┘
                              ▼
                        ┌───────────┐           ┌───────────┐
                        │PREDICTION │    ──►    │INTERPRET  │
                        │   (NN)    │           │   ATION   │
                        └───────────┘           └───────────┘
```

## Agents

| Agent | Purpose | Technology |
|-------|---------|------------|
| **Data Ingestion** | Load and validate news data | Pandas |
| **Sentiment Analysis** | Analyze text sentiment | Rule-based NLP |
| **Feature Engineering** | Extract numerical features | NumPy, sklearn |
| **Prediction** | Predict price direction & magnitude | PyTorch Neural Network |
| **Interpretation** | Generate human-readable insights | Rule-based NLG |
| **Orchestrator** | Coordinate the pipeline | Python |

## Setup

### Prerequisites
- Python 3.10+
- GPU (optional, but recommended - supports RTX 5090 with PyTorch 2.9.1+)

### Installation with uv

```bash
# Install uv if not already installed
pip install uv

# Create virtual environment and install dependencies
uv venv
uv pip install -e .

# Or install from pyproject.toml
uv sync
```

### Alternative: pip installation

```bash
pip install -r requirements.txt
```

## Usage

### Running the Notebook

```bash
# Activate virtual environment
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate     # Windows

# Launch Jupyter
jupyter notebook notebooks/main.ipynb
```

### Quick Start in Python

```python
from src.agents import OrchestratorAgent

# Initialize and setup pipeline
orchestrator = OrchestratorAgent()
orchestrator.setup(data_path="data/raw/all-data.csv")

# Process a headline
result = orchestrator.process("Apple reports record quarterly profit")
print(orchestrator.format_result(result))
```

## Project Structure

```
financial-news-interpreter/
├── data/
│   ├── raw/                    # Original datasets
│   │   └── all-data.csv        # FinancialPhraseBank dataset
│   └── processed/              # Processed outputs
│       ├── analyzed_headlines.csv
│       └── market_impact_model.pt
├── src/
│   ├── __init__.py
│   └── agents.py               # All agent implementations
├── notebooks/
│   └── main.ipynb              # Main demonstration notebook
├── outputs/                    # Generated visualizations
├── pyproject.toml              # Project configuration
└── README.md
```

## Dataset

Uses the **FinancialPhraseBank** dataset containing ~4,800 financial news headlines with human-labeled sentiment annotations.

Source: [Kaggle - Financial Sentiment Analysis](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)

## Model Performance

The PyTorch neural network achieves:
- **Direction Prediction**: ~70% accuracy (3-class: UP/DOWN/NEUTRAL)
- **Multi-task Learning**: Simultaneously predicts direction and magnitude

## Output Example

```
======================================================================
FINANCIAL NEWS ANALYSIS RESULT
======================================================================

Headline: Apple reports record quarterly profit, beating expectations

--- Sentiment Analysis ---
Score: +0.680 (Confidence: 82.5%)
Keywords: +profit, +beat, +record

--- Features ---
Event Type: EARNINGS
Urgency: 0.50
Magnitude: 0.78

--- Prediction ---
Direction: UP (87.3%)
Expected Move: +2.15%
Probabilities: UP=87.3%, NEUTRAL=9.2%, DOWN=3.5%

--- Interpretation ---
This earnings news suggests positive price movement (increase) with
potentially significant movement (~2.2%). Confidence: HIGH (87.3%)

Key Factors:
  - Strong positive sentiment (score: 0.68)
  - Event type: EARNINGS
  - High potential impact indicators

Recommendation: CONSIDER BUY - Strong bullish signal detected.
======================================================================
```

## Requirements

- torch>=2.9.1
- pandas>=2.0.0
- numpy>=1.24.0
- scikit-learn>=1.3.0
- matplotlib>=3.7.0
- seaborn>=0.12.0
- jupyter>=1.0.0
- nltk>=3.8.0
- tqdm>=4.65.0

## License

MIT License - See LICENSE file for details.
