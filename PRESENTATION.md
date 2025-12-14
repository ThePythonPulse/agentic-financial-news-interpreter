# Agentic Financial News Interpreter
## Presentation Guide

**Author:** Adam Sorenson
**Date:** December 2025
**Course:** AI Foundations - Final Project

---

## Slide 1: Title & Introduction

### Agentic Financial News Interpreter
*Predicting Stock Price Impact from News Headlines*

- **Goal**: Build an AI system that reads financial news and predicts how stocks will move
- **Approach**: Agentic architecture with specialized components
- **Technologies**: Python, PyTorch, NLP, Machine Learning

---

## Slide 2: What is an "Agentic" System?

### Key Characteristics

```
Traditional Pipeline:                 Agentic Architecture:

   Input                                Input
     │                                    │
     ▼                                    ▼
┌─────────┐                      ┌─────────────────┐
│ Step 1  │                      │  ORCHESTRATOR   │
└────┬────┘                      │    (Master)     │
     │                           └───────┬─────────┘
     ▼                                   │
┌─────────┐                    ┌─────────┼─────────┐
│ Step 2  │                    ▼         ▼         ▼
└────┬────┘               ┌───────┐ ┌───────┐ ┌───────┐
     │                    │Agent 1│ │Agent 2│ │Agent 3│
     ▼                    │(Data) │ │(Sent.)│ │(Pred.)│
┌─────────┐               └───┬───┘ └───┬───┘ └───┬───┘
│ Step 3  │                   └─────────┼─────────┘
└────┬────┘                             │
     │                                  ▼
     ▼                              Output
  Output
```

### Agentic Benefits:
1. **Modularity** - Each agent can be tested/updated independently
2. **Specialization** - Agents are experts in their domain
3. **Scalability** - Easy to add new agents
4. **Interpretability** - Clear data flow between components

---

## Slide 3: System Architecture Overview

```
                         ┌─────────────────────────────────────────┐
                         │          ORCHESTRATOR AGENT             │
                         │     Coordinates the entire pipeline     │
                         └────────────────────┬────────────────────┘
                                              │
          ┌───────────────────────────────────┼───────────────────────────────────┐
          │                                   │                                   │
          ▼                                   ▼                                   ▼
┌─────────────────────┐           ┌─────────────────────┐           ┌─────────────────────┐
│  DATA INGESTION     │           │  SENTIMENT ANALYSIS │           │  FEATURE            │
│      AGENT          │    ──►    │      AGENT          │    ──►    │  ENGINEERING        │
│                     │           │                     │           │      AGENT          │
│ • Load CSV files    │           │ • Keyword matching  │           │ • Extract 7 features│
│ • Validate quality  │           │ • Score calculation │           │ • Normalize data    │
│ • Clean text data   │           │ • Confidence rating │           │ • Prepare for ML    │
└─────────────────────┘           └─────────────────────┘           └──────────┬──────────┘
                                                                               │
                                              ┌────────────────────────────────┘
                                              │
                                              ▼
                              ┌─────────────────────┐           ┌─────────────────────┐
                              │  PREDICTION AGENT   │           │  INTERPRETATION     │
                              │                     │    ──►    │      AGENT          │
                              │ • PyTorch Neural Net│           │                     │
                              │ • Direction (3-way) │           │ • Generate summary  │
                              │ • Magnitude (%)     │           │ • Identify factors  │
                              └─────────────────────┘           │ • Recommendation    │
                                                                └─────────────────────┘
```

---

## Slide 4: Agent 1 - Data Ingestion

### Purpose
Load and validate financial news data

### Flowchart
```
┌──────────────────┐
│   CSV File       │
│  (all-data.csv)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Load with       │
│  Pandas          │
│  (encoding fix)  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Validate Data   │
│  • Check nulls   │
│  • Check format  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Clean Headlines │
│  • Strip spaces  │
│  • Parse labels  │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Output:         │
│  DataFrame with  │
│  4,800+ headlines│
└──────────────────┘
```

### Dataset
- **Source**: FinancialPhraseBank (Kaggle)
- **Size**: ~4,800 headlines
- **Labels**: Positive, Neutral, Negative

---

## Slide 5: Agent 2 - Sentiment Analysis

### Purpose
Determine if news is positive, negative, or neutral

### Approach: Rule-Based NLP

```
                    Input Headline
                          │
                          ▼
              ┌───────────────────────┐
              │   Tokenize & Clean    │
              │   (lowercase, split)  │
              └───────────┬───────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
   ┌─────────────┐ ┌─────────────┐ ┌─────────────┐
   │  POSITIVE   │ │  NEGATIVE   │ │ INTENSITY   │
   │  Keywords   │ │  Keywords   │ │ Modifiers   │
   │             │ │             │ │             │
   │ surge +0.8  │ │ crash -0.9  │ │ very ×1.3   │
   │ profit +0.6 │ │ loss -0.6   │ │ slightly×0.7│
   │ beat +0.7   │ │ lawsuit -0.5│ │ sharply×1.4 │
   └──────┬──────┘ └──────┬──────┘ └──────┬──────┘
          │               │               │
          └───────────────┼───────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   Calculate Score     │
              │   (positive - neg)    │
              │   × intensity mod     │
              └───────────┬───────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │   Output:             │
              │   Score: -1.0 to +1.0 │
              │   Confidence: 0-100%  │
              │   Keywords found      │
              └───────────────────────┘
```

### Example
**Input**: "Apple reports record quarterly profit"
- Keywords found: +record (0.5), +profit (0.6)
- **Score**: +0.55, **Confidence**: 75%

---

## Slide 6: Agent 3 - Feature Engineering

### Purpose
Transform text into numerical features for ML

### Features Extracted (7 total)

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT: Headline + Sentiment              │
└──────────────────────────────────┬──────────────────────────────┘
                                   │
    ┌──────────────────────────────┼──────────────────────────────┐
    │              │               │               │              │
    ▼              ▼               ▼               ▼              ▼
┌────────┐   ┌────────┐      ┌────────┐      ┌────────┐     ┌────────┐
│Sentiment│   │Sentiment│     │Urgency │      │Magnitude│    │Event   │
│ Score   │   │Confidence│    │ Score  │      │ Score  │     │ Type   │
│         │   │         │     │        │      │        │     │        │
│ -1 to +1│   │ 0 to 1  │     │ 0 to 1 │      │ 0 to 1 │     │0.1-0.9 │
└────────┘   └────────┘      └────────┘      └────────┘     └────────┘

    ▼              ▼
┌────────┐   ┌────────┐
│ Word   │   │  Has   │
│ Count  │   │Numbers │
│        │   │        │
│/20 norm│   │ 0 or 1 │
└────────┘   └────────┘
                                   │
                                   ▼
                   ┌───────────────────────────────┐
                   │  OUTPUT: 7-dimensional vector │
                   │  [0.55, 0.75, 0.3, 0.6,       │
                   │   0.4, 1.0, 0.9]              │
                   └───────────────────────────────┘
```

### Event Types Detected
- **Earnings** (quarterly, profit, revenue)
- **Product** (launch, release, new)
- **Legal** (lawsuit, court, settlement)
- **Merger** (acquisition, buyout, deal)
- **Regulatory** (FDA, SEC, approval)

---

## Slide 7: Agent 4 - Prediction (Neural Network)

### Purpose
Predict stock direction and magnitude

### PyTorch Model Architecture

```
           ┌─────────────────────────────────┐
           │   INPUT LAYER                   │
           │   7 Features                    │
           │   [sent, conf, urg, mag,        │
           │    words, nums, event]          │
           └─────────────────┬───────────────┘
                             │
                             ▼
           ┌─────────────────────────────────┐
           │   HIDDEN LAYER 1                │
           │   Linear(7 → 32)                │
           │   ReLU Activation               │
           │   Dropout(20%)                  │
           └─────────────────┬───────────────┘
                             │
                             ▼
           ┌─────────────────────────────────┐
           │   HIDDEN LAYER 2                │
           │   Linear(32 → 16)               │
           │   ReLU Activation               │
           │   Dropout(20%)                  │
           └─────────────────┬───────────────┘
                             │
              ┌──────────────┴──────────────┐
              │                             │
              ▼                             ▼
    ┌─────────────────────┐     ┌─────────────────────┐
    │  DIRECTION HEAD     │     │  MAGNITUDE HEAD     │
    │  Linear(16 → 3)     │     │  Linear(16 → 1)     │
    │                     │     │                     │
    │  Output: 3 classes  │     │  Output: % change   │
    │  [DOWN, NEUTRAL, UP]│     │  (continuous)       │
    │                     │     │                     │
    │  Softmax → probs    │     │  Direct regression  │
    └─────────────────────┘     └─────────────────────┘
```

### Training Details
- **Optimizer**: Adam (lr=0.001)
- **Loss**: CrossEntropy + 0.5×MSE
- **Epochs**: 50 with early stopping
- **Batch Size**: 32
- **GPU**: Automatic detection (supports RTX 5090)

---

## Slide 8: Agent 5 - Interpretation

### Purpose
Generate human-readable explanations

### Decision Logic

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT: Features + Prediction                 │
└──────────────────────────────────┬──────────────────────────────┘
                                   │
                                   ▼
                    ┌──────────────────────────────┐
                    │    CONFIDENCE ASSESSMENT     │
                    │                              │
                    │  ≥70% → HIGH confidence      │
                    │  ≥50% → MEDIUM confidence    │
                    │  <50% → LOW confidence       │
                    └──────────────┬───────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
          ▼                        ▼                        ▼
   ┌─────────────┐         ┌─────────────┐         ┌─────────────┐
   │   SUMMARY   │         │ KEY FACTORS │         │RECOMMENDATION│
   │  Generation │         │ Extraction  │         │  Generation │
   │             │         │             │         │             │
   │ Event type +│         │ Sentiment   │         │ HIGH+UP:    │
   │ Direction + │         │ Event type  │         │  "Buy"      │
   │ Magnitude   │         │ Urgency     │         │ HIGH+DOWN:  │
   │ Confidence  │         │ Magnitude   │         │  "Sell"     │
   └─────────────┘         └─────────────┘         │ LOW:        │
                                                   │  "Hold"     │
                                                   └─────────────┘
                                   │
                                   ▼
              ┌────────────────────────────────────┐
              │        FINAL INTERPRETATION        │
              │                                    │
              │ "This earnings news suggests       │
              │  positive price movement (+2.1%)  │
              │  with HIGH confidence (87%)        │
              │                                    │
              │  Key Factors:                      │
              │  • Strong positive sentiment       │
              │  • Event type: EARNINGS            │
              │                                    │
              │  Recommendation: CONSIDER BUY"     │
              └────────────────────────────────────┘
```

---

## Slide 9: Complete Pipeline Flow

### End-to-End Example

```
                                    "Apple reports record quarterly
                                     profit, beating expectations"
                                              │
                                              ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│                              ORCHESTRATOR                                      │
│                                                                                │
│   ┌─────────────┐      ┌─────────────┐      ┌─────────────┐                    │
│   │    DATA     │ ──►  │  SENTIMENT  │ ──►  │   FEATURE   │                    │
│   │   AGENT     │      │    AGENT    │      │    AGENT    │                    │
│   │             │      │             │      │             │                    │
│   │ Valid: ✓    │      │ Score: +0.68│      │ Vector: [7] │                    │
│   └─────────────┘      │ Conf: 82.5% │      └──────┬──────┘                    │
│                        │ Keys: profit│             │                           │
│                        │       record│             │                           │
│                        │       beat  │             │                           │
│                        └─────────────┘             │                           │
│                                                    │                           │
│                                                    ▼                           │
│                                         ┌─────────────────┐                    │
│                                         │   PREDICTION    │                    │
│                                         │     AGENT       │                    │
│                                         │                 │                    │
│                                         │ Dir: UP (87.3%) │                    │
│                                         │ Mag: +2.15%     │                    │
│                                         └────────┬────────┘                    │
│                                                  │                             │
│                                                  ▼                             │
│                                         ┌─────────────────┐                    │
│                                         │ INTERPRETATION  │                    │
│                                         │     AGENT       │                    │
│                                         │                 │                    │
│                                         │ "Strong bullish │                    │
│                                         │  signal. Consider│                   │
│                                         │  buying."       │                    │
│                                         └─────────────────┘                    │
│                                                                                │
└────────────────────────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
                          ┌────────────────────────────────────┐
                          │            FINAL OUTPUT            │
                          │                                    │
                          │  Direction: UP                     │
                          │  Confidence: 87.3%                 │
                          │  Expected Move: +2.15%             │
                          │  Recommendation: CONSIDER BUY      │
                          └────────────────────────────────────┘
```

---

## Slide 10: Results & Performance

### Model Accuracy
- **Direction Prediction**: ~70% accuracy
- **Baseline (random)**: 33%

### Confusion Matrix Analysis
```
              Predicted
           DOWN  NEUT  UP
         ┌─────┬─────┬─────┐
    DOWN │ ██  │     │     │
Actual   ├─────┼─────┼─────┤
    NEUT │     │ ███ │     │
         ├─────┼─────┼─────┤
    UP   │     │     │ ██  │
         └─────┴─────┴─────┘
```

### Key Insights
1. Model correctly identifies sentiment extremes
2. Neutral headlines are harder to classify
3. Earnings-related news has highest accuracy

---

## Slide 11: Technologies Used

### Stack Overview

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Data** | Pandas | Data loading & manipulation |
| **NLP** | Rule-based | Domain-specific sentiment |
| **ML** | scikit-learn | Preprocessing, metrics |
| **Deep Learning** | PyTorch 2.9.1+ | Neural network |
| **GPU** | CUDA | Acceleration (RTX 5090) |
| **Visualization** | Matplotlib, Seaborn | Charts & plots |
| **Package Mgmt** | uv | Fast dependency management |
| **Notebook** | Jupyter | Interactive development |

---

## Slide 12: Future Extensions

### Potential Improvements

```
┌─────────────────────────────────────────────────────────────────┐
│                      CURRENT SYSTEM                             │
└─────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        │                     │                     │
        ▼                     ▼                     ▼
┌───────────────┐     ┌───────────────┐     ┌───────────────┐
│  Real-Time    │     │  Historical   │     │     LLM       │
│  News Feed    │     │  Price Data   │     │  Integration  │
│               │     │               │     │               │
│ • Bloomberg   │     │ • Yahoo Fin.  │     │ • GPT/Claude  │
│ • Reuters API │     │ • Train on    │     │ • Better NLU  │
│ • Twitter     │     │   actual moves│     │ • Reasoning   │
└───────────────┘     └───────────────┘     └───────────────┘
        │                     │                     │
        └─────────────────────┼─────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PRODUCTION SYSTEM                           │
│                                                                 │
│  • Real-time prediction API                                     │
│  • Higher accuracy with real price data                         │
│  • More sophisticated language understanding                    │
│  • Web dashboard for monitoring                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Slide 13: Demo

### Live Demonstration

Run the Jupyter notebook to show:

1. **Data Loading** - See the dataset statistics
2. **Sentiment Analysis** - Watch keywords being detected
3. **Feature Extraction** - View the numerical transformation
4. **Model Training** - See the neural network learn
5. **Predictions** - Get real-time analysis of headlines

### Sample Headlines to Test
- "Tesla announces record deliveries"
- "Company faces major lawsuit"
- "Stock remains unchanged after meeting"

---

## Slide 14: Conclusion

### Summary

1. **Built an agentic system** with 6 specialized agents
2. **Processed 4,800+ headlines** from FinancialPhraseBank
3. **Achieved ~70% accuracy** on direction prediction
4. **Created interpretable outputs** with recommendations

### Key Takeaways

- **Agentic architecture** provides modularity and interpretability
- **Domain-specific NLP** outperforms generic approaches for financial text
- **Multi-task learning** enables simultaneous direction and magnitude prediction
- **The system is extensible** - easy to add real-time feeds, LLMs, etc.

### Questions?

---

## Appendix: Code Structure

```
financial-news-interpreter/
│
├── src/
│   ├── __init__.py          # Package exports
│   └── agents.py            # All 6 agents (~600 lines)
│       ├── DataIngestionAgent
│       ├── SentimentAnalysisAgent
│       ├── FeatureEngineeringAgent
│       ├── PredictionAgent
│       ├── InterpretationAgent
│       └── OrchestratorAgent
│
├── notebooks/
│   └── main.ipynb           # Main demonstration
│
├── data/
│   ├── raw/all-data.csv     # Input dataset
│   └── processed/           # Outputs
│
├── outputs/                 # Visualizations
├── pyproject.toml           # Dependencies
└── README.md                # Documentation
```
