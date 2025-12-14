"""
Agentic Pipeline Components for Financial News Interpretation

This module implements a simplified agentic architecture where each "agent" is a
specialized component responsible for a specific task in the pipeline:

1. DataIngestionAgent - Loads and validates raw data
2. SentimentAnalysisAgent - Analyzes sentiment using rule-based + ML approach
3. FeatureEngineeringAgent - Extracts features for prediction
4. PredictionAgent - Predicts price direction and magnitude
5. InterpretationAgent - Generates human-readable explanations
6. OrchestratorAgent - Coordinates the entire pipeline

Author: Adam Sorenson
Date: December 2025
"""

import re
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# =============================================================================
# Data Classes for Agent Communication
# =============================================================================

@dataclass
class NewsItem:
    """Represents a single news item to be processed."""
    headline: str
    ticker: Optional[str] = None
    timestamp: Optional[str] = None
    source: Optional[str] = None


@dataclass
class SentimentResult:
    """Result from sentiment analysis."""
    score: float  # -1.0 (negative) to +1.0 (positive)
    confidence: float  # 0.0 to 1.0
    keywords_found: List[str] = field(default_factory=list)


@dataclass
class FeatureVector:
    """Engineered features ready for prediction."""
    sentiment_score: float
    sentiment_confidence: float
    urgency_score: float
    magnitude_score: float
    word_count: int
    has_numbers: bool
    event_type: str
    features_array: np.ndarray = None


@dataclass
class Prediction:
    """Prediction result from the model."""
    direction: str  # "UP", "DOWN", or "NEUTRAL"
    direction_confidence: float
    magnitude_percent: float
    time_horizon: str = "1D"  # "1D" = next trading day, "1W" = next week, etc.
    probabilities: Dict[str, float] = field(default_factory=dict)


@dataclass
class Interpretation:
    """Human-readable interpretation of the prediction."""
    summary: str
    key_factors: List[str]
    confidence_level: str
    recommendation: str


@dataclass
class PipelineResult:
    """Complete result from the agentic pipeline."""
    news_item: NewsItem
    sentiment: SentimentResult
    features: FeatureVector
    prediction: Prediction
    interpretation: Interpretation


# =============================================================================
# Agent 1: Data Ingestion Agent
# =============================================================================

class DataIngestionAgent:
    """
    Agent responsible for loading and validating financial news data.

    Capabilities:
    - Load data from CSV files
    - Validate data format and quality
    - Handle missing values
    - Report data statistics
    """

    def __init__(self, data_path: str = None):
        self.data_path = data_path
        self.data = None
        self.stats = {}

    def load_data(self, file_path: str = None) -> pd.DataFrame:
        """Load financial news data from CSV file."""
        path = file_path or self.data_path
        if path is None:
            raise ValueError("No data path provided")

        # FinancialPhraseBank format: sentiment@headline (no header)
        self.data = pd.read_csv(
            path,
            encoding='latin-1',
            header=None,
            names=['sentiment_label', 'headline']
        )

        # Parse sentiment labels
        self.data['original_sentiment'] = self.data['sentiment_label'].map({
            'positive': 1,
            'neutral': 0,
            'negative': -1
        })

        # Clean headlines
        self.data['headline'] = self.data['headline'].astype(str).str.strip()

        # Calculate statistics
        self._calculate_stats()

        return self.data

    def _calculate_stats(self):
        """Calculate dataset statistics."""
        self.stats = {
            'total_records': len(self.data),
            'sentiment_distribution': self.data['sentiment_label'].value_counts().to_dict(),
            'avg_headline_length': self.data['headline'].str.len().mean(),
            'missing_values': self.data.isnull().sum().to_dict()
        }

    def get_stats(self) -> Dict:
        """Return dataset statistics."""
        return self.stats

    def get_sample(self, n: int = 5) -> pd.DataFrame:
        """Get a random sample of the data."""
        return self.data.sample(n)

    def validate(self) -> Tuple[bool, List[str]]:
        """Validate data quality."""
        issues = []

        if self.data is None:
            return False, ["No data loaded"]

        if len(self.data) == 0:
            issues.append("Dataset is empty")

        if self.data['headline'].isnull().any():
            issues.append(f"Found {self.data['headline'].isnull().sum()} null headlines")

        empty_headlines = (self.data['headline'].str.len() == 0).sum()
        if empty_headlines > 0:
            issues.append(f"Found {empty_headlines} empty headlines")

        return len(issues) == 0, issues


# =============================================================================
# Agent 2: Sentiment Analysis Agent
# =============================================================================

class SentimentAnalysisAgent:
    """
    Agent responsible for analyzing sentiment in financial news.

    Uses a rule-based approach with financial domain keywords for
    simplicity and interpretability.
    """

    # Financial sentiment keywords (domain-specific)
    POSITIVE_KEYWORDS = {
        'strong': (0.6, 0.8), 'surge': (0.8, 0.9), 'gain': (0.5, 0.7),
        'profit': (0.6, 0.8), 'growth': (0.5, 0.7), 'rise': (0.5, 0.7),
        'beat': (0.7, 0.85), 'exceed': (0.6, 0.8), 'record': (0.5, 0.7),
        'boost': (0.5, 0.75), 'upgrade': (0.6, 0.8), 'buy': (0.5, 0.7),
        'outperform': (0.7, 0.85), 'bullish': (0.7, 0.85), 'rally': (0.6, 0.8),
        'soar': (0.8, 0.9), 'jump': (0.6, 0.8), 'climb': (0.5, 0.7),
        'optimistic': (0.5, 0.75), 'positive': (0.4, 0.7), 'success': (0.5, 0.75),
        'innovation': (0.4, 0.7), 'expansion': (0.5, 0.75), 'dividend': (0.4, 0.7),
        'acquisition': (0.3, 0.6), 'partnership': (0.4, 0.7), 'breakthrough': (0.6, 0.8),
    }

    NEGATIVE_KEYWORDS = {
        'fall': (-0.5, 0.7), 'drop': (-0.6, 0.8), 'decline': (-0.5, 0.7),
        'loss': (-0.6, 0.8), 'miss': (-0.6, 0.8), 'weak': (-0.5, 0.7),
        'down': (-0.4, 0.6), 'cut': (-0.5, 0.7), 'downgrade': (-0.7, 0.85),
        'sell': (-0.5, 0.7), 'bearish': (-0.7, 0.85), 'crash': (-0.9, 0.95),
        'plunge': (-0.8, 0.9), 'slump': (-0.7, 0.85), 'tumble': (-0.7, 0.85),
        'concern': (-0.4, 0.6), 'risk': (-0.3, 0.5), 'warning': (-0.5, 0.7),
        'lawsuit': (-0.5, 0.7), 'fraud': (-0.8, 0.9), 'investigation': (-0.5, 0.7),
        'bankruptcy': (-0.9, 0.95), 'layoff': (-0.6, 0.8), 'recall': (-0.5, 0.7),
        'disappointing': (-0.6, 0.8), 'negative': (-0.4, 0.7), 'failure': (-0.7, 0.85),
    }

    INTENSITY_MODIFIERS = {
        'very': 1.3, 'extremely': 1.5, 'slightly': 0.7, 'somewhat': 0.8,
        'significantly': 1.4, 'sharply': 1.4, 'dramatically': 1.5,
        'marginally': 0.6, 'moderately': 0.9, 'substantially': 1.3,
    }

    def __init__(self):
        self.analysis_count = 0

    def analyze(self, headline: str) -> SentimentResult:
        """Analyze sentiment of a single headline."""
        self.analysis_count += 1

        headline_lower = headline.lower()
        words = headline_lower.split()

        positive_score = 0.0
        negative_score = 0.0
        confidence_sum = 0.0
        keywords_found = []

        # Check for keywords
        for word in words:
            # Clean word of punctuation
            clean_word = re.sub(r'[^\w]', '', word)

            if clean_word in self.POSITIVE_KEYWORDS:
                score, conf = self.POSITIVE_KEYWORDS[clean_word]
                positive_score += score
                confidence_sum += conf
                keywords_found.append(f"+{clean_word}")

            if clean_word in self.NEGATIVE_KEYWORDS:
                score, conf = self.NEGATIVE_KEYWORDS[clean_word]
                negative_score += abs(score)
                confidence_sum += conf
                keywords_found.append(f"-{clean_word}")

        # Apply intensity modifiers
        intensity = 1.0
        for modifier, mult in self.INTENSITY_MODIFIERS.items():
            if modifier in headline_lower:
                intensity = max(intensity, mult)

        # Calculate final sentiment score
        if positive_score + negative_score > 0:
            net_score = (positive_score - negative_score) * intensity
            final_score = max(-1.0, min(1.0, net_score))  # Clamp to [-1, 1]
            confidence = min(1.0, confidence_sum / (len(keywords_found) or 1))
        else:
            final_score = 0.0
            confidence = 0.3  # Low confidence for neutral

        return SentimentResult(
            score=round(final_score, 3),
            confidence=round(confidence, 3),
            keywords_found=keywords_found
        )

    def analyze_batch(self, headlines: List[str]) -> List[SentimentResult]:
        """Analyze sentiment of multiple headlines."""
        return [self.analyze(h) for h in headlines]

    def get_stats(self) -> Dict:
        """Return agent statistics."""
        return {
            'total_analyses': self.analysis_count,
            'positive_keywords': len(self.POSITIVE_KEYWORDS),
            'negative_keywords': len(self.NEGATIVE_KEYWORDS),
        }


# =============================================================================
# Agent 3: Feature Engineering Agent
# =============================================================================

class FeatureEngineeringAgent:
    """
    Agent responsible for extracting features from news items.

    Transforms raw text and sentiment into numerical features
    suitable for the prediction model.
    """

    # Event type keywords
    EVENT_KEYWORDS = {
        'earnings': ['earnings', 'profit', 'revenue', 'quarter', 'fiscal', 'eps', 'income'],
        'product': ['launch', 'product', 'release', 'unveil', 'announce', 'introduce', 'new'],
        'legal': ['lawsuit', 'sue', 'court', 'legal', 'settlement', 'ruling', 'judge'],
        'management': ['ceo', 'cfo', 'executive', 'appoint', 'resign', 'hire', 'fired', 'board'],
        'market': ['market', 'stock', 'share', 'trading', 'investor', 'analyst', 'rating'],
        'merger': ['merger', 'acquisition', 'acquire', 'buyout', 'deal', 'takeover', 'bid'],
        'regulatory': ['fda', 'sec', 'regulation', 'approval', 'compliance', 'investigation'],
    }

    # Urgency keywords
    URGENCY_KEYWORDS = {
        'high': ['breaking', 'urgent', 'alert', 'immediate', 'just', 'now', 'flash'],
        'medium': ['today', 'announces', 'reports', 'confirms', 'reveals'],
        'low': ['may', 'could', 'might', 'expected', 'forecast', 'outlook'],
    }

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False

    def extract_features(self, headline: str, sentiment: SentimentResult) -> FeatureVector:
        """Extract features from a headline and its sentiment."""
        headline_lower = headline.lower()

        # Detect event type
        event_type = self._detect_event_type(headline_lower)

        # Calculate urgency score
        urgency_score = self._calculate_urgency(headline_lower)

        # Calculate magnitude indicators
        magnitude_score = self._calculate_magnitude(headline_lower, sentiment)

        # Basic text features
        word_count = len(headline.split())
        has_numbers = bool(re.search(r'\d', headline))

        # Create feature array for model
        features_array = np.array([
            sentiment.score,
            sentiment.confidence,
            urgency_score,
            magnitude_score,
            word_count / 20.0,  # Normalize
            1.0 if has_numbers else 0.0,
            self._event_type_to_numeric(event_type),
        ])

        return FeatureVector(
            sentiment_score=sentiment.score,
            sentiment_confidence=sentiment.confidence,
            urgency_score=urgency_score,
            magnitude_score=magnitude_score,
            word_count=word_count,
            has_numbers=has_numbers,
            event_type=event_type,
            features_array=features_array
        )

    def _detect_event_type(self, text: str) -> str:
        """Detect the type of financial event."""
        for event_type, keywords in self.EVENT_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                return event_type
        return 'general'

    def _calculate_urgency(self, text: str) -> float:
        """Calculate urgency score (0-1)."""
        for level, keywords in self.URGENCY_KEYWORDS.items():
            if any(kw in text for kw in keywords):
                return {'high': 1.0, 'medium': 0.5, 'low': 0.2}[level]
        return 0.3  # Default medium-low urgency

    def _calculate_magnitude(self, text: str, sentiment: SentimentResult) -> float:
        """Estimate potential price movement magnitude."""
        # Base magnitude on sentiment strength
        base_magnitude = abs(sentiment.score) * sentiment.confidence

        # Boost for percentage mentions
        if re.search(r'\d+%', text):
            base_magnitude *= 1.3

        # Boost for large numbers (millions, billions)
        if re.search(r'million|billion|bn|mn', text):
            base_magnitude *= 1.2

        return min(1.0, base_magnitude)

    def _event_type_to_numeric(self, event_type: str) -> float:
        """Convert event type to numeric value."""
        mapping = {
            'earnings': 0.9, 'merger': 0.8, 'regulatory': 0.7,
            'legal': 0.6, 'management': 0.5, 'product': 0.4,
            'market': 0.3, 'general': 0.1
        }
        return mapping.get(event_type, 0.1)

    def prepare_training_data(self, features_list: List[FeatureVector]) -> np.ndarray:
        """Prepare feature arrays for model training."""
        X = np.array([f.features_array for f in features_list])
        self.scaler.fit(X)
        self.is_fitted = True
        return self.scaler.transform(X)

    def transform(self, features: FeatureVector) -> np.ndarray:
        """Transform a single feature vector for prediction."""
        if not self.is_fitted:
            return features.features_array
        return self.scaler.transform(features.features_array.reshape(1, -1))[0]


# =============================================================================
# Agent 4: Prediction Agent (PyTorch Neural Network)
# =============================================================================

class MarketImpactModel(nn.Module):
    """
    Simple neural network for predicting market impact.

    Architecture:
    - Input: 7 features
    - Hidden layers: 32 -> 16 neurons with ReLU + Dropout
    - Output: 3 direction classes + 1 magnitude value
    """

    def __init__(self, input_size: int = 7):
        super().__init__()

        # Shared feature layers
        self.shared = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
        )

        # Direction prediction head (3 classes: DOWN, NEUTRAL, UP)
        self.direction_head = nn.Linear(16, 3)

        # Magnitude prediction head (regression)
        self.magnitude_head = nn.Linear(16, 1)

    def forward(self, x):
        shared_features = self.shared(x)
        direction_logits = self.direction_head(shared_features)
        magnitude = self.magnitude_head(shared_features)
        return direction_logits, magnitude


class PredictionAgent:
    """
    Agent responsible for making predictions using the neural network.

    Handles model training, inference, and GPU acceleration.
    """

    DIRECTION_LABELS = ['DOWN', 'NEUTRAL', 'UP']

    def __init__(self, device: str = None):
        # Auto-detect GPU
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
                print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            else:
                self.device = torch.device('cpu')
                print("Using CPU")
        else:
            self.device = torch.device(device)

        self.model = None
        self.is_trained = False
        self.training_history = {'loss': [], 'val_loss': [], 'accuracy': []}

    def initialize_model(self, input_size: int = 7):
        """Initialize the neural network model."""
        self.model = MarketImpactModel(input_size).to(self.device)
        return self.model

    def train(self, X_train: np.ndarray, y_direction: np.ndarray, y_magnitude: np.ndarray,
              X_val: np.ndarray = None, y_val_dir: np.ndarray = None, y_val_mag: np.ndarray = None,
              epochs: int = 50, batch_size: int = 32, learning_rate: float = 0.001):
        """Train the prediction model."""
        if self.model is None:
            self.initialize_model(X_train.shape[1])

        # Convert to tensors
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_dir_tensor = torch.LongTensor(y_direction).to(self.device)
        y_mag_tensor = torch.FloatTensor(y_magnitude).to(self.device)

        # Loss functions
        direction_criterion = nn.CrossEntropyLoss()
        magnitude_criterion = nn.MSELoss()

        # Optimizer
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        # Training loop
        self.model.train()
        for epoch in range(epochs):
            # Mini-batch training
            indices = torch.randperm(len(X_tensor))
            epoch_loss = 0.0

            for i in range(0, len(indices), batch_size):
                batch_idx = indices[i:i+batch_size]
                X_batch = X_tensor[batch_idx]
                y_dir_batch = y_dir_tensor[batch_idx]
                y_mag_batch = y_mag_tensor[batch_idx]

                optimizer.zero_grad()
                dir_logits, mag_pred = self.model(X_batch)

                loss_dir = direction_criterion(dir_logits, y_dir_batch)
                loss_mag = magnitude_criterion(mag_pred.squeeze(), y_mag_batch)
                loss = loss_dir + 0.5 * loss_mag

                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / (len(indices) // batch_size + 1)
            self.training_history['loss'].append(avg_loss)

            # Validation
            if X_val is not None:
                val_loss, val_acc = self._validate(X_val, y_val_dir, y_val_mag)
                self.training_history['val_loss'].append(val_loss)
                self.training_history['accuracy'].append(val_acc)

                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.3f}")
            else:
                if (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

        self.is_trained = True
        print("Training complete!")

    def _validate(self, X_val, y_val_dir, y_val_mag):
        """Validate model on validation set."""
        self.model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_val).to(self.device)
            y_dir_tensor = torch.LongTensor(y_val_dir).to(self.device)
            y_mag_tensor = torch.FloatTensor(y_val_mag).to(self.device)

            dir_logits, mag_pred = self.model(X_tensor)

            loss_dir = nn.CrossEntropyLoss()(dir_logits, y_dir_tensor)
            loss_mag = nn.MSELoss()(mag_pred.squeeze(), y_mag_tensor)
            loss = loss_dir + 0.5 * loss_mag

            predictions = torch.argmax(dir_logits, dim=1)
            accuracy = (predictions == y_dir_tensor).float().mean().item()

        self.model.train()
        return loss.item(), accuracy

    def predict(self, features: np.ndarray) -> Prediction:
        """Make a prediction for a single feature vector."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")

        self.model.eval()
        with torch.no_grad():
            X = torch.FloatTensor(features.reshape(1, -1)).to(self.device)
            dir_logits, mag_pred = self.model(X)

            probs = torch.softmax(dir_logits, dim=1)[0].cpu().numpy()
            direction_idx = torch.argmax(dir_logits, dim=1).item()
            magnitude = mag_pred.item()

        return Prediction(
            direction=self.DIRECTION_LABELS[direction_idx],
            direction_confidence=float(probs[direction_idx]),
            magnitude_percent=float(magnitude),
            time_horizon="1D",  # Next trading day
            probabilities={
                'DOWN': float(probs[0]),
                'NEUTRAL': float(probs[1]),
                'UP': float(probs[2])
            }
        )

    def predict_batch(self, features: np.ndarray) -> List[Prediction]:
        """Make predictions for multiple feature vectors."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")

        self.model.eval()
        predictions = []

        with torch.no_grad():
            X = torch.FloatTensor(features).to(self.device)
            dir_logits, mag_pred = self.model(X)

            probs = torch.softmax(dir_logits, dim=1).cpu().numpy()
            direction_indices = torch.argmax(dir_logits, dim=1).cpu().numpy()
            magnitudes = mag_pred.cpu().numpy()

        for i in range(len(features)):
            predictions.append(Prediction(
                direction=self.DIRECTION_LABELS[direction_indices[i]],
                direction_confidence=float(probs[i][direction_indices[i]]),
                magnitude_percent=float(magnitudes[i][0]),
                time_horizon="1D",  # Next trading day
                probabilities={
                    'DOWN': float(probs[i][0]),
                    'NEUTRAL': float(probs[i][1]),
                    'UP': float(probs[i][2])
                }
            ))

        return predictions

    def save_model(self, path: str):
        """Save model weights to file."""
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path: str, input_size: int = 7):
        """Load model weights from file."""
        self.initialize_model(input_size)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.is_trained = True
        print(f"Model loaded from {path}")


# =============================================================================
# Agent 5: Interpretation Agent
# =============================================================================

class InterpretationAgent:
    """
    Agent responsible for generating human-readable interpretations.

    Translates model predictions into actionable insights.
    """

    CONFIDENCE_THRESHOLDS = {
        'high': 0.7,
        'medium': 0.5,
        'low': 0.0
    }

    def __init__(self):
        self.interpretations_generated = 0

    def interpret(self, news_item: NewsItem, features: FeatureVector,
                  prediction: Prediction) -> Interpretation:
        """Generate interpretation for a prediction."""
        self.interpretations_generated += 1

        # Determine confidence level
        conf_level = self._get_confidence_level(prediction.direction_confidence)

        # Generate summary
        summary = self._generate_summary(prediction, features, conf_level)

        # Identify key factors
        key_factors = self._identify_key_factors(features, prediction)

        # Generate recommendation
        recommendation = self._generate_recommendation(prediction, conf_level)

        return Interpretation(
            summary=summary,
            key_factors=key_factors,
            confidence_level=conf_level,
            recommendation=recommendation
        )

    def _get_confidence_level(self, confidence: float) -> str:
        """Determine confidence level string."""
        if confidence >= self.CONFIDENCE_THRESHOLDS['high']:
            return 'HIGH'
        elif confidence >= self.CONFIDENCE_THRESHOLDS['medium']:
            return 'MEDIUM'
        return 'LOW'

    def _generate_summary(self, prediction: Prediction, features: FeatureVector,
                          conf_level: str) -> str:
        """Generate a summary of the prediction."""
        direction_text = {
            'UP': 'positive price movement (increase)',
            'DOWN': 'negative price movement (decrease)',
            'NEUTRAL': 'minimal price impact'
        }

        # Convert time horizon to readable text
        horizon_text = {
            '1D': 'over the next trading day',
            '1W': 'over the next week',
            '1M': 'over the next month',
        }.get(prediction.time_horizon, f'within {prediction.time_horizon}')

        magnitude_text = ""
        if prediction.direction != 'NEUTRAL':
            mag = abs(prediction.magnitude_percent)
            if mag > 2.0:
                magnitude_text = f" with potentially significant movement (~{mag:.1f}%)"
            elif mag > 0.5:
                magnitude_text = f" with moderate movement (~{mag:.1f}%)"
            else:
                magnitude_text = f" with minor movement (~{mag:.1f}%)"

        return (f"This {features.event_type} news suggests {direction_text[prediction.direction]}"
                f"{magnitude_text} {horizon_text}. Confidence: {conf_level} ({prediction.direction_confidence:.1%})")

    def _identify_key_factors(self, features: FeatureVector,
                              prediction: Prediction) -> List[str]:
        """Identify the key factors influencing the prediction."""
        factors = []

        # Sentiment factor
        if features.sentiment_score > 0.3:
            factors.append(f"Strong positive sentiment (score: {features.sentiment_score:.2f})")
        elif features.sentiment_score < -0.3:
            factors.append(f"Strong negative sentiment (score: {features.sentiment_score:.2f})")
        else:
            factors.append(f"Neutral/mixed sentiment (score: {features.sentiment_score:.2f})")

        # Event type factor
        factors.append(f"Event type: {features.event_type.upper()}")

        # Urgency factor
        if features.urgency_score > 0.7:
            factors.append("High urgency indicators detected")

        # Magnitude factor
        if features.magnitude_score > 0.5:
            factors.append("High potential impact indicators")

        return factors

    def _generate_recommendation(self, prediction: Prediction,
                                 conf_level: str) -> str:
        """Generate actionable recommendation."""
        if conf_level == 'LOW':
            return "HOLD - Insufficient confidence for action. Monitor for more information."

        if prediction.direction == 'UP':
            if conf_level == 'HIGH':
                return "CONSIDER BUY - Strong bullish signal detected."
            return "WATCH - Potential bullish opportunity, await confirmation."

        elif prediction.direction == 'DOWN':
            if conf_level == 'HIGH':
                return "CONSIDER SELL/HEDGE - Strong bearish signal detected."
            return "WATCH - Potential downside risk, consider protective measures."

        else:  # NEUTRAL
            return "HOLD - No significant directional signal detected."


# =============================================================================
# Agent 6: Orchestrator Agent
# =============================================================================

class OrchestratorAgent:
    """
    Master agent that coordinates the entire pipeline.

    Manages the flow of data between specialized agents and
    provides a unified interface for processing news items.
    """

    def __init__(self, data_path: str = None):
        # Initialize all agents
        self.data_agent = DataIngestionAgent(data_path)
        self.sentiment_agent = SentimentAnalysisAgent()
        self.feature_agent = FeatureEngineeringAgent()
        self.prediction_agent = PredictionAgent()
        self.interpretation_agent = InterpretationAgent()

        self.is_ready = False
        self.pipeline_runs = 0

    def setup(self, train_model: bool = True, data_path: str = None):
        """Initialize and prepare the pipeline."""
        print("=" * 60)
        print("INITIALIZING AGENTIC PIPELINE")
        print("=" * 60)

        # Step 1: Load data
        print("\n[1/4] Data Ingestion Agent: Loading data...")
        if data_path:
            self.data_agent.load_data(data_path)
        elif self.data_agent.data_path:
            self.data_agent.load_data()
        else:
            raise ValueError("No data path provided")

        stats = self.data_agent.get_stats()
        print(f"      Loaded {stats['total_records']} records")

        # Step 2: Process sentiment
        print("\n[2/4] Sentiment Analysis Agent: Analyzing headlines...")
        headlines = self.data_agent.data['headline'].tolist()
        sentiments = self.sentiment_agent.analyze_batch(headlines)

        # Step 3: Extract features
        print("\n[3/4] Feature Engineering Agent: Extracting features...")
        features = [self.feature_agent.extract_features(h, s)
                    for h, s in zip(headlines, sentiments)]

        # Step 4: Train model (optional)
        if train_model:
            print("\n[4/4] Prediction Agent: Training model...")
            self._train_pipeline(features)

        self.is_ready = True
        print("\n" + "=" * 60)
        print("PIPELINE READY")
        print("=" * 60)

    def _train_pipeline(self, features: List[FeatureVector]):
        """Train the prediction model."""
        # Prepare features
        X = self.feature_agent.prepare_training_data(features)

        # Create synthetic labels based on sentiment (for demo)
        # In production, these would come from actual price data
        y_direction = []
        y_magnitude = []

        for f in features:
            if f.sentiment_score > 0.2:
                y_direction.append(2)  # UP
                y_magnitude.append(abs(f.sentiment_score) * 2)
            elif f.sentiment_score < -0.2:
                y_direction.append(0)  # DOWN
                y_magnitude.append(abs(f.sentiment_score) * 2)
            else:
                y_direction.append(1)  # NEUTRAL
                y_magnitude.append(0.1)

        y_direction = np.array(y_direction)
        y_magnitude = np.array(y_magnitude)

        # Split data
        X_train, X_val, y_dir_train, y_dir_val, y_mag_train, y_mag_val = train_test_split(
            X, y_direction, y_magnitude, test_size=0.2, random_state=42
        )

        # Train
        self.prediction_agent.train(
            X_train, y_dir_train, y_mag_train,
            X_val, y_dir_val, y_mag_val,
            epochs=30, batch_size=32
        )

    def process(self, headline: str, ticker: str = None) -> PipelineResult:
        """Process a single news item through the pipeline."""
        if not self.is_ready:
            raise RuntimeError("Pipeline not ready. Call setup() first.")

        self.pipeline_runs += 1

        # Create news item
        news_item = NewsItem(headline=headline, ticker=ticker)

        # Run through pipeline
        sentiment = self.sentiment_agent.analyze(headline)
        features = self.feature_agent.extract_features(headline, sentiment)

        # Transform and predict
        X = self.feature_agent.transform(features)
        prediction = self.prediction_agent.predict(X)

        # Interpret
        interpretation = self.interpretation_agent.interpret(news_item, features, prediction)

        return PipelineResult(
            news_item=news_item,
            sentiment=sentiment,
            features=features,
            prediction=prediction,
            interpretation=interpretation
        )

    def process_batch(self, headlines: List[str]) -> List[PipelineResult]:
        """Process multiple news items."""
        return [self.process(h) for h in headlines]

    def get_status(self) -> Dict:
        """Get pipeline status and statistics."""
        return {
            'is_ready': self.is_ready,
            'pipeline_runs': self.pipeline_runs,
            'data_stats': self.data_agent.get_stats() if self.data_agent.data is not None else {},
            'sentiment_stats': self.sentiment_agent.get_stats(),
            'model_trained': self.prediction_agent.is_trained,
            'device': str(self.prediction_agent.device),
        }

    def format_result(self, result: PipelineResult) -> str:
        """Format a pipeline result for display."""
        output = []
        output.append("=" * 70)
        output.append("FINANCIAL NEWS ANALYSIS RESULT")
        output.append("=" * 70)
        output.append(f"\nHeadline: {result.news_item.headline}")
        if result.news_item.ticker:
            output.append(f"Ticker: {result.news_item.ticker}")

        output.append(f"\n--- Sentiment Analysis ---")
        output.append(f"Score: {result.sentiment.score:+.3f} (Confidence: {result.sentiment.confidence:.1%})")
        output.append(f"Keywords: {', '.join(result.sentiment.keywords_found) or 'None detected'}")

        output.append(f"\n--- Features ---")
        output.append(f"Event Type: {result.features.event_type.upper()}")
        output.append(f"Urgency: {result.features.urgency_score:.2f}")
        output.append(f"Magnitude: {result.features.magnitude_score:.2f}")

        output.append(f"\n--- Prediction (Time Horizon: {result.prediction.time_horizon}) ---")
        output.append(f"Direction: {result.prediction.direction} ({result.prediction.direction_confidence:.1%})")
        output.append(f"Expected Move: {result.prediction.magnitude_percent:+.2f}% (next trading day)")
        output.append(f"Probabilities: UP={result.prediction.probabilities['UP']:.1%}, "
                      f"NEUTRAL={result.prediction.probabilities['NEUTRAL']:.1%}, "
                      f"DOWN={result.prediction.probabilities['DOWN']:.1%}")

        output.append(f"\n--- Interpretation ---")
        output.append(f"{result.interpretation.summary}")
        output.append(f"\nKey Factors:")
        for factor in result.interpretation.key_factors:
            output.append(f"  - {factor}")
        output.append(f"\nRecommendation: {result.interpretation.recommendation}")
        output.append("=" * 70)

        return "\n".join(output)
