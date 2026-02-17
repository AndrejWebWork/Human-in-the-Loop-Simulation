"""
Advanced HITL Features
Research-grade capabilities: personas, trust scoring, drift detection
All 100% free and open-source
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict, deque
from hitl_engine import HumanOperator, HumanFeedback, OperatorSkillLevel, ReviewDecision


@dataclass
class OperatorPersona:
    """
    Simulated operator persona with distinct behavioral patterns
    
    Why this matters: Real annotation teams have diverse skill levels,
    biases, and working styles. Simulation must capture this.
    """
    name: str
    skill_level: OperatorSkillLevel
    speed_bias: float  # <1 = fast, >1 = slow
    confidence_bias: float  # tendency to over/under-estimate confidence
    domain_expertise: Dict[str, float]  # expertise in specific domains
    consistency: float  # 0-1, how consistent decisions are
    availability_pattern: str  # "full_time", "part_time", "on_call"


class PersonaLibrary:
    """Library of realistic operator personas"""
    
    @staticmethod
    def create_standard_personas() -> List[OperatorPersona]:
        """Create diverse set of realistic personas"""
        return [
            OperatorPersona(
                name="Expert_Consistent",
                skill_level=OperatorSkillLevel.EXPERT,
                speed_bias=1.0,
                confidence_bias=0.0,
                domain_expertise={"general": 0.95, "edge_cases": 0.90},
                consistency=0.95,
                availability_pattern="full_time"
            ),
            OperatorPersona(
                name="Expert_Fast",
                skill_level=OperatorSkillLevel.EXPERT,
                speed_bias=0.6,
                confidence_bias=0.1,  # slightly overconfident
                domain_expertise={"general": 0.92, "edge_cases": 0.85},
                consistency=0.88,
                availability_pattern="full_time"
            ),
            OperatorPersona(
                name="Intermediate_Careful",
                skill_level=OperatorSkillLevel.INTERMEDIATE,
                speed_bias=1.4,
                confidence_bias=-0.1,  # slightly underconfident
                domain_expertise={"general": 0.85, "edge_cases": 0.70},
                consistency=0.82,
                availability_pattern="full_time"
            ),
            OperatorPersona(
                name="Novice_Learning",
                skill_level=OperatorSkillLevel.NOVICE,
                speed_bias=1.8,
                confidence_bias=-0.2,
                domain_expertise={"general": 0.75, "edge_cases": 0.50},
                consistency=0.70,
                availability_pattern="part_time"
            ),
            OperatorPersona(
                name="Domain_Specialist",
                skill_level=OperatorSkillLevel.EXPERT,
                speed_bias=1.1,
                confidence_bias=0.0,
                domain_expertise={"general": 0.88, "edge_cases": 0.98},  # excellent on edge cases
                consistency=0.93,
                availability_pattern="on_call"
            )
        ]


class OperatorTrustScorer:
    """
    Tracks and scores operator trustworthiness over time
    
    Why this matters: Not all human labels are equally reliable.
    Trust scores enable weighted voting and quality control.
    """
    
    def __init__(self, initial_trust: float = 0.7, learning_rate: float = 0.1):
        self.trust_scores: Dict[str, float] = {}
        self.initial_trust = initial_trust
        self.learning_rate = learning_rate
        
        # Track performance history
        self.operator_history: Dict[str, List[Tuple[bool, float]]] = defaultdict(list)
    
    def initialize_operator(self, operator_id: str):
        """Initialize trust score for new operator"""
        if operator_id not in self.trust_scores:
            self.trust_scores[operator_id] = self.initial_trust
    
    def update_trust(
        self,
        operator_id: str,
        was_correct: bool,
        confidence: float
    ):
        """
        Update trust score based on performance
        
        Algorithm: Exponential moving average with confidence weighting
        """
        self.initialize_operator(operator_id)
        
        current_trust = self.trust_scores[operator_id]
        
        # Reward/penalty based on correctness and confidence
        if was_correct:
            # Correct prediction: increase trust, more if confident
            delta = self.learning_rate * confidence
        else:
            # Incorrect prediction: decrease trust, more if was confident
            delta = -self.learning_rate * confidence
        
        # Update with bounds
        new_trust = np.clip(current_trust + delta, 0.1, 1.0)
        self.trust_scores[operator_id] = new_trust
        
        # Record history
        self.operator_history[operator_id].append((was_correct, confidence))
    
    def get_trust_score(self, operator_id: str) -> float:
        """Get current trust score for operator"""
        self.initialize_operator(operator_id)
        return self.trust_scores[operator_id]
    
    def get_operator_stats(self, operator_id: str) -> Dict:
        """Get detailed statistics for operator"""
        if operator_id not in self.operator_history:
            return {}
        
        history = self.operator_history[operator_id]
        correct_count = sum(1 for correct, _ in history if correct)
        
        return {
            'trust_score': self.get_trust_score(operator_id),
            'total_reviews': len(history),
            'accuracy': correct_count / len(history) if history else 0.0,
            'avg_confidence': np.mean([conf for _, conf in history]) if history else 0.0
        }
    
    def identify_struggling_operators(self, threshold: float = 0.4) -> List[str]:
        """Identify operators with low trust scores (need training)"""
        return [
            op_id for op_id, score in self.trust_scores.items()
            if score < threshold
        ]
    
    def identify_top_performers(self, top_n: int = 3) -> List[Tuple[str, float]]:
        """Identify top performing operators"""
        sorted_operators = sorted(
            self.trust_scores.items(),
            key=lambda x: -x[1]
        )
        return sorted_operators[:top_n]


class DynamicThresholdController:
    """
    Dynamically adjusts confidence thresholds based on system performance
    
    Why this matters: Static thresholds don't adapt to changing conditions.
    Dynamic adjustment optimizes human workload vs accuracy tradeoff.
    """
    
    def __init__(
        self,
        initial_auto_accept: float = 0.95,
        initial_review: float = 0.70,
        adjustment_rate: float = 0.02
    ):
        self.auto_accept_threshold = initial_auto_accept
        self.review_threshold = initial_review
        self.adjustment_rate = adjustment_rate
        
        self.threshold_history = []
        self.performance_history = deque(maxlen=100)
    
    def adjust_thresholds(
        self,
        current_accuracy: float,
        queue_backlog: int,
        target_accuracy: float = 0.95,
        max_backlog: int = 100
    ):
        """
        Adjust thresholds based on system state
        
        Logic:
        - If accuracy too low: increase thresholds (more human review)
        - If queue too large: decrease thresholds (less human review)
        - Balance accuracy vs workload
        """
        accuracy_gap = target_accuracy - current_accuracy
        backlog_pressure = queue_backlog / max_backlog
        
        # Accuracy-driven adjustment
        if accuracy_gap > 0.05:
            # Need more human review
            self.auto_accept_threshold = min(0.99, self.auto_accept_threshold + self.adjustment_rate)
            self.review_threshold = min(0.90, self.review_threshold + self.adjustment_rate)
        elif accuracy_gap < -0.02 and backlog_pressure > 0.7:
            # Can reduce human review (accuracy good, queue large)
            self.auto_accept_threshold = max(0.85, self.auto_accept_threshold - self.adjustment_rate)
            self.review_threshold = max(0.60, self.review_threshold - self.adjustment_rate)
        
        # Record
        self.threshold_history.append({
            'auto_accept': self.auto_accept_threshold,
            'review': self.review_threshold,
            'accuracy': current_accuracy,
            'backlog': queue_backlog
        })
        self.performance_history.append(current_accuracy)
    
    def get_current_thresholds(self) -> Tuple[float, float]:
        """Get current threshold values"""
        return self.auto_accept_threshold, self.review_threshold


class FeedbackDriftDetector:
    """
    Detects drift in human feedback patterns
    
    Why this matters: Changes in operator behavior or data distribution
    can indicate training issues, fatigue, or domain shift
    """
    
    def __init__(self, window_size: int = 50, drift_threshold: float = 0.2):
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        
        self.feedback_windows = deque(maxlen=window_size * 2)
        self.drift_alerts: List[Dict] = []
    
    def add_feedback(self, feedback: HumanFeedback):
        """Add feedback to monitoring window"""
        self.feedback_windows.append(feedback)
    
    def detect_drift(self) -> Optional[Dict]:
        """
        Detect drift in feedback patterns
        
        Checks:
        - Confidence drift
        - Response time drift
        - Decision distribution drift
        """
        if len(self.feedback_windows) < self.window_size * 2:
            return None
        
        # Split into old and recent windows
        old_window = list(self.feedback_windows)[:self.window_size]
        recent_window = list(self.feedback_windows)[-self.window_size:]
        
        drift_signals = {}
        
        # Confidence drift
        old_conf = np.mean([f.confidence for f in old_window])
        recent_conf = np.mean([f.confidence for f in recent_window])
        conf_drift = abs(recent_conf - old_conf)
        
        if conf_drift > self.drift_threshold:
            drift_signals['confidence_drift'] = conf_drift
        
        # Response time drift
        old_time = np.mean([f.response_time for f in old_window])
        recent_time = np.mean([f.response_time for f in recent_window])
        time_drift = abs(recent_time - old_time) / old_time
        
        if time_drift > self.drift_threshold:
            drift_signals['response_time_drift'] = time_drift
        
        # Decision distribution drift
        old_decisions = [f.decision.value for f in old_window]
        recent_decisions = [f.decision.value for f in recent_window]
        
        old_dist = {d: old_decisions.count(d) / len(old_decisions) for d in set(old_decisions)}
        recent_dist = {d: recent_decisions.count(d) / len(recent_decisions) for d in set(recent_decisions)}
        
        # KL divergence approximation
        decision_drift = 0.0
        for decision in set(old_decisions + recent_decisions):
            p = old_dist.get(decision, 0.01)
            q = recent_dist.get(decision, 0.01)
            decision_drift += p * np.log(p / q)
        
        if decision_drift > self.drift_threshold:
            drift_signals['decision_drift'] = decision_drift
        
        if drift_signals:
            alert = {
                'timestamp': self.feedback_windows[-1].timestamp,
                'signals': drift_signals,
                'severity': 'high' if len(drift_signals) >= 2 else 'medium'
            }
            self.drift_alerts.append(alert)
            return alert
        
        return None


class MetaLearner:
    """
    Learns from feedback quality patterns to improve future sampling
    
    Why this matters: System should learn which types of samples
    benefit most from human feedback
    """
    
    def __init__(self):
        self.sample_value_history: Dict[str, float] = {}  # sample_id -> learning value
        self.feature_importance: Dict[str, float] = defaultdict(float)
    
    def record_sample_value(
        self,
        sample_id: str,
        features: np.ndarray,
        accuracy_before: float,
        accuracy_after: float
    ):
        """
        Record how much a labeled sample improved the model
        
        This enables learning which samples are most valuable
        """
        learning_value = accuracy_after - accuracy_before
        self.sample_value_history[sample_id] = learning_value
        
        # Update feature importance (simplified)
        if learning_value > 0:
            for i, feature_val in enumerate(features[:10]):  # First 10 features
                self.feature_importance[f"feature_{i}"] += learning_value * abs(feature_val)
    
    def predict_sample_value(self, features: np.ndarray) -> float:
        """
        Predict how valuable labeling this sample would be
        
        Uses learned feature importance
        """
        if not self.feature_importance:
            return 0.5  # Default
        
        value_score = 0.0
        for i, feature_val in enumerate(features[:10]):
            feature_key = f"feature_{i}"
            if feature_key in self.feature_importance:
                value_score += self.feature_importance[feature_key] * abs(feature_val)
        
        # Normalize
        max_importance = max(self.feature_importance.values()) if self.feature_importance else 1.0
        return min(1.0, value_score / (max_importance * 10))
    
    def get_top_features(self, top_n: int = 5) -> List[Tuple[str, float]]:
        """Get most important features for learning"""
        sorted_features = sorted(
            self.feature_importance.items(),
            key=lambda x: -x[1]
        )
        return sorted_features[:top_n]


class LongTermLearningTracker:
    """
    Tracks learning curves and long-term system improvement
    
    Why this matters: Need to understand if system is continuously
    improving or plateauing
    """
    
    def __init__(self):
        self.accuracy_timeline: List[Tuple[float, float]] = []  # (timestamp, accuracy)
        self.label_count_timeline: List[Tuple[float, int]] = []
        self.cost_timeline: List[Tuple[float, float]] = []
    
    def record_checkpoint(
        self,
        timestamp: float,
        accuracy: float,
        label_count: int,
        cumulative_cost: float
    ):
        """Record system state at checkpoint"""
        self.accuracy_timeline.append((timestamp, accuracy))
        self.label_count_timeline.append((timestamp, label_count))
        self.cost_timeline.append((timestamp, cumulative_cost))
    
    def analyze_learning_curve(self) -> Dict:
        """
        Analyze learning curve characteristics
        
        Returns: curve type, improvement rate, plateau detection
        """
        if len(self.accuracy_timeline) < 5:
            return {'status': 'insufficient_data'}
        
        accuracies = [acc for _, acc in self.accuracy_timeline]
        
        # Calculate improvement rate
        recent_improvement = accuracies[-1] - accuracies[-5]
        overall_improvement = accuracies[-1] - accuracies[0]
        
        # Detect plateau (improvement < 0.5% over last 5 checkpoints)
        is_plateauing = recent_improvement < 0.005
        
        # Calculate efficiency (accuracy per 100 labels)
        if len(self.label_count_timeline) >= 2:
            label_delta = self.label_count_timeline[-1][1] - self.label_count_timeline[0][1]
            acc_delta = accuracies[-1] - accuracies[0]
            efficiency = (acc_delta / max(1, label_delta)) * 100
        else:
            efficiency = 0.0
        
        return {
            'status': 'active',
            'overall_improvement': overall_improvement,
            'recent_improvement': recent_improvement,
            'is_plateauing': is_plateauing,
            'efficiency': efficiency,
            'total_checkpoints': len(self.accuracy_timeline)
        }
