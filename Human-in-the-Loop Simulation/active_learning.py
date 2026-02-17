"""
Active Learning Module
Implements production-grade active learning strategies with realistic triggers
"""
import numpy as np
from typing import List, Tuple, Optional, Set
from dataclasses import dataclass
from enum import Enum
from hitl_engine import Prediction


class SamplingStrategy(Enum):
    UNCERTAINTY = "uncertainty"
    DISAGREEMENT = "disagreement"
    DRIFT_AWARE = "drift_aware"
    COST_AWARE = "cost_aware"
    DIVERSITY = "diversity"


@dataclass
class ActiveLearningTrigger:
    """Represents when and why active learning should fire"""
    strategy: SamplingStrategy
    reason: str
    urgency: float  # 0-1 scale
    sample_budget: int


class UncertaintySampler:
    """
    Uncertainty-based sampling: select samples where model is least confident
    
    Why this fires: Model confidence drops below threshold, indicating
    the model is encountering unfamiliar patterns
    """
    
    def __init__(self, confidence_threshold: float = 0.7):
        self.confidence_threshold = confidence_threshold
    
    def should_trigger(self, recent_predictions: List[Prediction]) -> Optional[ActiveLearningTrigger]:
        """Check if uncertainty sampling should trigger"""
        if not recent_predictions:
            return None
        
        low_confidence_ratio = sum(
            1 for p in recent_predictions if p.confidence < self.confidence_threshold
        ) / len(recent_predictions)
        
        if low_confidence_ratio > 0.2:  # More than 20% uncertain
            return ActiveLearningTrigger(
                strategy=SamplingStrategy.UNCERTAINTY,
                reason=f"High uncertainty rate: {low_confidence_ratio:.2%}",
                urgency=min(1.0, low_confidence_ratio * 2),
                sample_budget=int(50 * low_confidence_ratio)
            )
        return None
    
    def sample(self, predictions: List[Prediction], n_samples: int) -> List[Prediction]:
        """Select n most uncertain samples"""
        sorted_preds = sorted(predictions, key=lambda p: p.confidence)
        return sorted_preds[:n_samples]


class DisagreementSampler:
    """
    Disagreement-based sampling: select samples where ensemble models disagree
    
    Why this fires: High variance in ensemble predictions indicates
    decision boundary regions or ambiguous cases
    """
    
    def __init__(self, disagreement_threshold: float = 0.25):
        self.disagreement_threshold = disagreement_threshold
    
    def should_trigger(self, recent_predictions: List[Prediction]) -> Optional[ActiveLearningTrigger]:
        """Check if disagreement sampling should trigger"""
        predictions_with_disagreement = [
            p for p in recent_predictions 
            if p.ensemble_disagreement is not None
        ]
        
        if not predictions_with_disagreement:
            return None
        
        high_disagreement_ratio = sum(
            1 for p in predictions_with_disagreement 
            if p.ensemble_disagreement > self.disagreement_threshold
        ) / len(predictions_with_disagreement)
        
        if high_disagreement_ratio > 0.15:
            return ActiveLearningTrigger(
                strategy=SamplingStrategy.DISAGREEMENT,
                reason=f"High ensemble disagreement: {high_disagreement_ratio:.2%}",
                urgency=min(1.0, high_disagreement_ratio * 3),
                sample_budget=int(40 * high_disagreement_ratio)
            )
        return None
    
    def sample(self, predictions: List[Prediction], n_samples: int) -> List[Prediction]:
        """Select n samples with highest disagreement"""
        valid_preds = [p for p in predictions if p.ensemble_disagreement is not None]
        sorted_preds = sorted(valid_preds, key=lambda p: -p.ensemble_disagreement)
        return sorted_preds[:n_samples]


class DriftAwareSampler:
    """
    Drift-aware sampling: detect distribution shift and sample from new regions
    
    Why this fires: Input distribution changes over time, model needs
    retraining on new data patterns
    """
    
    def __init__(self, window_size: int = 100, drift_threshold: float = 0.15):
        self.window_size = window_size
        self.drift_threshold = drift_threshold
        self.reference_distribution: Optional[np.ndarray] = None
    
    def _estimate_distribution(self, predictions: List[Prediction]) -> np.ndarray:
        """Estimate feature distribution (simplified)"""
        if not predictions:
            return np.array([])
        
        features = np.array([p.features.flatten()[:10] for p in predictions])  # Use first 10 dims
        return np.mean(features, axis=0)
    
    def should_trigger(self, recent_predictions: List[Prediction]) -> Optional[ActiveLearningTrigger]:
        """Check if drift-aware sampling should trigger"""
        if len(recent_predictions) < self.window_size:
            return None
        
        current_dist = self._estimate_distribution(recent_predictions[-self.window_size:])
        
        if self.reference_distribution is None:
            self.reference_distribution = current_dist
            return None
        
        # Calculate drift (simplified KL divergence approximation)
        drift_score = np.mean(np.abs(current_dist - self.reference_distribution))
        
        if drift_score > self.drift_threshold:
            return ActiveLearningTrigger(
                strategy=SamplingStrategy.DRIFT_AWARE,
                reason=f"Distribution drift detected: {drift_score:.3f}",
                urgency=min(1.0, drift_score / self.drift_threshold),
                sample_budget=min(100, int(50 * drift_score / self.drift_threshold))
            )
        return None
    
    def sample(self, predictions: List[Prediction], n_samples: int) -> List[Prediction]:
        """Sample from regions showing most drift"""
        # Sample recent predictions (where drift is occurring)
        return predictions[-n_samples:] if len(predictions) >= n_samples else predictions


class CostAwareSampler:
    """
    Cost-aware sampling: balance information gain vs labeling cost
    
    Why this fires: Need to maximize learning efficiency when
    labeling budget is constrained
    """
    
    def __init__(self, cost_per_label: float = 1.0, budget_threshold: float = 0.3):
        self.cost_per_label = cost_per_label
        self.budget_threshold = budget_threshold
        self.total_budget = 1000.0
        self.spent_budget = 0.0
    
    def should_trigger(self, recent_predictions: List[Prediction]) -> Optional[ActiveLearningTrigger]:
        """Check if cost-aware sampling should trigger"""
        remaining_ratio = (self.total_budget - self.spent_budget) / self.total_budget
        
        if remaining_ratio < self.budget_threshold:
            return ActiveLearningTrigger(
                strategy=SamplingStrategy.COST_AWARE,
                reason=f"Budget constraint: {remaining_ratio:.1%} remaining",
                urgency=1.0 - remaining_ratio,
                sample_budget=int((self.total_budget - self.spent_budget) / self.cost_per_label * 0.5)
            )
        return None
    
    def sample(self, predictions: List[Prediction], n_samples: int) -> List[Prediction]:
        """Select samples with highest information gain per cost"""
        # Score by uncertainty / cost (simplified - assume uniform cost)
        scored = [(p, 1.0 - p.confidence) for p in predictions]
        scored.sort(key=lambda x: -x[1])
        
        selected = [p for p, _ in scored[:n_samples]]
        self.spent_budget += len(selected) * self.cost_per_label
        return selected


class DiversitySampler:
    """
    Diversity-based sampling: ensure coverage of feature space
    
    Why this fires: Avoid redundant labels, ensure model learns
    from diverse examples
    """
    
    def __init__(self, diversity_threshold: float = 0.5):
        self.diversity_threshold = diversity_threshold
        self.labeled_samples: Set[str] = set()
    
    def should_trigger(self, recent_predictions: List[Prediction]) -> Optional[ActiveLearningTrigger]:
        """Check if diversity sampling should trigger"""
        # Trigger periodically to maintain diversity
        if len(recent_predictions) > 200 and len(recent_predictions) % 100 == 0:
            return ActiveLearningTrigger(
                strategy=SamplingStrategy.DIVERSITY,
                reason="Periodic diversity check",
                urgency=0.5,
                sample_budget=30
            )
        return None
    
    def sample(self, predictions: List[Prediction], n_samples: int) -> List[Prediction]:
        """Select diverse samples using greedy k-center approach"""
        if not predictions:
            return []
        
        selected = []
        remaining = list(predictions)
        
        # Start with most uncertain
        remaining.sort(key=lambda p: p.confidence)
        selected.append(remaining.pop(0))
        
        # Greedily select most distant from already selected
        while len(selected) < n_samples and remaining:
            max_min_dist = -1
            best_idx = 0
            
            for i, pred in enumerate(remaining):
                # Calculate min distance to selected samples
                min_dist = min(
                    np.linalg.norm(pred.features - s.features)
                    for s in selected
                )
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_idx = i
            
            selected.append(remaining.pop(best_idx))
        
        return selected


class ActiveLearningOrchestrator:
    """
    Orchestrates multiple active learning strategies with intelligent triggering
    """
    
    def __init__(self):
        self.samplers = {
            SamplingStrategy.UNCERTAINTY: UncertaintySampler(),
            SamplingStrategy.DISAGREEMENT: DisagreementSampler(),
            SamplingStrategy.DRIFT_AWARE: DriftAwareSampler(),
            SamplingStrategy.COST_AWARE: CostAwareSampler(),
            SamplingStrategy.DIVERSITY: DiversitySampler()
        }
        
        self.trigger_history: List[ActiveLearningTrigger] = []
    
    def check_triggers(self, recent_predictions: List[Prediction]) -> List[ActiveLearningTrigger]:
        """
        Check all sampling strategies for triggers
        
        Returns list of active triggers sorted by urgency
        """
        triggers = []
        
        for strategy, sampler in self.samplers.items():
            trigger = sampler.should_trigger(recent_predictions)
            if trigger:
                triggers.append(trigger)
                self.trigger_history.append(trigger)
        
        # Sort by urgency
        triggers.sort(key=lambda t: -t.urgency)
        return triggers
    
    def execute_sampling(
        self,
        predictions: List[Prediction],
        trigger: ActiveLearningTrigger
    ) -> List[Prediction]:
        """Execute sampling based on trigger"""
        sampler = self.samplers[trigger.strategy]
        return sampler.sample(predictions, trigger.sample_budget)
    
    def get_trigger_summary(self) -> dict:
        """Get summary of trigger history"""
        if not self.trigger_history:
            return {}
        
        summary = {}
        for strategy in SamplingStrategy:
            strategy_triggers = [t for t in self.trigger_history if t.strategy == strategy]
            if strategy_triggers:
                summary[strategy.value] = {
                    'count': len(strategy_triggers),
                    'avg_urgency': np.mean([t.urgency for t in strategy_triggers]),
                    'total_samples': sum(t.sample_budget for t in strategy_triggers)
                }
        return summary
