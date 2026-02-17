"""
Feedback Ingestion & Safe Retraining Module
Handles human feedback with validation, conflict resolution, and safe learning
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import warnings
from hitl_engine import HumanFeedback, ReviewDecision


@dataclass
class LabelConflict:
    """Represents conflicting labels from multiple operators"""
    sample_id: str
    labels: List[int]
    operator_ids: List[str]
    confidences: List[float]
    resolved_label: Optional[int] = None
    resolution_method: Optional[str] = None


@dataclass
class FeedbackBatch:
    """Batch of validated feedback ready for retraining"""
    feedbacks: List[HumanFeedback]
    quality_score: float
    noise_estimate: float
    timestamp: float


class LabelValidator:
    """
    Validates human labels for quality and consistency
    
    Critical for safety: Never blindly trust human feedback
    """
    
    def __init__(
        self,
        min_confidence: float = 0.5,
        max_response_time: float = 300.0
    ):
        self.min_confidence = min_confidence
        self.max_response_time = max_response_time
        
        self.validation_stats = {
            'total_validated': 0,
            'rejected_low_confidence': 0,
            'rejected_timeout': 0,
            'accepted': 0
        }
    
    def validate(self, feedback: HumanFeedback) -> Tuple[bool, str]:
        """
        Validate single feedback item
        
        Returns: (is_valid, reason)
        """
        self.validation_stats['total_validated'] += 1
        
        # Check confidence threshold
        if feedback.confidence < self.min_confidence:
            self.validation_stats['rejected_low_confidence'] += 1
            return False, f"Low confidence: {feedback.confidence:.2f}"
        
        # Check response time (too fast = careless, too slow = distracted)
        if feedback.response_time > self.max_response_time:
            self.validation_stats['rejected_timeout'] += 1
            return False, f"Response time too long: {feedback.response_time:.1f}s"
        
        if feedback.response_time < 0.5:
            return False, "Response time suspiciously fast"
        
        self.validation_stats['accepted'] += 1
        return True, "Valid"
    
    def batch_validate(self, feedbacks: List[HumanFeedback]) -> List[HumanFeedback]:
        """Validate batch of feedback, return only valid items"""
        valid_feedbacks = []
        for feedback in feedbacks:
            is_valid, reason = self.validate(feedback)
            if is_valid:
                valid_feedbacks.append(feedback)
        return valid_feedbacks


class ConflictResolver:
    """
    Resolves conflicts when multiple operators label the same sample differently
    
    Why this matters: Operator disagreement reveals ambiguous cases and
    potential label noise
    """
    
    def __init__(self, operator_trust_scores: Optional[Dict[str, float]] = None):
        self.operator_trust_scores = operator_trust_scores or {}
        self.conflicts_resolved = 0
        self.resolution_methods_used = defaultdict(int)
    
    def detect_conflicts(
        self,
        feedbacks: List[HumanFeedback]
    ) -> List[LabelConflict]:
        """Detect samples with conflicting labels"""
        sample_feedbacks = defaultdict(list)
        
        for feedback in feedbacks:
            if feedback.decision == ReviewDecision.CORRECT and feedback.corrected_label is not None:
                sample_feedbacks[feedback.sample_id].append(feedback)
        
        conflicts = []
        for sample_id, sample_feedback_list in sample_feedbacks.items():
            if len(sample_feedback_list) > 1:
                labels = [f.corrected_label for f in sample_feedback_list]
                if len(set(labels)) > 1:  # Actual conflict
                    conflicts.append(LabelConflict(
                        sample_id=sample_id,
                        labels=labels,
                        operator_ids=[f.operator_id for f in sample_feedback_list],
                        confidences=[f.confidence for f in sample_feedback_list]
                    ))
        
        return conflicts
    
    def resolve(self, conflict: LabelConflict) -> LabelConflict:
        """
        Resolve conflict using multiple strategies
        
        Strategies:
        1. Trust-weighted voting (if trust scores available)
        2. Confidence-weighted voting
        3. Majority voting
        4. Expert override (if expert involved)
        """
        # Strategy 1: Trust-weighted voting
        if all(op_id in self.operator_trust_scores for op_id in conflict.operator_ids):
            trust_weights = [self.operator_trust_scores[op_id] for op_id in conflict.operator_ids]
            weighted_votes = defaultdict(float)
            for label, weight in zip(conflict.labels, trust_weights):
                weighted_votes[label] += weight
            
            conflict.resolved_label = max(weighted_votes.items(), key=lambda x: x[1])[0]
            conflict.resolution_method = "trust_weighted"
            self.resolution_methods_used["trust_weighted"] += 1
            self.conflicts_resolved += 1
            return conflict
        
        # Strategy 2: Confidence-weighted voting
        confidence_votes = defaultdict(float)
        for label, confidence in zip(conflict.labels, conflict.confidences):
            confidence_votes[label] += confidence
        
        conflict.resolved_label = max(confidence_votes.items(), key=lambda x: x[1])[0]
        conflict.resolution_method = "confidence_weighted"
        self.resolution_methods_used["confidence_weighted"] += 1
        self.conflicts_resolved += 1
        return conflict


class LabelNoiseEstimator:
    """
    Estimates noise level in human labels
    
    Why this matters: High noise should reduce learning rate or
    trigger additional validation
    """
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.disagreement_history: List[float] = []
    
    def estimate_noise(
        self,
        feedbacks: List[HumanFeedback],
        conflicts: List[LabelConflict]
    ) -> float:
        """
        Estimate label noise from disagreement patterns
        
        Returns: noise estimate in [0, 1]
        """
        if not feedbacks:
            return 0.0
        
        # Calculate disagreement rate
        disagreement_rate = len(conflicts) / len(feedbacks) if feedbacks else 0.0
        
        # Calculate confidence variance (high variance = uncertain labels)
        confidences = [f.confidence for f in feedbacks]
        confidence_variance = np.var(confidences) if confidences else 0.0
        
        # Combined noise estimate
        noise_estimate = 0.6 * disagreement_rate + 0.4 * confidence_variance
        
        self.disagreement_history.append(disagreement_rate)
        if len(self.disagreement_history) > self.window_size:
            self.disagreement_history.pop(0)
        
        return min(1.0, noise_estimate)
    
    def get_noise_trend(self) -> str:
        """Analyze if noise is increasing, decreasing, or stable"""
        if len(self.disagreement_history) < 10:
            return "insufficient_data"
        
        recent = np.mean(self.disagreement_history[-10:])
        older = np.mean(self.disagreement_history[-20:-10]) if len(self.disagreement_history) >= 20 else recent
        
        if recent > older * 1.2:
            return "increasing"
        elif recent < older * 0.8:
            return "decreasing"
        else:
            return "stable"


class SafeRetrainingController:
    """
    Controls when and how to retrain models safely
    
    Critical safety component: Prevents runaway retraining and bias amplification
    """
    
    def __init__(
        self,
        min_samples_for_retrain: int = 50,
        max_noise_threshold: float = 0.3,
        min_quality_score: float = 0.7,
        cooldown_period: float = 3600.0  # 1 hour
    ):
        self.min_samples_for_retrain = min_samples_for_retrain
        self.max_noise_threshold = max_noise_threshold
        self.min_quality_score = min_quality_score
        self.cooldown_period = cooldown_period
        
        self.last_retrain_time = 0.0
        self.retrain_count = 0
        self.rejected_retrains = 0
        
        self.rejection_reasons = defaultdict(int)
    
    def should_retrain(
        self,
        feedback_batch: FeedbackBatch,
        current_time: float
    ) -> Tuple[bool, str]:
        """
        Determine if retraining is safe and beneficial
        
        Returns: (should_retrain, reason)
        """
        # Check cooldown period
        if current_time - self.last_retrain_time < self.cooldown_period:
            self.rejection_reasons['cooldown'] += 1
            self.rejected_retrains += 1
            return False, "Cooldown period not elapsed"
        
        # Check minimum samples
        if len(feedback_batch.feedbacks) < self.min_samples_for_retrain:
            self.rejection_reasons['insufficient_samples'] += 1
            self.rejected_retrains += 1
            return False, f"Insufficient samples: {len(feedback_batch.feedbacks)}"
        
        # Check noise level
        if feedback_batch.noise_estimate > self.max_noise_threshold:
            self.rejection_reasons['high_noise'] += 1
            self.rejected_retrains += 1
            return False, f"Noise too high: {feedback_batch.noise_estimate:.2f}"
        
        # Check quality score
        if feedback_batch.quality_score < self.min_quality_score:
            self.rejection_reasons['low_quality'] += 1
            self.rejected_retrains += 1
            return False, f"Quality too low: {feedback_batch.quality_score:.2f}"
        
        # All checks passed
        self.last_retrain_time = current_time
        self.retrain_count += 1
        return True, "Safe to retrain"
    
    def get_confidence_weights(self, feedbacks: List[HumanFeedback]) -> np.ndarray:
        """
        Calculate confidence-based sample weights for retraining
        
        Why this matters: High-confidence labels should have more influence
        """
        confidences = np.array([f.confidence for f in feedbacks])
        
        # Normalize to [0.5, 1.0] range to avoid zero weights
        weights = 0.5 + 0.5 * (confidences / np.max(confidences))
        
        return weights


class FeedbackIngestionPipeline:
    """
    Complete pipeline for ingesting and processing human feedback
    """
    
    def __init__(self):
        self.validator = LabelValidator()
        self.conflict_resolver = ConflictResolver()
        self.noise_estimator = LabelNoiseEstimator()
        self.retrain_controller = SafeRetrainingController()
        
        self.processed_batches: List[FeedbackBatch] = []
    
    def process_feedback(
        self,
        feedbacks: List[HumanFeedback],
        current_time: float
    ) -> Optional[FeedbackBatch]:
        """
        Process feedback through complete pipeline
        
        Returns: FeedbackBatch if ready for retraining, None otherwise
        """
        # Step 1: Validate
        valid_feedbacks = self.validator.batch_validate(feedbacks)
        
        if not valid_feedbacks:
            return None
        
        # Step 2: Detect and resolve conflicts
        conflicts = self.conflict_resolver.detect_conflicts(valid_feedbacks)
        for conflict in conflicts:
            self.conflict_resolver.resolve(conflict)
        
        # Step 3: Estimate noise
        noise_estimate = self.noise_estimator.estimate_noise(valid_feedbacks, conflicts)
        
        # Step 4: Calculate quality score
        avg_confidence = np.mean([f.confidence for f in valid_feedbacks])
        conflict_penalty = len(conflicts) / len(valid_feedbacks) if valid_feedbacks else 0
        quality_score = avg_confidence * (1 - 0.5 * conflict_penalty)
        
        # Step 5: Create batch
        batch = FeedbackBatch(
            feedbacks=valid_feedbacks,
            quality_score=quality_score,
            noise_estimate=noise_estimate,
            timestamp=current_time
        )
        
        # Step 6: Check if safe to retrain
        should_retrain, reason = self.retrain_controller.should_retrain(batch, current_time)
        
        if should_retrain:
            self.processed_batches.append(batch)
            return batch
        else:
            warnings.warn(f"Retraining rejected: {reason}")
            return None
    
    def get_pipeline_stats(self) -> dict:
        """Get comprehensive pipeline statistics"""
        return {
            'validation': self.validator.validation_stats,
            'conflicts_resolved': self.conflict_resolver.conflicts_resolved,
            'resolution_methods': dict(self.conflict_resolver.resolution_methods_used),
            'noise_trend': self.noise_estimator.get_noise_trend(),
            'retrains_completed': self.retrain_controller.retrain_count,
            'retrains_rejected': self.retrain_controller.rejected_retrains,
            'rejection_reasons': dict(self.retrain_controller.rejection_reasons)
        }
