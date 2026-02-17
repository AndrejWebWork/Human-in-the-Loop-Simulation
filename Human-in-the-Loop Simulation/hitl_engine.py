"""
Human-in-the-Loop Simulation Engine
Core system for modeling realistic human feedback loops in ML systems
"""
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Callable
from enum import Enum
import time
from collections import deque
import warnings


class OperatorSkillLevel(Enum):
    NOVICE = "novice"
    INTERMEDIATE = "intermediate"
    EXPERT = "expert"


class ReviewDecision(Enum):
    ACCEPT = "accept"
    CORRECT = "correct"
    REJECT = "reject"
    DEFER = "defer"


class Priority(Enum):
    CRITICAL = 4
    HIGH = 3
    MEDIUM = 2
    LOW = 1


@dataclass
class Prediction:
    """Model prediction with confidence metadata"""
    sample_id: str
    features: np.ndarray
    prediction: int
    confidence: float
    entropy: Optional[float] = None
    ensemble_disagreement: Optional[float] = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class HumanFeedback:
    """Human operator feedback on a prediction"""
    sample_id: str
    operator_id: str
    decision: ReviewDecision
    corrected_label: Optional[int]
    response_time: float
    confidence: float
    timestamp: float
    explanation: Optional[str] = None


@dataclass
class QueueItem:
    """Item in the labeling queue"""
    prediction: Prediction
    priority: Priority
    queued_at: float
    attempts: int = 0
    sla_deadline: Optional[float] = None


class HumanOperator:
    """
    Simulates realistic human operator behavior with:
    - Variable response time
    - Imperfect judgment
    - Inconsistent decisions
    - Fatigue modeling
    - Skill-level differences
    """
    
    def __init__(
        self,
        operator_id: str,
        skill_level: OperatorSkillLevel,
        base_accuracy: float = 0.95,
        base_response_time: float = 5.0,
        fatigue_rate: float = 0.001,
        inconsistency_rate: float = 0.05
    ):
        self.operator_id = operator_id
        self.skill_level = skill_level
        self.base_accuracy = base_accuracy
        self.base_response_time = base_response_time
        self.fatigue_rate = fatigue_rate
        self.inconsistency_rate = inconsistency_rate
        
        # State tracking
        self.reviews_completed = 0
        self.current_fatigue = 0.0
        self.last_review_time = time.time()
        self.decision_history: List[HumanFeedback] = []
        
        # Skill-based adjustments
        self._apply_skill_adjustments()
    
    def _apply_skill_adjustments(self):
        """Adjust operator parameters based on skill level"""
        if self.skill_level == OperatorSkillLevel.NOVICE:
            self.base_accuracy *= 0.85
            self.base_response_time *= 1.5
            self.inconsistency_rate *= 1.8
        elif self.skill_level == OperatorSkillLevel.EXPERT:
            self.base_accuracy = min(0.98, self.base_accuracy * 1.05)
            self.base_response_time *= 0.7
            self.inconsistency_rate *= 0.5
    
    def review(self, prediction: Prediction, true_label: Optional[int] = None) -> HumanFeedback:
        """
        Simulate human review with realistic imperfections
        
        Why this matters: Real operators make mistakes, get tired, and are inconsistent.
        Perfect simulation would not prepare systems for production reality.
        """
        # Update fatigue
        self.current_fatigue = min(1.0, self.current_fatigue + self.fatigue_rate)
        
        # Calculate effective accuracy (degraded by fatigue)
        effective_accuracy = self.base_accuracy * (1 - 0.3 * self.current_fatigue)
        
        # Simulate response time with variability
        response_time = np.random.gamma(
            shape=2.0,
            scale=self.base_response_time / 2.0
        ) * (1 + 0.5 * self.current_fatigue)
        
        # Simulate decision making
        is_correct_judgment = np.random.random() < effective_accuracy
        
        # Add inconsistency - sometimes change mind on similar cases
        if np.random.random() < self.inconsistency_rate:
            is_correct_judgment = not is_correct_judgment
        
        # Make decision
        if true_label is not None:
            # Supervised simulation
            if is_correct_judgment:
                if prediction.prediction == true_label:
                    decision = ReviewDecision.ACCEPT
                    corrected_label = None
                else:
                    decision = ReviewDecision.CORRECT
                    corrected_label = true_label
            else:
                # Operator makes mistake
                if prediction.prediction == true_label:
                    decision = ReviewDecision.CORRECT
                    corrected_label = np.random.randint(0, 10)  # Random wrong correction
                else:
                    decision = ReviewDecision.ACCEPT  # Accepts wrong prediction
                    corrected_label = None
        else:
            # Unsupervised - use confidence as guide
            if prediction.confidence > 0.9:
                decision = ReviewDecision.ACCEPT if is_correct_judgment else ReviewDecision.CORRECT
                corrected_label = None if decision == ReviewDecision.ACCEPT else np.random.randint(0, 10)
            else:
                decision = ReviewDecision.CORRECT
                corrected_label = np.random.randint(0, 10)
        
        # Operator confidence (not always aligned with correctness)
        operator_confidence = np.clip(
            np.random.beta(8, 2) if is_correct_judgment else np.random.beta(5, 5),
            0.3, 0.99
        )
        
        feedback = HumanFeedback(
            sample_id=prediction.sample_id,
            operator_id=self.operator_id,
            decision=decision,
            corrected_label=corrected_label,
            response_time=response_time,
            confidence=operator_confidence,
            timestamp=time.time()
        )
        
        self.reviews_completed += 1
        self.decision_history.append(feedback)
        self.last_review_time = time.time()
        
        return feedback
    
    def rest(self):
        """Simulate operator rest/break - reduces fatigue"""
        self.current_fatigue = max(0.0, self.current_fatigue - 0.3)
    
    def is_available(self, current_time: float) -> bool:
        """Check if operator is available (simulates work hours, breaks)"""
        # Simple availability: 80% chance available
        return np.random.random() < 0.8


class ConfidenceRouter:
    """
    Routes predictions based on confidence to appropriate handling:
    - High confidence: auto-accept
    - Medium confidence: queue for review
    - Low confidence: forced human intervention
    - Uncertainty spikes: escalate
    """
    
    def __init__(
        self,
        auto_accept_threshold: float = 0.95,
        review_threshold: float = 0.70,
        escalation_threshold: float = 0.50,
        entropy_threshold: float = 1.5,
        disagreement_threshold: float = 0.3
    ):
        self.auto_accept_threshold = auto_accept_threshold
        self.review_threshold = review_threshold
        self.escalation_threshold = escalation_threshold
        self.entropy_threshold = entropy_threshold
        self.disagreement_threshold = disagreement_threshold
        
        self.routing_stats = {
            'auto_accepted': 0,
            'queued_review': 0,
            'forced_review': 0,
            'escalated': 0
        }
    
    def route(self, prediction: Prediction) -> Tuple[str, Priority]:
        """
        Determine routing decision and priority
        
        Returns: (action, priority)
        - action: 'auto_accept', 'queue', 'force_review', 'escalate'
        - priority: Priority enum
        """
        # Check for uncertainty spikes (multiple signals)
        uncertainty_signals = []
        
        if prediction.confidence < self.escalation_threshold:
            uncertainty_signals.append('low_confidence')
        
        if prediction.entropy and prediction.entropy > self.entropy_threshold:
            uncertainty_signals.append('high_entropy')
        
        if prediction.ensemble_disagreement and prediction.ensemble_disagreement > self.disagreement_threshold:
            uncertainty_signals.append('high_disagreement')
        
        # Escalation logic
        if len(uncertainty_signals) >= 2:
            self.routing_stats['escalated'] += 1
            return 'escalate', Priority.CRITICAL
        
        # Standard routing
        if prediction.confidence >= self.auto_accept_threshold:
            self.routing_stats['auto_accepted'] += 1
            return 'auto_accept', Priority.LOW
        elif prediction.confidence >= self.review_threshold:
            self.routing_stats['queued_review'] += 1
            return 'queue', Priority.MEDIUM
        elif prediction.confidence >= self.escalation_threshold:
            self.routing_stats['forced_review'] += 1
            return 'force_review', Priority.HIGH
        else:
            self.routing_stats['escalated'] += 1
            return 'escalate', Priority.CRITICAL


class LabelingQueue:
    """
    Virtual labeling queue with realistic behavior:
    - Priority-based ordering
    - SLA simulation
    - Backlog growth & decay
    - Reviewer assignment logic
    - Drop/defer policies
    """
    
    def __init__(
        self,
        max_queue_size: int = 1000,
        sla_hours: Dict[Priority, float] = None,
        drop_threshold: int = 500
    ):
        self.max_queue_size = max_queue_size
        self.sla_hours = sla_hours or {
            Priority.CRITICAL: 1.0,
            Priority.HIGH: 4.0,
            Priority.MEDIUM: 24.0,
            Priority.LOW: 72.0
        }
        self.drop_threshold = drop_threshold
        
        # Priority queues
        self.queues: Dict[Priority, deque] = {
            priority: deque() for priority in Priority
        }
        
        self.stats = {
            'items_queued': 0,
            'items_processed': 0,
            'items_dropped': 0,
            'sla_violations': 0,
            'total_wait_time': 0.0
        }
    
    def enqueue(self, prediction: Prediction, priority: Priority) -> bool:
        """
        Add item to queue with SLA tracking
        
        Returns: True if queued, False if dropped
        """
        current_size = sum(len(q) for q in self.queues.values())
        
        # Drop policy: if queue too large and priority is low
        if current_size >= self.drop_threshold and priority in [Priority.LOW, Priority.MEDIUM]:
            self.stats['items_dropped'] += 1
            return False
        
        # Force drop if at max capacity
        if current_size >= self.max_queue_size:
            self.stats['items_dropped'] += 1
            return False
        
        # Calculate SLA deadline
        sla_deadline = time.time() + (self.sla_hours[priority] * 3600)
        
        item = QueueItem(
            prediction=prediction,
            priority=priority,
            queued_at=time.time(),
            sla_deadline=sla_deadline
        )
        
        self.queues[priority].append(item)
        self.stats['items_queued'] += 1
        return True
    
    def dequeue(self) -> Optional[QueueItem]:
        """
        Get next item for review (priority-based)
        
        Simulates realistic queue behavior: highest priority first,
        but with SLA awareness
        """
        current_time = time.time()
        
        # Check for SLA violations in lower priority queues
        for priority in [Priority.MEDIUM, Priority.LOW]:
            if self.queues[priority]:
                item = self.queues[priority][0]
                if item.sla_deadline and current_time > item.sla_deadline:
                    # Escalate due to SLA
                    self.stats['sla_violations'] += 1
                    return self.queues[priority].popleft()
        
        # Standard priority-based dequeue
        for priority in [Priority.CRITICAL, Priority.HIGH, Priority.MEDIUM, Priority.LOW]:
            if self.queues[priority]:
                item = self.queues[priority].popleft()
                self.stats['items_processed'] += 1
                self.stats['total_wait_time'] += (current_time - item.queued_at)
                return item
        
        return None
    
    def get_backlog_size(self) -> Dict[Priority, int]:
        """Get current queue sizes by priority"""
        return {priority: len(queue) for priority, queue in self.queues.items()}
    
    def get_average_wait_time(self) -> float:
        """Calculate average wait time for processed items"""
        if self.stats['items_processed'] == 0:
            return 0.0
        return self.stats['total_wait_time'] / self.stats['items_processed']
