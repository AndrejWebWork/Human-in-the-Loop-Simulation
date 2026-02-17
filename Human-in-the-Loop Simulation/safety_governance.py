"""
Safety, Ethics & Governance Module
Production-grade safety controls and responsible AI practices
"""
import numpy as np
from typing import List, Dict, Optional, Set, Callable, Tuple
from dataclasses import dataclass
from enum import Enum
from collections import defaultdict
import warnings


class SafetyLevel(Enum):
    SAFE = "safe"
    WARNING = "warning"
    CRITICAL = "critical"
    EMERGENCY_STOP = "emergency_stop"


class BiasType(Enum):
    SELECTION_BIAS = "selection_bias"
    CONFIRMATION_BIAS = "confirmation_bias"
    AUTOMATION_BIAS = "automation_bias"
    FEEDBACK_LOOP_BIAS = "feedback_loop_bias"


@dataclass
class SafetyAlert:
    """Safety alert with severity and recommended action"""
    level: SafetyLevel
    alert_type: str
    message: str
    timestamp: float
    recommended_action: str
    auto_triggered: bool = False


class KillSwitch:
    """
    Emergency stop mechanism for HITL system
    
    Why this matters: Must be able to immediately halt automation
    when safety issues detected
    """
    
    def __init__(self):
        self.is_active = False
        self.trigger_reason: Optional[str] = None
        self.trigger_timestamp: Optional[float] = None
        self.manual_override_enabled = True
    
    def activate(self, reason: str, timestamp: float):
        """Activate kill switch - stops all automation"""
        self.is_active = True
        self.trigger_reason = reason
        self.trigger_timestamp = timestamp
        warnings.warn(f"[KILL SWITCH] ACTIVATED: {reason}", UserWarning)
    
    def deactivate(self, override_code: str):
        """Deactivate kill switch with authorization"""
        if not self.manual_override_enabled:
            raise PermissionError("Manual override disabled - requires system reset")
        
        # Simple authorization check (in production, use proper auth)
        if override_code == "SAFETY_OVERRIDE_AUTHORIZED":
            self.is_active = False
            self.trigger_reason = None
            self.trigger_timestamp = None
        else:
            raise PermissionError("Invalid override code")
    
    def check_status(self) -> bool:
        """Check if system is stopped"""
        return self.is_active


class BiasDetector:
    """
    Detects various types of bias in HITL system
    
    Why this matters: Feedback loops can amplify existing biases,
    leading to unfair or unsafe outcomes
    """
    
    def __init__(self, sensitivity: float = 0.15):
        self.sensitivity = sensitivity
        self.detected_biases: List[Tuple[BiasType, float, str]] = []
    
    def detect_selection_bias(
        self,
        sampled_features: np.ndarray,
        population_features: np.ndarray
    ) -> Optional[Tuple[BiasType, float, str]]:
        """
        Detect if sampled data is representative of population
        
        Selection bias: When samples don't represent true distribution
        """
        if len(sampled_features) == 0 or len(population_features) == 0:
            return None
        
        # Compare distributions (simplified)
        sample_mean = np.mean(sampled_features, axis=0)
        pop_mean = np.mean(population_features, axis=0)
        
        divergence = np.mean(np.abs(sample_mean - pop_mean))
        
        if divergence > self.sensitivity:
            message = f"Sampled data diverges from population (divergence: {divergence:.3f})"
            self.detected_biases.append((BiasType.SELECTION_BIAS, divergence, message))
            return (BiasType.SELECTION_BIAS, divergence, message)
        
        return None
    
    def detect_confirmation_bias(
        self,
        model_predictions: List[int],
        human_corrections: List[int],
        agreement_threshold: float = 0.9
    ) -> Optional[Tuple[BiasType, float, str]]:
        """
        Detect if humans are just confirming model predictions
        
        Confirmation bias: Humans trust model too much, don't catch errors
        """
        if not model_predictions or not human_corrections:
            return None
        
        agreement_rate = np.mean([
            p == h for p, h in zip(model_predictions, human_corrections)
        ])
        
        if agreement_rate > agreement_threshold:
            message = f"Suspiciously high human-model agreement: {agreement_rate:.2%}"
            self.detected_biases.append((BiasType.CONFIRMATION_BIAS, agreement_rate, message))
            return (BiasType.CONFIRMATION_BIAS, agreement_rate, message)
        
        return None
    
    def detect_automation_bias(
        self,
        high_confidence_errors: int,
        total_high_confidence: int
    ) -> Optional[Tuple[BiasType, float, str]]:
        """
        Detect if high-confidence predictions are being auto-accepted incorrectly
        
        Automation bias: Over-reliance on automated decisions
        """
        if total_high_confidence == 0:
            return None
        
        error_rate = high_confidence_errors / total_high_confidence
        
        if error_rate > 0.05:  # More than 5% errors in high-confidence
            message = f"High error rate in auto-accepted predictions: {error_rate:.2%}"
            self.detected_biases.append((BiasType.AUTOMATION_BIAS, error_rate, message))
            return (BiasType.AUTOMATION_BIAS, error_rate, message)
        
        return None
    
    def detect_feedback_loop_bias(
        self,
        accuracy_timeline: List[float],
        diversity_timeline: List[float]
    ) -> Optional[Tuple[BiasType, float, str]]:
        """
        Detect if model is becoming more confident but less diverse
        
        Feedback loop bias: Model reinforces its own mistakes
        """
        if len(accuracy_timeline) < 5 or len(diversity_timeline) < 5:
            return None
        
        # Check if diversity is decreasing while accuracy plateaus
        diversity_trend = diversity_timeline[-1] - diversity_timeline[0]
        accuracy_trend = accuracy_timeline[-1] - accuracy_timeline[-5]
        
        if diversity_trend < -0.2 and accuracy_trend < 0.01:
            message = "Model diversity decreasing without accuracy gain - possible feedback loop"
            severity = abs(diversity_trend)
            self.detected_biases.append((BiasType.FEEDBACK_LOOP_BIAS, severity, message))
            return (BiasType.FEEDBACK_LOOP_BIAS, severity, message)
        
        return None


class AlertFatigueMonitor:
    """
    Monitors and prevents alert fatigue in operators
    
    Why this matters: Too many alerts → operators ignore them → safety failures
    """
    
    def __init__(
        self,
        max_alerts_per_hour: int = 10,
        fatigue_threshold: float = 0.7
    ):
        self.max_alerts_per_hour = max_alerts_per_hour
        self.fatigue_threshold = fatigue_threshold
        
        self.alert_history: List[Tuple[float, str]] = []
        self.operator_response_rates: Dict[str, float] = {}
    
    def should_send_alert(self, current_time: float, alert_type: str) -> bool:
        """
        Determine if alert should be sent or suppressed
        
        Prevents alert fatigue by rate limiting
        """
        # Remove old alerts (older than 1 hour)
        self.alert_history = [
            (t, a) for t, a in self.alert_history
            if current_time - t < 3600
        ]
        
        # Check rate limit
        if len(self.alert_history) >= self.max_alerts_per_hour:
            # Only send critical alerts
            return alert_type in ['safety_critical', 'emergency']
        
        self.alert_history.append((current_time, alert_type))
        return True
    
    def record_operator_response(self, operator_id: str, responded: bool):
        """Track if operators are responding to alerts"""
        if operator_id not in self.operator_response_rates:
            self.operator_response_rates[operator_id] = 1.0
        
        # Exponential moving average
        current_rate = self.operator_response_rates[operator_id]
        new_rate = 0.9 * current_rate + 0.1 * (1.0 if responded else 0.0)
        self.operator_response_rates[operator_id] = new_rate
    
    def detect_fatigue(self, operator_id: str) -> bool:
        """Check if operator is showing signs of alert fatigue"""
        if operator_id not in self.operator_response_rates:
            return False
        
        return self.operator_response_rates[operator_id] < self.fatigue_threshold


class RunawayRetrainingDetector:
    """
    Detects and prevents runaway retraining loops
    
    Why this matters: Unchecked retraining can amplify errors or
    consume excessive resources
    """
    
    def __init__(
        self,
        max_retrains_per_day: int = 10,
        min_improvement_threshold: float = 0.001
    ):
        self.max_retrains_per_day = max_retrains_per_day
        self.min_improvement_threshold = min_improvement_threshold
        
        self.retrain_history: List[Tuple[float, float]] = []  # (timestamp, accuracy)
    
    def check_retrain_safety(
        self,
        current_time: float,
        current_accuracy: float
    ) -> Tuple[bool, str]:
        """
        Check if retraining is safe
        
        Returns: (is_safe, reason)
        """
        # Remove old history (older than 24 hours)
        self.retrain_history = [
            (t, a) for t, a in self.retrain_history
            if current_time - t < 86400
        ]
        
        # Check rate limit
        if len(self.retrain_history) >= self.max_retrains_per_day:
            return False, f"Retrain rate limit exceeded: {len(self.retrain_history)}/day"
        
        # Check if retraining is actually improving
        if len(self.retrain_history) >= 3:
            recent_accuracies = [a for _, a in self.retrain_history[-3:]]
            improvement = current_accuracy - recent_accuracies[0]
            
            if improvement < self.min_improvement_threshold:
                return False, f"Insufficient improvement: {improvement:.4f}"
        
        self.retrain_history.append((current_time, current_accuracy))
        return True, "Safe to retrain"


class HumanBottleneckDetector:
    """
    Detects when human review becomes a bottleneck
    
    Why this matters: Need to balance automation vs human oversight
    """
    
    def __init__(self, max_queue_time: float = 3600.0):
        self.max_queue_time = max_queue_time
        self.bottleneck_events: List[Dict] = []
    
    def check_bottleneck(
        self,
        queue_size: int,
        avg_wait_time: float,
        operator_availability: float
    ) -> Optional[Dict]:
        """
        Detect bottleneck conditions
        
        Returns: bottleneck info if detected
        """
        bottleneck_signals = []
        
        if avg_wait_time > self.max_queue_time:
            bottleneck_signals.append(f"High wait time: {avg_wait_time:.0f}s")
        
        if queue_size > 100:
            bottleneck_signals.append(f"Large queue: {queue_size} items")
        
        if operator_availability < 0.3:
            bottleneck_signals.append(f"Low availability: {operator_availability:.0%}")
        
        if bottleneck_signals:
            bottleneck = {
                'signals': bottleneck_signals,
                'severity': len(bottleneck_signals),
                'recommendation': self._get_recommendation(bottleneck_signals)
            }
            self.bottleneck_events.append(bottleneck)
            return bottleneck
        
        return None
    
    def _get_recommendation(self, signals: List[str]) -> str:
        """Get recommendation based on bottleneck type"""
        if any('wait time' in s for s in signals):
            return "Consider lowering confidence thresholds or adding operators"
        elif any('queue' in s for s in signals):
            return "Increase auto-accept threshold or add capacity"
        elif any('availability' in s for s in signals):
            return "Schedule more operators or adjust work hours"
        return "Review system capacity"


class SafetyGovernanceController:
    """
    Master controller for all safety and governance mechanisms
    """
    
    def __init__(self):
        self.kill_switch = KillSwitch()
        self.bias_detector = BiasDetector()
        self.alert_monitor = AlertFatigueMonitor()
        self.runaway_detector = RunawayRetrainingDetector()
        self.bottleneck_detector = HumanBottleneckDetector()
        
        self.safety_alerts: List[SafetyAlert] = []
        self.audit_log: List[Dict] = []
    
    def run_safety_checks(
        self,
        system_state: Dict,
        current_time: float
    ) -> List[SafetyAlert]:
        """
        Run all safety checks and generate alerts
        
        system_state should contain:
        - accuracy, queue_size, operator_availability, etc.
        """
        alerts = []
        
        # Check kill switch
        if self.kill_switch.check_status():
            alerts.append(SafetyAlert(
                level=SafetyLevel.EMERGENCY_STOP,
                alert_type="kill_switch",
                message="System stopped by kill switch",
                timestamp=current_time,
                recommended_action="Investigate trigger reason before restart",
                auto_triggered=True
            ))
            return alerts  # Don't run other checks if stopped
        
        # Check for biases
        if 'sampled_features' in system_state and 'population_features' in system_state:
            bias = self.bias_detector.detect_selection_bias(
                system_state['sampled_features'],
                system_state['population_features']
            )
            if bias:
                alerts.append(SafetyAlert(
                    level=SafetyLevel.WARNING,
                    alert_type="selection_bias",
                    message=bias[2],
                    timestamp=current_time,
                    recommended_action="Review sampling strategy"
                ))
        
        # Check for bottlenecks
        if all(k in system_state for k in ['queue_size', 'avg_wait_time', 'operator_availability']):
            bottleneck = self.bottleneck_detector.check_bottleneck(
                system_state['queue_size'],
                system_state['avg_wait_time'],
                system_state['operator_availability']
            )
            if bottleneck:
                alerts.append(SafetyAlert(
                    level=SafetyLevel.WARNING if bottleneck['severity'] < 3 else SafetyLevel.CRITICAL,
                    alert_type="bottleneck",
                    message=f"Human bottleneck detected: {', '.join(bottleneck['signals'])}",
                    timestamp=current_time,
                    recommended_action=bottleneck['recommendation']
                ))
        
        # Check runaway retraining
        if 'accuracy' in system_state:
            is_safe, reason = self.runaway_detector.check_retrain_safety(
                current_time,
                system_state['accuracy']
            )
            if not is_safe:
                alerts.append(SafetyAlert(
                    level=SafetyLevel.CRITICAL,
                    alert_type="runaway_retraining",
                    message=f"Unsafe retraining detected: {reason}",
                    timestamp=current_time,
                    recommended_action="Pause retraining and investigate"
                ))
                # Auto-trigger kill switch for runaway retraining
                self.kill_switch.activate("Runaway retraining detected", current_time)
        
        # Store alerts
        self.safety_alerts.extend(alerts)
        
        # Audit log
        self.audit_log.append({
            'timestamp': current_time,
            'checks_run': ['bias', 'bottleneck', 'runaway'],
            'alerts_generated': len(alerts),
            'system_state': system_state
        })
        
        return alerts
    
    def get_safety_summary(self) -> Dict:
        """Get comprehensive safety summary"""
        return {
            'kill_switch_active': self.kill_switch.is_active,
            'total_alerts': len(self.safety_alerts),
            'critical_alerts': sum(1 for a in self.safety_alerts if a.level == SafetyLevel.CRITICAL),
            'biases_detected': len(self.bias_detector.detected_biases),
            'bottleneck_events': len(self.bottleneck_detector.bottleneck_events),
            'audit_log_entries': len(self.audit_log)
        }


class EthicalGuardrails:
    """
    Ethical guidelines and enforcement for HITL systems
    
    Why this matters: Automation must respect human dignity and fairness
    """
    
    @staticmethod
    def check_workload_fairness(operator_workloads: Dict[str, int]) -> bool:
        """Ensure workload is distributed fairly"""
        if not operator_workloads:
            return True
        
        workloads = list(operator_workloads.values())
        max_workload = max(workloads)
        min_workload = min(workloads)
        
        # Flag if imbalance > 50%
        return (max_workload - min_workload) / max_workload < 0.5
    
    @staticmethod
    def check_human_override_preserved() -> bool:
        """Ensure humans can always override automation"""
        # In real system, check that override mechanisms are functional
        return True
    
    @staticmethod
    def check_transparency(system_decisions: List[Dict]) -> float:
        """
        Check if system decisions are explainable
        
        Returns: transparency score 0-1
        """
        if not system_decisions:
            return 1.0
        
        # Check if decisions have explanations
        explained = sum(1 for d in system_decisions if 'explanation' in d)
        return explained / len(system_decisions)
    
    @staticmethod
    def get_accountability_boundaries() -> Dict[str, str]:
        """
        Define clear accountability boundaries
        
        Critical: Must be clear who is responsible for what
        """
        return {
            'model_predictions': 'ML System',
            'confidence_thresholds': 'System Administrator',
            'final_decisions_high_risk': 'Human Operator (Required)',
            'final_decisions_low_risk': 'ML System (with human oversight)',
            'retraining_approval': 'ML Engineer',
            'safety_incidents': 'Safety Officer',
            'bias_mitigation': 'Ethics Committee'
        }
