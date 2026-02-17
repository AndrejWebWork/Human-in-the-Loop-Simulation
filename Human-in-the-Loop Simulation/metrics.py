"""
Metrics & Evaluation Framework
Production-grade metrics that matter beyond simple accuracy
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import time
from hitl_engine import HumanFeedback, ReviewDecision, Priority


@dataclass
class HITLMetrics:
    """Comprehensive HITL system metrics"""
    
    # Model improvement metrics
    accuracy_improvement: float = 0.0
    precision_improvement: float = 0.0
    recall_improvement: float = 0.0
    confidence_calibration_error: float = 0.0
    
    # Efficiency metrics
    labels_collected: int = 0
    human_hours_spent: float = 0.0
    cost_per_label: float = 0.0
    label_efficiency: float = 0.0  # improvement per label
    
    # Queue metrics
    avg_queue_wait_time: float = 0.0
    max_backlog_size: int = 0
    sla_violation_rate: float = 0.0
    
    # Human performance metrics
    operator_agreement_rate: float = 0.0
    avg_operator_confidence: float = 0.0
    operator_fatigue_level: float = 0.0
    
    # Safety metrics
    auto_accept_rate: float = 0.0
    escalation_rate: float = 0.0
    label_noise_estimate: float = 0.0
    retraining_frequency: float = 0.0
    
    # Active learning metrics
    uncertainty_reduction: float = 0.0
    coverage_improvement: float = 0.0
    
    timestamp: float = field(default_factory=time.time)


class MetricsCalculator:
    """
    Calculates production-grade HITL metrics
    
    Why these metrics matter more than accuracy alone:
    - Accuracy doesn't capture human cost
    - Need to measure efficiency of learning
    - Safety metrics prevent catastrophic failures
    - Queue metrics ensure operational viability
    """
    
    def __init__(self):
        self.baseline_accuracy: Optional[float] = None
        self.baseline_precision: Optional[float] = None
        self.baseline_recall: Optional[float] = None
        
        self.metrics_history: List[HITLMetrics] = []
    
    def calculate_model_improvement(
        self,
        predictions: List[Tuple[int, int]],  # (predicted, true)
        confidences: List[float]
    ) -> Dict[str, float]:
        """
        Calculate model improvement metrics
        
        Returns: accuracy, precision, recall, calibration error
        """
        if not predictions:
            return {'accuracy': 0.0, 'precision': 0.0, 'recall': 0.0, 'calibration_error': 0.0}
        
        y_pred = np.array([p[0] for p in predictions])
        y_true = np.array([p[1] for p in predictions])
        
        # Accuracy
        accuracy = np.mean(y_pred == y_true)
        
        # Precision and recall (macro-averaged)
        classes = np.unique(y_true)
        precisions, recalls = [], []
        
        for cls in classes:
            tp = np.sum((y_pred == cls) & (y_true == cls))
            fp = np.sum((y_pred == cls) & (y_true != cls))
            fn = np.sum((y_pred != cls) & (y_true == cls))
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            
            precisions.append(precision)
            recalls.append(recall)
        
        avg_precision = np.mean(precisions)
        avg_recall = np.mean(recalls)
        
        # Calibration error (Expected Calibration Error)
        calibration_error = self._calculate_ece(y_pred, y_true, confidences)
        
        return {
            'accuracy': accuracy,
            'precision': avg_precision,
            'recall': avg_recall,
            'calibration_error': calibration_error
        }
    
    def _calculate_ece(
        self,
        y_pred: np.ndarray,
        y_true: np.ndarray,
        confidences: List[float],
        n_bins: int = 10
    ) -> float:
        """
        Calculate Expected Calibration Error
        
        Why this matters: Confidence should match actual accuracy
        """
        confidences = np.array(confidences)
        accuracies = (y_pred == y_true).astype(float)
        
        ece = 0.0
        bin_edges = np.linspace(0, 1, n_bins + 1)
        
        for i in range(n_bins):
            bin_mask = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
            if np.sum(bin_mask) > 0:
                bin_confidence = np.mean(confidences[bin_mask])
                bin_accuracy = np.mean(accuracies[bin_mask])
                bin_size = np.sum(bin_mask)
                
                ece += (bin_size / len(confidences)) * abs(bin_confidence - bin_accuracy)
        
        return ece
    
    def calculate_efficiency_metrics(
        self,
        feedbacks: List[HumanFeedback],
        accuracy_improvement: float
    ) -> Dict[str, float]:
        """
        Calculate label efficiency metrics
        
        Why this matters: Need to maximize learning per human hour
        """
        if not feedbacks:
            return {'labels_collected': 0, 'human_hours': 0.0, 'cost_per_label': 0.0, 'efficiency': 0.0}
        
        labels_collected = len(feedbacks)
        total_time = sum(f.response_time for f in feedbacks)
        human_hours = total_time / 3600.0
        
        # Assume $30/hour labor cost
        cost_per_label = (human_hours * 30.0) / labels_collected if labels_collected > 0 else 0.0
        
        # Label efficiency: accuracy improvement per label
        label_efficiency = accuracy_improvement / labels_collected if labels_collected > 0 else 0.0
        
        return {
            'labels_collected': labels_collected,
            'human_hours': human_hours,
            'cost_per_label': cost_per_label,
            'efficiency': label_efficiency
        }
    
    def calculate_queue_metrics(
        self,
        queue_stats: Dict,
        backlog_sizes: List[Dict[Priority, int]]
    ) -> Dict[str, float]:
        """Calculate queue performance metrics"""
        avg_wait_time = queue_stats.get('total_wait_time', 0.0) / max(1, queue_stats.get('items_processed', 1))
        
        max_backlog = 0
        if backlog_sizes:
            max_backlog = max(sum(b.values()) for b in backlog_sizes)
        
        sla_violations = queue_stats.get('sla_violations', 0)
        items_processed = queue_stats.get('items_processed', 1)
        sla_violation_rate = sla_violations / max(1, items_processed)
        
        return {
            'avg_wait_time': avg_wait_time,
            'max_backlog': max_backlog,
            'sla_violation_rate': sla_violation_rate
        }
    
    def calculate_human_performance_metrics(
        self,
        feedbacks: List[HumanFeedback],
        conflicts: int
    ) -> Dict[str, float]:
        """Calculate metrics about human operator performance"""
        if not feedbacks:
            return {'agreement_rate': 1.0, 'avg_confidence': 0.0, 'fatigue_level': 0.0}
        
        # Agreement rate (inverse of conflict rate)
        agreement_rate = 1.0 - (conflicts / len(feedbacks))
        
        # Average confidence
        avg_confidence = np.mean([f.confidence for f in feedbacks])
        
        # Fatigue estimation (response time trend)
        if len(feedbacks) >= 10:
            recent_times = [f.response_time for f in feedbacks[-10:]]
            earlier_times = [f.response_time for f in feedbacks[:10]]
            fatigue_level = (np.mean(recent_times) - np.mean(earlier_times)) / np.mean(earlier_times)
            fatigue_level = max(0.0, min(1.0, fatigue_level))
        else:
            fatigue_level = 0.0
        
        return {
            'agreement_rate': agreement_rate,
            'avg_confidence': avg_confidence,
            'fatigue_level': fatigue_level
        }
    
    def calculate_safety_metrics(
        self,
        routing_stats: Dict,
        noise_estimate: float,
        retrain_count: int,
        time_elapsed: float
    ) -> Dict[str, float]:
        """Calculate safety-critical metrics"""
        total_routed = sum(routing_stats.values())
        
        auto_accept_rate = routing_stats.get('auto_accepted', 0) / max(1, total_routed)
        escalation_rate = routing_stats.get('escalated', 0) / max(1, total_routed)
        
        # Retraining frequency (retrains per hour)
        retrain_frequency = retrain_count / max(1.0, time_elapsed / 3600.0)
        
        return {
            'auto_accept_rate': auto_accept_rate,
            'escalation_rate': escalation_rate,
            'noise_estimate': noise_estimate,
            'retrain_frequency': retrain_frequency
        }
    
    def compile_metrics(
        self,
        model_metrics: Dict,
        efficiency_metrics: Dict,
        queue_metrics: Dict,
        human_metrics: Dict,
        safety_metrics: Dict
    ) -> HITLMetrics:
        """Compile all metrics into single object"""
        
        # Calculate improvements from baseline
        accuracy_improvement = 0.0
        precision_improvement = 0.0
        recall_improvement = 0.0
        
        if self.baseline_accuracy is not None:
            accuracy_improvement = model_metrics['accuracy'] - self.baseline_accuracy
            precision_improvement = model_metrics['precision'] - self.baseline_precision
            recall_improvement = model_metrics['recall'] - self.baseline_recall
        else:
            # Set baseline
            self.baseline_accuracy = model_metrics['accuracy']
            self.baseline_precision = model_metrics['precision']
            self.baseline_recall = model_metrics['recall']
        
        metrics = HITLMetrics(
            accuracy_improvement=accuracy_improvement,
            precision_improvement=precision_improvement,
            recall_improvement=recall_improvement,
            confidence_calibration_error=model_metrics['calibration_error'],
            labels_collected=efficiency_metrics['labels_collected'],
            human_hours_spent=efficiency_metrics['human_hours'],
            cost_per_label=efficiency_metrics['cost_per_label'],
            label_efficiency=efficiency_metrics['efficiency'],
            avg_queue_wait_time=queue_metrics['avg_wait_time'],
            max_backlog_size=queue_metrics['max_backlog'],
            sla_violation_rate=queue_metrics['sla_violation_rate'],
            operator_agreement_rate=human_metrics['agreement_rate'],
            avg_operator_confidence=human_metrics['avg_confidence'],
            operator_fatigue_level=human_metrics['fatigue_level'],
            auto_accept_rate=safety_metrics['auto_accept_rate'],
            escalation_rate=safety_metrics['escalation_rate'],
            label_noise_estimate=safety_metrics['noise_estimate'],
            retraining_frequency=safety_metrics['retrain_frequency']
        )
        
        self.metrics_history.append(metrics)
        return metrics
    
    def generate_report(self, metrics: HITLMetrics) -> str:
        """
        Generate human-readable metrics report
        
        Why this format: Focuses on actionable insights, not just numbers
        """
        report = []
        report.append("=" * 60)
        report.append("HITL SYSTEM METRICS REPORT")
        report.append("=" * 60)
        
        report.append("\n[MODEL] MODEL IMPROVEMENT")
        report.append(f"  Accuracy Improvement:    {metrics.accuracy_improvement:+.2%}")
        report.append(f"  Precision Improvement:   {metrics.precision_improvement:+.2%}")
        report.append(f"  Recall Improvement:      {metrics.recall_improvement:+.2%}")
        report.append(f"  Calibration Error:       {metrics.confidence_calibration_error:.3f}")
        
        report.append("\n[EFFICIENCY] EFFICIENCY")
        report.append(f"  Labels Collected:        {metrics.labels_collected}")
        report.append(f"  Human Hours Spent:       {metrics.human_hours_spent:.2f}h")
        report.append(f"  Cost per Label:          ${metrics.cost_per_label:.2f}")
        report.append(f"  Label Efficiency:        {metrics.label_efficiency:.4f} acc/label")
        
        report.append("\n[QUEUE] QUEUE PERFORMANCE")
        report.append(f"  Avg Wait Time:           {metrics.avg_queue_wait_time:.1f}s")
        report.append(f"  Max Backlog Size:        {metrics.max_backlog_size}")
        report.append(f"  SLA Violation Rate:      {metrics.sla_violation_rate:.2%}")
        
        report.append("\n[HUMAN] HUMAN PERFORMANCE")
        report.append(f"  Operator Agreement:      {metrics.operator_agreement_rate:.2%}")
        report.append(f"  Avg Confidence:          {metrics.avg_operator_confidence:.2%}")
        report.append(f"  Fatigue Level:           {metrics.operator_fatigue_level:.2%}")
        
        report.append("\n[SAFETY] SAFETY METRICS")
        report.append(f"  Auto-Accept Rate:        {metrics.auto_accept_rate:.2%}")
        report.append(f"  Escalation Rate:         {metrics.escalation_rate:.2%}")
        report.append(f"  Label Noise Estimate:    {metrics.label_noise_estimate:.2%}")
        report.append(f"  Retraining Frequency:    {metrics.retraining_frequency:.2f}/hour")
        
        report.append("\n" + "=" * 60)
        
        # Add insights
        report.append("\n[INSIGHTS] KEY INSIGHTS")
        
        if metrics.label_efficiency > 0.001:
            report.append("  [+] Strong learning efficiency - labels driving improvement")
        elif metrics.labels_collected > 50:
            report.append("  [!] Low efficiency - may need better active learning")
        
        if metrics.operator_fatigue_level > 0.5:
            report.append("  [!] High operator fatigue - consider breaks or rotation")
        
        if metrics.sla_violation_rate > 0.1:
            report.append("  [!] High SLA violations - queue capacity issue")
        
        if metrics.label_noise_estimate > 0.3:
            report.append("  [!] High label noise - review operator training")
        
        if metrics.confidence_calibration_error < 0.1:
            report.append("  [+] Well-calibrated confidence - reliable uncertainty estimates")
        
        report.append("=" * 60)
        
        return "\n".join(report)
