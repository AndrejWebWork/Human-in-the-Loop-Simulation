"""
Complete HITL Simulation Orchestrator
Integrates all components into production-ready system
"""
import numpy as np
from typing import List, Dict, Optional, Tuple
import time
from dataclasses import dataclass

from hitl_engine import (
    HumanOperator, OperatorSkillLevel, Prediction, 
    ConfidenceRouter, LabelingQueue, Priority, ReviewDecision
)
from active_learning import ActiveLearningOrchestrator, SamplingStrategy
from feedback_pipeline import FeedbackIngestionPipeline
from metrics import MetricsCalculator, HITLMetrics
from advanced_features import (
    PersonaLibrary, OperatorTrustScorer, DynamicThresholdController,
    FeedbackDriftDetector, MetaLearner, LongTermLearningTracker
)
from safety_governance import SafetyGovernanceController


@dataclass
class SimulationConfig:
    """Configuration for HITL simulation"""
    n_operators: int = 5
    n_samples: int = 1000
    initial_model_accuracy: float = 0.80
    enable_active_learning: bool = True
    enable_dynamic_thresholds: bool = True
    enable_safety_checks: bool = True
    simulation_speed: float = 1.0  # 1.0 = real-time, >1 = faster


class HITLSimulationEngine:
    """
    Complete Human-in-the-Loop Simulation Engine
    
    Orchestrates all components to simulate realistic HITL system behavior
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        
        # Core components
        self.router = ConfidenceRouter()
        self.queue = LabelingQueue()
        self.operators: List[HumanOperator] = []
        self.active_learning = ActiveLearningOrchestrator()
        self.feedback_pipeline = FeedbackIngestionPipeline()
        
        # Metrics and monitoring
        self.metrics_calculator = MetricsCalculator()
        
        # Advanced features
        self.trust_scorer = OperatorTrustScorer()
        self.threshold_controller = DynamicThresholdController()
        self.drift_detector = FeedbackDriftDetector()
        self.meta_learner = MetaLearner()
        self.learning_tracker = LongTermLearningTracker()
        
        # Safety
        self.safety_controller = SafetyGovernanceController()
        
        # State
        self.current_accuracy = config.initial_model_accuracy
        self.predictions_made: List[Prediction] = []
        self.all_feedbacks: List = []
        self.simulation_start_time = time.time()
        
        self._initialize_operators()
    
    def _initialize_operators(self):
        """Initialize diverse operator pool"""
        personas = PersonaLibrary.create_standard_personas()
        
        for i, persona in enumerate(personas[:self.config.n_operators]):
            operator = HumanOperator(
                operator_id=f"operator_{i}_{persona.name}",
                skill_level=persona.skill_level,
                base_accuracy=0.95 if persona.skill_level == OperatorSkillLevel.EXPERT else 0.85,
                base_response_time=5.0 * persona.speed_bias
            )
            self.operators.append(operator)
            self.trust_scorer.initialize_operator(operator.operator_id)
    
    def _generate_sample(self, sample_id: int) -> Tuple[Prediction, int]:
        """
        Generate synthetic sample with prediction
        
        Returns: (prediction, true_label)
        """
        # Generate features
        features = np.random.randn(20)
        
        # True label
        true_label = np.random.randint(0, 10)
        
        # Model prediction (with current accuracy)
        if np.random.random() < self.current_accuracy:
            predicted_label = true_label
            confidence = np.random.beta(8, 2)  # High confidence when correct
        else:
            predicted_label = np.random.randint(0, 10)
            confidence = np.random.beta(3, 5)  # Lower confidence when wrong
        
        # Calculate entropy (simplified)
        entropy = -confidence * np.log(confidence + 1e-10)
        
        # Ensemble disagreement (simplified)
        disagreement = np.random.beta(2, 8) if predicted_label == true_label else np.random.beta(5, 3)
        
        prediction = Prediction(
            sample_id=f"sample_{sample_id}",
            features=features,
            prediction=predicted_label,
            confidence=confidence,
            entropy=entropy,
            ensemble_disagreement=disagreement
        )
        
        return prediction, true_label
    
    def _select_operator(self) -> Optional[HumanOperator]:
        """Select available operator (weighted by trust score)"""
        available = [op for op in self.operators if op.is_available(time.time())]
        
        if not available:
            return None
        
        # Weight by trust score
        trust_scores = [self.trust_scorer.get_trust_score(op.operator_id) for op in available]
        probabilities = np.array(trust_scores) / sum(trust_scores)
        
        selected = np.random.choice(available, p=probabilities)
        return selected
    
    def run_simulation(self, verbose: bool = True) -> HITLMetrics:
        """
        Run complete HITL simulation
        
        Returns: Final metrics
        """
        if verbose:
            print("[>>] Starting HITL Simulation Engine")
            print(f"   Operators: {len(self.operators)}")
            print(f"   Samples: {self.config.n_samples}")
            print(f"   Initial Accuracy: {self.config.initial_model_accuracy:.2%}")
            print()
        
        predictions_with_labels = []
        confidences = []
        backlog_history = []
        
        for i in range(self.config.n_samples):
            current_time = time.time()
            
            # Safety check
            if self.safety_controller.kill_switch.check_status():
                if verbose:
                    print("[STOP] Simulation stopped by kill switch")
                break
            
            # Generate sample
            prediction, true_label = self._generate_sample(i)
            self.predictions_made.append(prediction)
            
            # Route prediction
            action, priority = self.router.route(prediction)
            
            # Handle based on routing decision
            if action == 'auto_accept':
                # Auto-accept (no human review)
                predictions_with_labels.append((prediction.prediction, true_label))
                confidences.append(prediction.confidence)
            else:
                # Queue for human review
                queued = self.queue.enqueue(prediction, priority)
                
                if queued:
                    # Process queue
                    queue_item = self.queue.dequeue()
                    if queue_item:
                        operator = self._select_operator()
                        if operator:
                            # Get human feedback
                            feedback = operator.review(queue_item.prediction, true_label)
                            self.all_feedbacks.append(feedback)
                            self.drift_detector.add_feedback(feedback)
                            
                            # Use corrected label if provided
                            final_label = feedback.corrected_label if feedback.corrected_label is not None else prediction.prediction
                            predictions_with_labels.append((final_label, true_label))
                            confidences.append(prediction.confidence)
                            
                            # Update trust score
                            was_correct = (final_label == true_label)
                            self.trust_scorer.update_trust(
                                operator.operator_id,
                                was_correct,
                                feedback.confidence
                            )
            
            # Active learning triggers (every 100 samples)
            if self.config.enable_active_learning and i > 0 and i % 100 == 0:
                triggers = self.active_learning.check_triggers(self.predictions_made[-100:])
                if triggers and verbose:
                    print(f"[AL] Active Learning Trigger: {triggers[0].strategy.value} (urgency: {triggers[0].urgency:.2f})")
            
            # Dynamic threshold adjustment (every 200 samples)
            if self.config.enable_dynamic_thresholds and i > 0 and i % 200 == 0:
                backlog = self.queue.get_backlog_size()
                total_backlog = sum(backlog.values())
                self.threshold_controller.adjust_thresholds(
                    self.current_accuracy,
                    total_backlog
                )
            
            # Drift detection (every 100 samples)
            if i > 0 and i % 100 == 0:
                drift_alert = self.drift_detector.detect_drift()
                if drift_alert and verbose:
                    print(f"[WARN] Drift detected: {list(drift_alert['signals'].keys())}")
            
            # Process feedback batch (every 50 samples)
            if i > 0 and i % 50 == 0 and len(self.all_feedbacks) >= 50:
                batch = self.feedback_pipeline.process_feedback(
                    self.all_feedbacks[-50:],
                    current_time
                )
                if batch:
                    # Simulate model improvement from retraining
                    improvement = len(batch.feedbacks) * 0.0001 * batch.quality_score
                    self.current_accuracy = min(0.99, self.current_accuracy + improvement)
                    
                    if verbose:
                        print(f"[RETRAIN] Accuracy {self.current_accuracy:.2%} (+{improvement:.4f})")
            
            # Safety checks (every 100 samples)
            if self.config.enable_safety_checks and i > 0 and i % 100 == 0:
                system_state = {
                    'accuracy': self.current_accuracy,
                    'queue_size': sum(self.queue.get_backlog_size().values()),
                    'avg_wait_time': self.queue.get_average_wait_time(),
                    'operator_availability': 0.8
                }
                alerts = self.safety_controller.run_safety_checks(system_state, current_time)
                if alerts and verbose:
                    for alert in alerts:
                        print(f"[SAFETY] Alert [{alert.level.value}]: {alert.message}")
            
            # Track backlog
            backlog_history.append(self.queue.get_backlog_size())
            
            # Progress indicator
            if verbose and i > 0 and i % 200 == 0:
                print(f"[PROGRESS] {i}/{self.config.n_samples} samples processed")
        
        # Calculate final metrics
        if verbose:
            print("\n[METRICS] Calculating final metrics...")
        
        model_metrics = self.metrics_calculator.calculate_model_improvement(
            predictions_with_labels,
            confidences
        )
        
        efficiency_metrics = self.metrics_calculator.calculate_efficiency_metrics(
            self.all_feedbacks,
            model_metrics['accuracy'] - self.config.initial_model_accuracy
        )
        
        queue_metrics = self.metrics_calculator.calculate_queue_metrics(
            self.queue.stats,
            backlog_history
        )
        
        conflicts = len(self.feedback_pipeline.conflict_resolver.detect_conflicts(self.all_feedbacks))
        human_metrics = self.metrics_calculator.calculate_human_performance_metrics(
            self.all_feedbacks,
            conflicts
        )
        
        safety_metrics = self.metrics_calculator.calculate_safety_metrics(
            self.router.routing_stats,
            self.feedback_pipeline.noise_estimator.estimate_noise(self.all_feedbacks, []),
            self.feedback_pipeline.retrain_controller.retrain_count,
            time.time() - self.simulation_start_time
        )
        
        final_metrics = self.metrics_calculator.compile_metrics(
            model_metrics,
            efficiency_metrics,
            queue_metrics,
            human_metrics,
            safety_metrics
        )
        
        if verbose:
            print("\n" + self.metrics_calculator.generate_report(final_metrics))
            print("\n[ADVANCED] Advanced Features Summary:")
            print(f"   Trust Scoring: {len(self.trust_scorer.trust_scores)} operators tracked")
            print(f"   Drift Alerts: {len(self.drift_detector.drift_alerts)}")
            print(f"   Safety Alerts: {len(self.safety_controller.safety_alerts)}")
            print(f"   Active Learning Triggers: {len(self.active_learning.trigger_history)}")
        
        return final_metrics
    
    def get_detailed_report(self) -> Dict:
        """Get comprehensive system report"""
        return {
            'metrics': self.metrics_calculator.metrics_history[-1] if self.metrics_calculator.metrics_history else None,
            'operator_stats': {
                op.operator_id: self.trust_scorer.get_operator_stats(op.operator_id)
                for op in self.operators
            },
            'active_learning_summary': self.active_learning.get_trigger_summary(),
            'feedback_pipeline_stats': self.feedback_pipeline.get_pipeline_stats(),
            'safety_summary': self.safety_controller.get_safety_summary(),
            'queue_stats': self.queue.stats,
            'routing_stats': self.router.routing_stats
        }


def run_demo_simulation():
    """Run demonstration of HITL simulation engine"""
    print("=" * 70)
    print("HUMAN-IN-THE-LOOP SIMULATION ENGINE - DEMONSTRATION")
    print("=" * 70)
    print()
    print("This simulation demonstrates a production-grade HITL system with:")
    print("  [+] Realistic operator behavior (fatigue, errors, inconsistency)")
    print("  [+] Confidence-based routing")
    print("  [+] Active learning triggers")
    print("  [+] Safe retraining with validation")
    print("  [+] Comprehensive metrics")
    print("  [+] Safety controls and bias detection")
    print()
    print("=" * 70)
    print()
    
    # Create configuration
    config = SimulationConfig(
        n_operators=5,
        n_samples=500,  # Reduced for demo
        initial_model_accuracy=0.75,
        enable_active_learning=True,
        enable_dynamic_thresholds=True,
        enable_safety_checks=True
    )
    
    # Run simulation
    engine = HITLSimulationEngine(config)
    final_metrics = engine.run_simulation(verbose=True)
    
    # Get detailed report
    print("\n" + "=" * 70)
    print("DETAILED SYSTEM REPORT")
    print("=" * 70)
    
    report = engine.get_detailed_report()
    
    print("\n[OPERATORS] OPERATOR PERFORMANCE:")
    for op_id, stats in report['operator_stats'].items():
        if stats:
            print(f"   {op_id}:")
            print(f"      Trust Score: {stats['trust_score']:.3f}")
            print(f"      Accuracy: {stats['accuracy']:.2%}")
            print(f"      Reviews: {stats['total_reviews']}")
    
    print("\n[AL] ACTIVE LEARNING:")
    for strategy, stats in report['active_learning_summary'].items():
        print(f"   {strategy}:")
        print(f"      Triggers: {stats['count']}")
        print(f"      Avg Urgency: {stats['avg_urgency']:.2f}")
        print(f"      Total Samples: {stats['total_samples']}")
    
    print("\n[FEEDBACK] FEEDBACK PIPELINE:")
    pipeline_stats = report['feedback_pipeline_stats']
    print(f"   Validation Acceptance Rate: {pipeline_stats['validation']['accepted'] / max(1, pipeline_stats['validation']['total_validated']):.2%}")
    print(f"   Conflicts Resolved: {pipeline_stats['conflicts_resolved']}")
    print(f"   Retrains Completed: {pipeline_stats['retrains_completed']}")
    print(f"   Retrains Rejected: {pipeline_stats['retrains_rejected']}")
    
    print("\n[SAFETY] SAFETY:")
    safety = report['safety_summary']
    print(f"   Kill Switch Active: {safety['kill_switch_active']}")
    print(f"   Total Alerts: {safety['total_alerts']}")
    print(f"   Critical Alerts: {safety['critical_alerts']}")
    print(f"   Biases Detected: {safety['biases_detected']}")
    
    print("\n" + "=" * 70)
    print("[OK] SIMULATION COMPLETE")
    print("=" * 70)
    
    return engine, final_metrics


if __name__ == "__main__":
    engine, metrics = run_demo_simulation()
