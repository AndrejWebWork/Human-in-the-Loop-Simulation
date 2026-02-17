"""
Example Usage Scenarios for HITL Simulation Engine
Demonstrates various use cases and configurations
"""
import numpy as np
from hitl_simulator import HITLSimulationEngine, SimulationConfig
from hitl_engine import HumanOperator, OperatorSkillLevel, Prediction
from active_learning import ActiveLearningOrchestrator
from metrics import MetricsCalculator


def example_1_basic_simulation():
    """
    Example 1: Basic HITL simulation with default settings
    
    Use case: Quick validation of HITL system design
    """
    print("=" * 70)
    print("EXAMPLE 1: Basic HITL Simulation")
    print("=" * 70)
    
    config = SimulationConfig(
        n_operators=3,
        n_samples=200,
        initial_model_accuracy=0.80
    )
    
    engine = HITLSimulationEngine(config)
    metrics = engine.run_simulation(verbose=True)
    
    print(f"\n[OK] Final Accuracy: {metrics.accuracy_improvement + config.initial_model_accuracy:.2%}")
    print(f"[OK] Labels Collected: {metrics.labels_collected}")
    print(f"[OK] Cost per Label: ${metrics.cost_per_label:.2f}")


def example_2_active_learning_comparison():
    """
    Example 2: Compare different active learning strategies
    
    Use case: Determine which sampling strategy works best for your data
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 2: Active Learning Strategy Comparison")
    print("=" * 70)
    
    strategies_to_test = [
        ("With Active Learning", True),
        ("Without Active Learning", False)
    ]
    
    results = {}
    
    for name, enable_al in strategies_to_test:
        print(f"\n[TEST] Testing: {name}")
        
        config = SimulationConfig(
            n_operators=3,
            n_samples=300,
            initial_model_accuracy=0.75,
            enable_active_learning=enable_al
        )
        
        engine = HITLSimulationEngine(config)
        metrics = engine.run_simulation(verbose=False)
        
        results[name] = {
            'accuracy_improvement': metrics.accuracy_improvement,
            'label_efficiency': metrics.label_efficiency,
            'labels_collected': metrics.labels_collected
        }
        
        print(f"   Accuracy Improvement: {metrics.accuracy_improvement:+.2%}")
        print(f"   Label Efficiency: {metrics.label_efficiency:.6f}")
    
    print("\n[COMPARE] COMPARISON:")
    for name, result in results.items():
        print(f"\n{name}:")
        print(f"  Accuracy Gain: {result['accuracy_improvement']:+.2%}")
        print(f"  Efficiency: {result['label_efficiency']:.6f} acc/label")
        print(f"  Labels Used: {result['labels_collected']}")


def example_3_operator_skill_impact():
    """
    Example 3: Analyze impact of operator skill levels
    
    Use case: Determine ROI of hiring expert vs novice annotators
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 3: Operator Skill Level Impact")
    print("=" * 70)
    
    from hitl_engine import HumanOperator, OperatorSkillLevel
    
    skill_configs = [
        ("Expert Team", OperatorSkillLevel.EXPERT, 0.95),
        ("Mixed Team", OperatorSkillLevel.INTERMEDIATE, 0.85),
        ("Novice Team", OperatorSkillLevel.NOVICE, 0.75)
    ]
    
    for name, skill, base_acc in skill_configs:
        print(f"\n[TEAM] Testing: {name}")
        
        # Create custom operators
        config = SimulationConfig(
            n_operators=3,
            n_samples=200,
            initial_model_accuracy=0.75
        )
        
        engine = HITLSimulationEngine(config)
        
        # Override operators with specific skill level
        engine.operators = [
            HumanOperator(
                operator_id=f"operator_{i}",
                skill_level=skill,
                base_accuracy=base_acc
            )
            for i in range(3)
        ]
        
        metrics = engine.run_simulation(verbose=False)
        
        print(f"   Accuracy Improvement: {metrics.accuracy_improvement:+.2%}")
        print(f"   Operator Agreement: {metrics.operator_agreement_rate:.2%}")
        print(f"   Label Noise: {metrics.label_noise_estimate:.2%}")


def example_4_threshold_optimization():
    """
    Example 4: Find optimal confidence thresholds
    
    Use case: Balance automation vs human review
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 4: Confidence Threshold Optimization")
    print("=" * 70)
    
    from hitl_engine import ConfidenceRouter
    
    threshold_configs = [
        ("Conservative", 0.98, 0.85),
        ("Balanced", 0.95, 0.70),
        ("Aggressive", 0.90, 0.60)
    ]
    
    for name, auto_accept, review in threshold_configs:
        print(f"\n[THRESHOLD] Testing: {name} (auto={auto_accept}, review={review})")
        
        config = SimulationConfig(
            n_operators=3,
            n_samples=200,
            initial_model_accuracy=0.80
        )
        
        engine = HITLSimulationEngine(config)
        engine.router = ConfidenceRouter(
            auto_accept_threshold=auto_accept,
            review_threshold=review
        )
        
        metrics = engine.run_simulation(verbose=False)
        
        print(f"   Auto-Accept Rate: {metrics.auto_accept_rate:.2%}")
        print(f"   Human Hours: {metrics.human_hours_spent:.2f}h")
        print(f"   Accuracy: {config.initial_model_accuracy + metrics.accuracy_improvement:.2%}")
        print(f"   Queue Wait Time: {metrics.avg_queue_wait_time:.1f}s")


def example_5_safety_validation():
    """
    Example 5: Validate safety controls
    
    Use case: Ensure safety mechanisms work correctly
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 5: Safety Controls Validation")
    print("=" * 70)
    
    config = SimulationConfig(
        n_operators=3,
        n_samples=300,
        initial_model_accuracy=0.75,
        enable_safety_checks=True
    )
    
    engine = HITLSimulationEngine(config)
    metrics = engine.run_simulation(verbose=False)
    
    safety_summary = engine.safety_controller.get_safety_summary()
    
    print("\n[SAFETY] SAFETY REPORT:")
    print(f"   Kill Switch Active: {safety_summary['kill_switch_active']}")
    print(f"   Total Alerts: {safety_summary['total_alerts']}")
    print(f"   Critical Alerts: {safety_summary['critical_alerts']}")
    print(f"   Biases Detected: {safety_summary['biases_detected']}")
    print(f"   Bottleneck Events: {safety_summary['bottleneck_events']}")
    
    print("\n[FEEDBACK] FEEDBACK PIPELINE:")
    pipeline_stats = engine.feedback_pipeline.get_pipeline_stats()
    print(f"   Retrains Completed: {pipeline_stats['retrains_completed']}")
    print(f"   Retrains Rejected: {pipeline_stats['retrains_rejected']}")
    print(f"   Rejection Reasons: {pipeline_stats['rejection_reasons']}")


def example_6_cost_analysis():
    """
    Example 6: Cost-benefit analysis of HITL system
    
    Use case: Business case for HITL investment
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 6: Cost-Benefit Analysis")
    print("=" * 70)
    
    config = SimulationConfig(
        n_operators=5,
        n_samples=1000,
        initial_model_accuracy=0.70
    )
    
    engine = HITLSimulationEngine(config)
    metrics = engine.run_simulation(verbose=False)
    
    # Calculate ROI
    total_cost = metrics.human_hours_spent * 30  # $30/hour
    accuracy_gain = metrics.accuracy_improvement
    
    # Assume 1% accuracy = $10,000 business value (example)
    business_value = accuracy_gain * 100 * 10000
    roi = (business_value - total_cost) / total_cost * 100
    
    print("\n[COST] COST-BENEFIT ANALYSIS:")
    print(f"   Total Human Cost: ${total_cost:.2f}")
    print(f"   Human Hours: {metrics.human_hours_spent:.2f}h")
    print(f"   Labels Collected: {metrics.labels_collected}")
    print(f"   Cost per Label: ${metrics.cost_per_label:.2f}")
    print(f"\n   Accuracy Improvement: {accuracy_gain:+.2%}")
    print(f"   Estimated Business Value: ${business_value:.2f}")
    print(f"   ROI: {roi:.1f}%")
    
    print(f"\n   Label Efficiency: {metrics.label_efficiency:.6f} acc/label")
    print(f"   Break-even Labels: {int(total_cost / metrics.cost_per_label)}")


def example_7_long_term_learning():
    """
    Example 7: Long-term learning curve analysis
    
    Use case: Understand if system continues improving or plateaus
    """
    print("\n" + "=" * 70)
    print("EXAMPLE 7: Long-Term Learning Analysis")
    print("=" * 70)
    
    config = SimulationConfig(
        n_operators=5,
        n_samples=1000,
        initial_model_accuracy=0.70
    )
    
    engine = HITLSimulationEngine(config)
    
    # Track checkpoints
    checkpoints = [100, 250, 500, 750, 1000]
    
    print("\n[LEARNING] LEARNING CURVE:")
    print(f"{'Samples':<10} {'Accuracy':<12} {'Labels':<10} {'Efficiency':<12}")
    print("-" * 50)
    
    for checkpoint in checkpoints:
        # Run partial simulation
        partial_config = SimulationConfig(
            n_operators=5,
            n_samples=checkpoint,
            initial_model_accuracy=0.70
        )
        partial_engine = HITLSimulationEngine(partial_config)
        partial_metrics = partial_engine.run_simulation(verbose=False)
        
        accuracy = partial_config.initial_model_accuracy + partial_metrics.accuracy_improvement
        
        print(f"{checkpoint:<10} {accuracy:<12.2%} {partial_metrics.labels_collected:<10} {partial_metrics.label_efficiency:<12.6f}")
    
    print("\n[INSIGHT] INSIGHT: Check if efficiency decreases over time (diminishing returns)")


def run_all_examples():
    """Run all example scenarios"""
    print("\n" + "=" * 70)
    print("HITL SIMULATION ENGINE - EXAMPLE SCENARIOS")
    print("=" * 70)
    print("\nThis script demonstrates various use cases for the HITL system.")
    print("Each example shows different aspects and configurations.\n")
    
    examples = [
        ("Basic Simulation", example_1_basic_simulation),
        ("Active Learning Comparison", example_2_active_learning_comparison),
        ("Operator Skill Impact", example_3_operator_skill_impact),
        ("Threshold Optimization", example_4_threshold_optimization),
        ("Safety Validation", example_5_safety_validation),
        ("Cost Analysis", example_6_cost_analysis),
        ("Long-Term Learning", example_7_long_term_learning)
    ]
    
    print("Available examples:")
    for i, (name, _) in enumerate(examples, 1):
        print(f"  {i}. {name}")
    
    print("\nRunning selected examples...\n")
    
    # Run first 3 examples by default (others are computationally intensive)
    example_1_basic_simulation()
    example_2_active_learning_comparison()
    example_3_operator_skill_impact()
    
    print("\n" + "=" * 70)
    print("[OK] EXAMPLES COMPLETE")
    print("=" * 70)
    print("\nTo run other examples, call them individually:")
    print("  - example_4_threshold_optimization()")
    print("  - example_5_safety_validation()")
    print("  - example_6_cost_analysis()")
    print("  - example_7_long_term_learning()")


if __name__ == "__main__":
    # Set random seed for reproducibility
    np.random.seed(42)
    
    run_all_examples()
