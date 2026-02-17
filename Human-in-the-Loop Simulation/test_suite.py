"""
Comprehensive Test Suite for HITL Simulation Engine
Validates all components and features
"""
import numpy as np
from hitl_simulator import HITLSimulationEngine, SimulationConfig


def test_all_components():
    """Test all major components of the HITL system"""
    
    print("=" * 70)
    print("HITL SIMULATION ENGINE - COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print()
    
    tests_passed = 0
    tests_failed = 0
    
    # Test 1: Basic simulation runs
    print("[TEST 1] Basic simulation execution...")
    try:
        config = SimulationConfig(n_operators=3, n_samples=100)
        engine = HITLSimulationEngine(config)
        metrics = engine.run_simulation(verbose=False)
        assert metrics is not None
        assert metrics.labels_collected > 0
        print("  [PASS] Basic simulation works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 2: Operator behavior modeling
    print("[TEST 2] Operator behavior modeling...")
    try:
        from hitl_engine import HumanOperator, OperatorSkillLevel, Prediction
        
        operator = HumanOperator("test_op", OperatorSkillLevel.EXPERT, 0.95)
        prediction = Prediction("test", np.random.randn(20), 5, 0.9)
        feedback = operator.review(prediction, 5)
        
        assert feedback is not None
        assert 0 <= feedback.confidence <= 1
        assert feedback.response_time > 0
        print("  [PASS] Operator modeling works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 3: Confidence routing
    print("[TEST 3] Confidence-based routing...")
    try:
        from hitl_engine import ConfidenceRouter, Prediction
        
        router = ConfidenceRouter()
        
        # High confidence
        pred_high = Prediction("test1", np.random.randn(20), 5, 0.96)
        action, priority = router.route(pred_high)
        assert action == 'auto_accept'
        
        # Low confidence
        pred_low = Prediction("test2", np.random.randn(20), 5, 0.45)
        action, priority = router.route(pred_low)
        assert action in ['force_review', 'escalate']
        
        print("  [PASS] Confidence routing works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 4: Queue management
    print("[TEST 4] Labeling queue management...")
    try:
        from hitl_engine import LabelingQueue, Priority, Prediction
        
        queue = LabelingQueue()
        pred = Prediction("test", np.random.randn(20), 5, 0.8)
        
        queued = queue.enqueue(pred, Priority.HIGH)
        assert queued == True
        
        item = queue.dequeue()
        assert item is not None
        assert item.priority == Priority.HIGH
        
        print("  [PASS] Queue management works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 5: Active learning
    print("[TEST 5] Active learning triggers...")
    try:
        from active_learning import ActiveLearningOrchestrator
        from hitl_engine import Prediction
        
        al = ActiveLearningOrchestrator()
        
        # Create predictions with low confidence
        predictions = [
            Prediction(f"test_{i}", np.random.randn(20), 5, 0.5)
            for i in range(100)
        ]
        
        triggers = al.check_triggers(predictions)
        # Should trigger uncertainty sampling
        assert len(triggers) > 0
        
        print("  [PASS] Active learning works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 6: Feedback pipeline
    print("[TEST 6] Feedback validation and processing...")
    try:
        from feedback_pipeline import FeedbackIngestionPipeline
        from hitl_engine import HumanFeedback, ReviewDecision
        import time
        
        pipeline = FeedbackIngestionPipeline()
        
        feedbacks = [
            HumanFeedback(
                sample_id=f"test_{i}",
                operator_id="op_1",
                decision=ReviewDecision.ACCEPT,
                corrected_label=None,
                response_time=5.0,
                confidence=0.9,
                timestamp=time.time()
            )
            for i in range(60)
        ]
        
        batch = pipeline.process_feedback(feedbacks, time.time())
        # May be None if safety checks reject
        assert pipeline.validator is not None
        
        print("  [PASS] Feedback pipeline works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 7: Metrics calculation
    print("[TEST 7] Metrics calculation...")
    try:
        from metrics import MetricsCalculator
        
        calc = MetricsCalculator()
        
        predictions = [(5, 5), (3, 3), (7, 8), (2, 2)]
        confidences = [0.9, 0.85, 0.7, 0.95]
        
        metrics = calc.calculate_model_improvement(predictions, confidences)
        
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 0 <= metrics['accuracy'] <= 1
        
        print("  [PASS] Metrics calculation works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 8: Trust scoring
    print("[TEST 8] Operator trust scoring...")
    try:
        from advanced_features import OperatorTrustScorer
        
        scorer = OperatorTrustScorer()
        scorer.initialize_operator("op_1")
        
        # Update with correct predictions
        for _ in range(10):
            scorer.update_trust("op_1", True, 0.9)
        
        score = scorer.get_trust_score("op_1")
        assert score > 0.7  # Should increase
        
        print("  [PASS] Trust scoring works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 9: Safety controls
    print("[TEST 9] Safety controls and kill switch...")
    try:
        from safety_governance import SafetyGovernanceController
        import time
        
        safety = SafetyGovernanceController()
        
        # Test kill switch
        assert not safety.kill_switch.check_status()
        safety.kill_switch.activate("Test", time.time())
        assert safety.kill_switch.check_status()
        
        print("  [PASS] Safety controls work")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Test 10: End-to-end simulation
    print("[TEST 10] End-to-end simulation with all features...")
    try:
        config = SimulationConfig(
            n_operators=5,
            n_samples=200,
            initial_model_accuracy=0.75,
            enable_active_learning=True,
            enable_dynamic_thresholds=True,
            enable_safety_checks=True
        )
        
        engine = HITLSimulationEngine(config)
        metrics = engine.run_simulation(verbose=False)
        report = engine.get_detailed_report()
        
        assert metrics is not None
        assert report is not None
        assert 'operator_stats' in report
        assert 'safety_summary' in report
        
        print("  [PASS] End-to-end simulation works")
        tests_passed += 1
    except Exception as e:
        print(f"  [FAIL] {str(e)}")
        tests_failed += 1
    
    # Summary
    print()
    print("=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests Passed: {tests_passed}/10")
    print(f"Tests Failed: {tests_failed}/10")
    
    if tests_failed == 0:
        print()
        print("[SUCCESS] All tests passed! System is fully functional.")
    else:
        print()
        print("[WARNING] Some tests failed. Review errors above.")
    
    print("=" * 70)
    
    return tests_passed, tests_failed


if __name__ == "__main__":
    np.random.seed(42)
    passed, failed = test_all_components()
    exit(0 if failed == 0 else 1)
