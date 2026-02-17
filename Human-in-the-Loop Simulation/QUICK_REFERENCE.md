# HITL Simulation Engine - Quick Reference

## 🚀 Quick Start

```bash
# Install (only NumPy needed)
pip install numpy

# Run demo
python hitl_simulator.py

# Run examples
python examples.py
```

## 📁 File Structure

```
hitl_engine.py              # Operators, Router, Queue
active_learning.py          # 5 sampling strategies
feedback_pipeline.py        # Validation & retraining
metrics.py                  # 20+ metrics
advanced_features.py        # Trust, drift, meta-learning
safety_governance.py        # Safety & ethics
hitl_simulator.py           # Main orchestrator
examples.py                 # 7 usage scenarios
```

## 🎯 Core Classes

### HumanOperator
```python
from hitl_engine import HumanOperator, OperatorSkillLevel

operator = HumanOperator(
    operator_id="op_1",
    skill_level=OperatorSkillLevel.EXPERT,
    base_accuracy=0.95,
    base_response_time=5.0
)

feedback = operator.review(prediction, true_label)
```

### ConfidenceRouter
```python
from hitl_engine import ConfidenceRouter

router = ConfidenceRouter(
    auto_accept_threshold=0.95,
    review_threshold=0.70
)

action, priority = router.route(prediction)
# action: 'auto_accept', 'queue', 'force_review', 'escalate'
```

### LabelingQueue
```python
from hitl_engine import LabelingQueue, Priority

queue = LabelingQueue(max_queue_size=1000)

queued = queue.enqueue(prediction, Priority.HIGH)
item = queue.dequeue()  # Get next item
backlog = queue.get_backlog_size()
```

### ActiveLearningOrchestrator
```python
from active_learning import ActiveLearningOrchestrator

al = ActiveLearningOrchestrator()

# Check for triggers
triggers = al.check_triggers(recent_predictions)

# Execute sampling
if triggers:
    samples = al.execute_sampling(predictions, triggers[0])
```

### FeedbackIngestionPipeline
```python
from feedback_pipeline import FeedbackIngestionPipeline

pipeline = FeedbackIngestionPipeline()

# Process feedback
batch = pipeline.process_feedback(feedbacks, current_time)

if batch:
    # Safe to retrain
    weights = pipeline.retrain_controller.get_confidence_weights(batch.feedbacks)
```

### MetricsCalculator
```python
from metrics import MetricsCalculator

calc = MetricsCalculator()

# Calculate metrics
model_metrics = calc.calculate_model_improvement(predictions, confidences)
efficiency_metrics = calc.calculate_efficiency_metrics(feedbacks, improvement)

# Compile and report
final_metrics = calc.compile_metrics(
    model_metrics, efficiency_metrics, 
    queue_metrics, human_metrics, safety_metrics
)

print(calc.generate_report(final_metrics))
```

## 🔧 Configuration

### SimulationConfig
```python
from hitl_simulator import SimulationConfig

config = SimulationConfig(
    n_operators=5,              # Number of operators
    n_samples=1000,             # Samples to process
    initial_model_accuracy=0.80, # Starting accuracy
    enable_active_learning=True,
    enable_dynamic_thresholds=True,
    enable_safety_checks=True
)
```

## 📊 Key Metrics

### Model Improvement
- `accuracy_improvement` - Change from baseline
- `precision_improvement` - Macro-averaged
- `recall_improvement` - Macro-averaged
- `confidence_calibration_error` - ECE metric

### Efficiency
- `labels_collected` - Total labels
- `human_hours_spent` - Time spent
- `cost_per_label` - Dollar cost
- `label_efficiency` - Accuracy gain per label

### Safety
- `auto_accept_rate` - % auto-accepted
- `escalation_rate` - % escalated
- `label_noise_estimate` - Noise level
- `retraining_frequency` - Retrains/hour

## 🛡️ Safety Controls

### Kill Switch
```python
from safety_governance import SafetyGovernanceController

safety = SafetyGovernanceController()

# Check status
if safety.kill_switch.check_status():
    # System stopped

# Activate
safety.kill_switch.activate("Reason", timestamp)

# Deactivate (requires authorization)
safety.kill_switch.deactivate("SAFETY_OVERRIDE_AUTHORIZED")
```

### Bias Detection
```python
# Automatic detection
alerts = safety.run_safety_checks(system_state, current_time)

for alert in alerts:
    print(f"{alert.level}: {alert.message}")
    print(f"Action: {alert.recommended_action}")
```

## 🎯 Active Learning Strategies

### Uncertainty Sampling
Fires when: >20% predictions have low confidence  
Selects: Lowest confidence samples

### Disagreement Sampling
Fires when: >15% predictions have high ensemble disagreement  
Selects: Highest disagreement samples

### Drift-Aware Sampling
Fires when: Distribution shift detected  
Selects: Samples from new regions

### Cost-Aware Sampling
Fires when: <30% budget remaining  
Selects: Highest information gain per cost

### Diversity Sampling
Fires when: Periodic diversity check  
Selects: Diverse samples (k-center)

## 🔍 Advanced Features

### Trust Scoring
```python
from advanced_features import OperatorTrustScorer

trust_scorer = OperatorTrustScorer()

# Update trust
trust_scorer.update_trust(operator_id, was_correct, confidence)

# Get score
score = trust_scorer.get_trust_score(operator_id)

# Identify issues
struggling = trust_scorer.identify_struggling_operators(threshold=0.4)
top_performers = trust_scorer.identify_top_performers(top_n=3)
```

### Dynamic Thresholds
```python
from advanced_features import DynamicThresholdController

controller = DynamicThresholdController()

# Adjust based on performance
controller.adjust_thresholds(
    current_accuracy=0.85,
    queue_backlog=50,
    target_accuracy=0.90,
    max_backlog=100
)

# Get current thresholds
auto_accept, review = controller.get_current_thresholds()
```

### Drift Detection
```python
from advanced_features import FeedbackDriftDetector

detector = FeedbackDriftDetector()

# Add feedback
detector.add_feedback(feedback)

# Check for drift
alert = detector.detect_drift()
if alert:
    print(f"Drift detected: {alert['signals']}")
    print(f"Severity: {alert['severity']}")
```

## 📈 Example Workflows

### Basic Simulation
```python
from hitl_simulator import HITLSimulationEngine, SimulationConfig

config = SimulationConfig(n_operators=3, n_samples=500)
engine = HITLSimulationEngine(config)
metrics = engine.run_simulation(verbose=True)
```

### Custom Operators
```python
from hitl_engine import HumanOperator, OperatorSkillLevel

engine = HITLSimulationEngine(config)
engine.operators = [
    HumanOperator("expert_1", OperatorSkillLevel.EXPERT, 0.98),
    HumanOperator("novice_1", OperatorSkillLevel.NOVICE, 0.75)
]
metrics = engine.run_simulation()
```

### Threshold Optimization
```python
from hitl_engine import ConfidenceRouter

for threshold in [0.90, 0.95, 0.98]:
    engine = HITLSimulationEngine(config)
    engine.router = ConfidenceRouter(auto_accept_threshold=threshold)
    metrics = engine.run_simulation(verbose=False)
    print(f"Threshold {threshold}: {metrics.auto_accept_rate:.2%} auto-accept")
```

## 🐛 Troubleshooting

### Issue: Kill switch activated
**Cause:** Runaway retraining detected  
**Solution:** Check retraining frequency and improvement thresholds

### Issue: Low label efficiency
**Cause:** Poor active learning strategy  
**Solution:** Enable active learning or adjust sampling strategies

### Issue: High SLA violations
**Cause:** Queue capacity insufficient  
**Solution:** Lower confidence thresholds or add operators

### Issue: High label noise
**Cause:** Operator quality issues  
**Solution:** Review operator training, check trust scores

## 📚 Further Reading

- `README.md` - Full documentation
- `EXECUTIVE_SUMMARY.py` - Architectural decisions
- `WORLD_CLASS_SUMMARY.md` - Complete feature overview
- `examples.py` - 7 usage scenarios

## 💡 Tips

1. **Start small** - Run with 200-500 samples first
2. **Enable all features** - See full system capabilities
3. **Check safety alerts** - Important for production readiness
4. **Monitor trust scores** - Identify operator issues early
5. **Analyze metrics** - Look beyond accuracy
6. **Experiment with thresholds** - Find optimal balance
7. **Use examples** - Learn from working code

## 🎯 Common Use Cases

### Pre-Production Testing
```python
config = SimulationConfig(
    n_samples=10000,
    initial_model_accuracy=0.75,
    enable_safety_checks=True
)
```

### Cost Estimation
```python
metrics = engine.run_simulation()
total_cost = metrics.human_hours_spent * 30  # $30/hour
print(f"Estimated cost: ${total_cost:.2f}")
```

### Threshold Tuning
```python
for auto_accept in [0.90, 0.95, 0.98]:
    engine.router.auto_accept_threshold = auto_accept
    metrics = engine.run_simulation(verbose=False)
    # Compare metrics
```

### Active Learning Research
```python
al_summary = engine.active_learning.get_trigger_summary()
for strategy, stats in al_summary.items():
    print(f"{strategy}: {stats['total_samples']} samples")
```

---

**Quick Links:**
- Demo: `python hitl_simulator.py`
- Examples: `python examples.py`
- Docs: `README.md`
- Summary: `WORLD_CLASS_SUMMARY.md`
