import matplotlib
matplotlib.use("Agg")
import numpy as np

from src.evaluation import EvaluationVisualizer, RiskPredictionEvaluator


def test_risk_prediction_evaluator_metrics():
    y_true = np.array([0, 1, 2, 3, 2, 1, 0, 3])
    y_pred = np.array([0, 1, 2, 2, 2, 1, 0, 3])
    evaluator = RiskPredictionEvaluator()
    res = evaluator.evaluate(y_true, y_pred)
    assert 0.0 <= res["accuracy"] <= 1.0
    assert res["elevated_precision"] == 1.0
    assert res["elevated_recall"] == 1.0
    assert res["confusion_matrix"].shape == (4, 4)


def test_evaluation_visualizer_confusion_matrix_saves_png(tmp_path):
    out = tmp_path / "cm.png"
    cm = np.eye(4, dtype=int)
    EvaluationVisualizer().plot_confusion_matrix(cm, save_path=str(out))
    assert out.exists() and out.stat().st_size > 0


def test_evaluator_handles_subset_classes_and_rejects_empty_inputs():
    import pytest

    evaluator = RiskPredictionEvaluator()
    # Subset with only classes 0 and 2 should not fail classification_report
    res = evaluator.evaluate(np.array([0, 2, 0, 2]), np.array([0, 2, 2, 2]))
    assert res["confusion_matrix"].shape == (4, 4)

    with pytest.raises(ValueError, match="non-empty"):
        evaluator.evaluate(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="equal length"):
        evaluator.evaluate(np.array([0, 1]), np.array([0]))
