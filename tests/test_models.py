import numpy as np
import pandas as pd
import pytest

from src.models import AnomalySignalDetector, RiskClassifier


def test_risk_classifier_rejects_unfitted_and_unknown_type():
    clf = RiskClassifier(model_type="logistic")
    with pytest.raises(ValueError, match="not fitted"):
        clf.predict(pd.DataFrame({"a": [1.0]}))

    bad = RiskClassifier(model_type="nonexistent")
    with pytest.raises(ValueError, match="Unknown model type"):
        bad.fit(pd.DataFrame({"a": [0.0, 1.0]}), pd.Series([0, 1]))


def test_risk_classifier_fit_predict_and_importance():
    rng = np.random.default_rng(42)
    X = pd.DataFrame({
        "f1": np.concatenate([rng.normal(0, 0.2, 15), rng.normal(3, 0.2, 15)]),
        "f2": rng.normal(0, 1.0, 30),
    })
    y = pd.Series([0] * 15 + [1] * 15)

    clf = RiskClassifier(model_type="logistic").fit(X, y)
    preds = clf.predict(X)
    probs = clf.predict_proba(X)
    imp = clf.get_feature_importance()

    assert len(preds) == 30
    assert probs.shape == (30, 2)
    assert set(imp["feature"]) == {"f1", "f2"}


def test_anomaly_detector_probability_bounds():
    X = pd.DataFrame({"a": [0.0, 0.1, -0.1, 0.2, 5.0], "b": [0.0, 0.0, 0.1, -0.1, 5.0]})
    det = AnomalySignalDetector(contamination=0.2).fit(X)
    probs = det.get_anomaly_probability(X)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)


def test_temporal_cross_validator_validates_inputs_and_folds():
    from src.models import HybridRiskPredictor, TemporalCrossValidator

    with pytest.raises(ValueError, match="n_splits"):
        TemporalCrossValidator(n_splits=1)

    rng = np.random.default_rng(7)
    X = pd.DataFrame({
        "f1": rng.normal(0, 1, 30),
        "f2": rng.normal(0, 1, 30),
    })
    y = pd.Series(([0, 1] * 15))
    cv = TemporalCrossValidator(n_splits=3)
    base = HybridRiskPredictor(classifier_type="logistic", anomaly_contamination=0.15)

    with pytest.raises(ValueError, match="same length"):
        cv.validate(base, X, y.iloc[:10])

    metrics = cv.validate(base, X, y)
    assert set(metrics.keys()) == {"accuracy", "precision_macro", "recall_macro", "f1_macro"}
    assert all(len(v) == 3 for v in metrics.values())
    assert all(0.0 <= score <= 1.0 for vals in metrics.values() for score in vals)
