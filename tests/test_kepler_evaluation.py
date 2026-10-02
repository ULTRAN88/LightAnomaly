import numpy as np
import pandas as pd

from evaluate_kepler_algorithms import (
    build_binary_labels,
    evaluate_score_vector,
    normalize_scores,
)


def test_normalize_scores_maps_bounds_and_constant_values():
    assert np.allclose(normalize_scores(np.array([2.0, 4.0, 6.0])), [0.0, 0.5, 1.0])
    assert np.allclose(normalize_scores(np.array([3.0, 3.0])), [0.0, 0.0])


def test_build_binary_labels_uses_explicit_membership():
    df = pd.DataFrame({"filepath": ["normal.npy", "planet.npy", "synthetic.npy"]})
    labels = build_binary_labels(df, {"planet.npy"}, {"synthetic.npy"})
    assert labels.tolist() == [0, 1, 1]


def test_evaluate_score_vector_returns_perfect_roc_and_confusion_metrics():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.01, 0.20, 0.80, 0.99])
    result = evaluate_score_vector(labels, scores, threshold_strategy="youden")

    assert result["roc_auc"] == 1.0
    assert result["average_precision"] == 1.0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["tn"] == 2
    assert result["tp"] == 2
