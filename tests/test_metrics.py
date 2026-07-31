import numpy as np

from hast_crimenet.evaluation.metrics import compute_metrics


def test_metrics_are_finite_for_three_classes():
    labels = np.array([0, 1, 2, 0, 1, 2])
    probabilities = np.array(
        [
            [.8, .1, .1],
            [.2, .7, .1],
            [.1, .2, .7],
            [.6, .3, .1],
            [.2, .5, .3],
            [.1, .3, .6],
        ]
    )
    metrics = compute_metrics(labels, probabilities)
    assert 0 <= metrics["macro_f1"] <= 1
    assert 0 <= metrics["ece"] <= 1
    assert np.isfinite(metrics["nll"])
