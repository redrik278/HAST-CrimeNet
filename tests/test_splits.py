import pandas as pd
import pytest

from hast_crimenet.data.splits import apply_risk_labels, fit_risk_thresholds


def test_thresholds_reject_nontraining_rows():
    frame = pd.DataFrame(
        {
            "source": ["A", "A"],
            "crime_category": ["Murder", "Murder"],
            "target_count": [1, 9],
            "split": ["train", "test"],
        }
    )
    with pytest.raises(ValueError):
        fit_risk_thresholds(frame)


def test_risk_labels_use_fitted_thresholds():
    train = pd.DataFrame(
        {
            "source": ["A"] * 6,
            "crime_category": ["Murder"] * 6,
            "target_count": [1, 2, 3, 8, 9, 10],
            "split": ["train"] * 6,
        }
    )
    thresholds = fit_risk_thresholds(train)
    labelled = apply_risk_labels(train, thresholds)
    assert set(labelled["target_label"]) == {0, 1, 2}
