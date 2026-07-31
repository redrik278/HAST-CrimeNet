import numpy as np
import pandas as pd

from hast_crimenet.data.features import build_supervised_table


def test_lags_do_not_use_current_or_future_count():
    months = pd.date_range("2020-01-01", periods=10, freq="MS")
    frame = pd.DataFrame(
        {
            "source": "A",
            "administrative_unit": "U",
            "month": months,
            "crime_category": "Murder",
            "count": np.arange(10, dtype=float),
            "observed": 1,
        }
    )
    samples = build_supervised_table(frame, sequence_length=3, rolling_windows=(3,))
    row = samples.loc[samples["month"] == pd.Timestamp("2020-06-01")].iloc[0]
    assert row["count_lag_1"] == 4
    assert row["count_lag_2"] == 3
    assert row["count_lag_3"] == 2
    assert row["target_count"] == 6
    assert row["count_roll_mean_3"] == 3
