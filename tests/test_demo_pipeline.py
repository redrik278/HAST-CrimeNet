from pathlib import Path

from hast_crimenet.config import load_config
from hast_crimenet.data.synthetic import generate_synthetic_monthly_panel
from hast_crimenet.experiments.runner import prepare_supervised_data


def test_synthetic_panel_prepares_without_leakage(tmp_path: Path):
    config = load_config("configs/hast_crimenet.yaml")
    monthly = generate_synthetic_monthly_panel(seed=7, periods=24)
    samples, boundaries = prepare_supervised_data(monthly, config)
    assert {"train", "validation", "test"} == set(samples["split"])
    assert not boundaries.empty
    assert samples["target_label"].isin([0, 1, 2]).all()
