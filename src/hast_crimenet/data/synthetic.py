from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_monthly_panel(
    seed: int = 13,
    start: str = "2018-01-01",
    periods: int = 48,
) -> pd.DataFrame:
    """Generate a realistic synthetic panel for software smoke tests only."""
    rng = np.random.default_rng(seed)
    months = pd.date_range(start, periods=periods, freq="MS")
    categories = ["Murder", "Rape", "Robbery", "Kidnap"]
    source_units = {
        "CrimeDataBD": ["Dhaka", "Chattogram", "Rajshahi", "Khulna", "Sylhet"],
        "DMP-CR": ["Dhaka Metropolitan"],
    }
    category_rate = {"Murder": 11.0, "Rape": 8.0, "Robbery": 18.0, "Kidnap": 5.0}
    records: list[dict[str, object]] = []

    for source, units in source_units.items():
        source_scale = 1.0 if source == "CrimeDataBD" else 2.6
        for unit_index, unit in enumerate(units):
            population = 1_000_000 + unit_index * 250_000 + rng.normal(0, 30_000)
            household = population / rng.uniform(3.8, 4.8)
            for category in categories:
                latent = category_rate[category] * source_scale * (1 + 0.10 * unit_index)
                previous = max(0.0, latent)
                for index, month in enumerate(months):
                    season = 1 + 0.18 * np.sin(2 * np.pi * (month.month - 1) / 12)
                    trend = 1 + 0.003 * index
                    autoregressive = 0.30 * previous + 0.70 * latent * season * trend
                    dispersion = 3.0
                    probability = dispersion / (dispersion + max(autoregressive, 0.1))
                    count = int(rng.negative_binomial(dispersion, probability))
                    observed = 0 if rng.random() < (0.025 if source == "CrimeDataBD" else 0.01) else 1
                    reported_count = float(count) if observed else np.nan
                    avg_temp = 25 + 5 * np.sin(2 * np.pi * (month.month - 4) / 12) + rng.normal(0, 1)
                    humidity = 70 + 10 * np.sin(2 * np.pi * (month.month - 5) / 12) + rng.normal(0, 3)
                    precip = max(0, 150 + 120 * np.sin(2 * np.pi * (month.month - 5) / 12) + rng.normal(0, 40))
                    records.append(
                        {
                            "source": source,
                            "administrative_unit": unit,
                            "month": month,
                            "crime_category": category,
                            "count": reported_count,
                            "observed": observed,
                            "total_population": population if source == "CrimeDataBD" else np.nan,
                            "household": household if source == "CrimeDataBD" else np.nan,
                            "population_per_household": population / household if source == "CrimeDataBD" else np.nan,
                            "avg_temp": avg_temp if source == "CrimeDataBD" else np.nan,
                            "humidity": humidity if source == "CrimeDataBD" else np.nan,
                            "precip": precip if source == "CrimeDataBD" else np.nan,
                            "visibility": max(1, 9 - precip / 100 + rng.normal(0, 0.5)) if source == "CrimeDataBD" else np.nan,
                        }
                    )
                    previous = count
    return pd.DataFrame.from_records(records)
