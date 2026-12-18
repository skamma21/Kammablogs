"""Biotech funding conditions against ARE operating performance (annual data)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .inputs import ROOT, read_csv

OUTCOMES = {
    "occupancy_change": "Change in year-end occupancy (pp)",
    "cash_noi_growth": "Cash same-property NOI growth (%)",
}


def load(root: Path = ROOT) -> dict[str, dict[int, float]]:
    rows = read_csv(root / "data" / "funding_fundamentals.csv")

    def column(name: str) -> dict[int, float]:
        return {int(r["year"]): float(r[name]) for r in rows if r[name] != ""}

    occupancy = column("are_year_end_occupancy_pct")
    rd = column("us_rd_investment_bn")
    return {
        "ipos": column("life_science_ipos"),
        "rd_growth": {y: (rd[y] / rd[y - 1] - 1) * 100 for y in rd if y - 1 in rd},
        "occupancy": occupancy,
        "occupancy_change": {y: occupancy[y] - occupancy[y - 1]
                             for y in occupancy if y - 1 in occupancy},
        "cash_noi_growth": column("are_same_property_noi_growth_cash_pct"),
    }


def _ranks(values: np.ndarray) -> np.ndarray:
    order = values.argsort()
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values))
    for value in np.unique(values):
        ranks[values == value] = ranks[values == value].mean()
    return ranks


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def bootstrap_interval(x: np.ndarray, y: np.ndarray, draws: int = 5000, seed: int = 7):
    """95% percentile interval. Resampling years ignores serial dependence."""
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(draws):
        pick = rng.integers(0, len(x), len(x))
        if np.ptp(x[pick]) and np.ptp(y[pick]):
            results.append(_correlation(x[pick], y[pick]))
    return float(np.percentile(results, 2.5)), float(np.percentile(results, 97.5))


def correlations(root: Path = ROOT, lags=(0, 1, 2), minimum: int = 8) -> list[dict]:
    series = load(root)
    rows = []
    for driver in ("ipos", "rd_growth"):
        for outcome in OUTCOMES:
            for lag in lags:
                years = sorted(y for y in series[outcome] if y - lag in series[driver])
                if len(years) < minimum:
                    continue
                x = np.array([series[driver][y - lag] for y in years])
                y = np.array([series[outcome][year] for year in years])
                low, high = bootstrap_interval(x, y)
                rows.append({
                    "driver": driver, "outcome": outcome, "lag_years": lag, "n": len(years),
                    "first_year": years[0], "last_year": years[-1],
                    "pearson": _correlation(x, y),
                    "spearman": _correlation(_ranks(x), _ranks(y)),
                    "ci_low": low, "ci_high": high,
                    "pearson_ex_2025": _correlation(x[:-1], y[:-1]),
                })
    return rows
