"""Load editable assumptions and historical data, and define the valuation cases."""
from __future__ import annotations

import copy
import csv
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("bear", "base", "bull")
VALUATION_DATE = date(2026, 10, 1)
QUARTERS = ["3Q26", "4Q26", "1Q27", "2Q27", "3Q27", "4Q27", "1Q28", "2Q28", "3Q28", "4Q28"]


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass
class Inputs:
    """One complete, self-contained set of model inputs.

    ``a[id][scenario]`` holds the assumption register, ``t[key]`` the ten
    quarterly timing weights and ``h[row]`` the 2Q26 historical values keyed by
    the row number of the Hist sheet in the Excel model.
    """

    a: dict
    t: dict
    h: dict
    hist: dict
    market: list
    debt: list
    options: dict = field(default_factory=dict)

    def v(self, key: str, scenario: str) -> float:
        return self.a[key][scenario]

    def copy(self) -> "Inputs":
        return copy.deepcopy(self)

    def set(self, key: str, value, scenario: str | None = None) -> None:
        for name in (scenario,) if scenario else SCENARIOS:
            self.a[key][name] = value


def load_original(root: Path = ROOT) -> Inputs:
    """Inputs exactly as they stood in the original 1 October 2026 workbook."""
    register = {
        row["id"]: {s: float(row[s]) for s in SCENARIOS}
        for row in read_csv(root / "assumptions" / "scenarios.csv")
    }
    timing = {}
    for row in read_csv(root / "assumptions" / "timing.csv"):
        timing[row["key"]] = [float(row[c] or 0) for c in row if c.endswith("E")]
    history = {int(r["row"]): r for r in read_csv(root / "data" / "historical_quarterly.csv")}
    h = {row: float(rec["2Q26"]) for row, rec in history.items()}
    market = read_csv(root / "data" / "portfolio_by_market.csv")
    buckets = load_yaml(root / "assumptions" / "original_debt_buckets.yaml")["buckets"]
    options = {
        "label": "original",
        "debt_method": "buckets",
        "tv_mid_year": False,
        "nav_gna": False,
        "nav_noncore": False,
        "claims": False,
    }
    return Inputs(register, timing, h, history, market, buckets, options)


def load_tranches(root: Path = ROOT) -> list[dict]:
    """Senior notes with years to maturity measured from the valuation date."""
    return [
        {
            "label": row["label"],
            "face": float(row["face_mm"]),
            "coupon": float(row["coupon"]),
            "years": (date.fromisoformat(row["maturity"]) - VALUATION_DATE).days / 365.25,
        }
        for row in read_csv(root / "data" / "debt_tranches.csv")
    ]


def apply_revisions(base: Inputs, root: Path = ROOT, only: str | None = None) -> Inputs:
    """Apply the audit corrections, all of them or a single named one."""
    spec = load_yaml(root / "assumptions" / "audit_adjustments.yaml")
    revised = base.copy()
    for item in spec["adjustments"]:
        if only and item["key"] != only:
            continue
        for option, value in item.get("options", {}).items():
            revised.options[option] = value
        for key, value in item.get("assumptions", {}).items():
            revised.set(key, value)
    revised.options["label"] = only or "revised"
    revised.options.update(spec["parameters"])
    if revised.options["debt_method"] == "tranches":
        revised.debt = load_tranches(root)
    return revised


def apply_update(revised: Inputs, root: Path = ROOT) -> Inputs:
    """Roll the revised case to information published after the valuation date."""
    spec = load_yaml(root / "assumptions" / "post_valuation_update.yaml")
    updated = revised.copy()
    for key, value in spec["assumptions"].items():
        if isinstance(value, dict):
            for scenario, scenario_value in value.items():
                updated.set(key, scenario_value, scenario)
        else:
            updated.set(key, value)
    updated.options.update(spec.get("options", {}))
    updated.options["label"] = "update"
    return updated


def revision_keys(root: Path = ROOT) -> list[tuple[str, str]]:
    spec = load_yaml(root / "assumptions" / "audit_adjustments.yaml")
    return [(item["key"], item["title"]) for item in spec["adjustments"]]
