"""One-driver shocks, scenario attribution and two-way sensitivity grids."""
from __future__ import annotations

from .forecast import annual, quarterly
from .inputs import Inputs
from .valuation import dcf, nav, returns, shocked

# Assumption groups that differ between scenarios, used to attribute the range.
DRIVER_GROUPS = {
    "Lab occupancy and lease-up": (
        "L04", "L06", "L09", "L14", "L15", "L19", "L20", "L24", "L25", "L48", "W01", "W02",
        "D03", "D06"),
    "Rental rates": (
        "L03", "L05", "L07", "L10", "L16", "L21", "L26", "L27", "L02",
        "W03", "W04", "W05", "W06", "W07"),
    "Biotech financing and tenant credit": ("L28", "W12", "W13", "X22"),
    "Cap rates and asset sale values": ("W14", "X11", "X14", "X20", "W15", "G12"),
    "Development and capital spending": (
        "D01", "D04", "D09", "D11", "D12", "D13", "D14", "D15", "D16", "D18", "D29", "D30",
        "D31", "D32", "D33", "D34", "W08", "W21", "L08", "L11"),
    "Cost of capital and borrowing": ("G06", "G09", "G11", "G13", "B01", "B03"),
}

SHOCKS = (
    ("Market rents -10%", "rent", -0.10),
    ("Market rents +10%", "rent", 0.10),
    ("Construction cost overrun +15%", "construction", 0.15),
    ("Delivery delay of two quarters", "delay", 2),
    ("Borrowing cost +150bp", "borrowing", 0.015),
    ("Borrowing cost -100bp", "borrowing", -0.010),
    ("Asset sale proceeds -20%", "asset_sales", -0.20),
)


def _summary(inp: Inputs, s: str) -> dict:
    q = quarterly(inp, s)
    years = annual(inp, s, q)
    return {
        "dcf": dcf(inp, s, q, years)["per_share"],
        "nav": nav(inp, s, q)["per_share"],
        "target": returns(inp, s, q)["target_price"],
        "ffo_2027": years[2027]["ffops"],
        "occupancy_2027": years[2027]["occ"],
    }


def shock_table(inp: Inputs, s: str = "base") -> list[dict]:
    base = _summary(inp, s)
    rows = []
    for label, driver, amount in SHOCKS:
        result = _summary(shocked(inp, driver, amount), s)
        rows.append({"shock": label, **result,
                     **{f"d_{k}": result[k] - base[k] for k in base}})
    return rows


def scenario_attribution(inp: Inputs) -> list[dict]:
    """Effect of moving one assumption group at a time from base to bear or bull."""
    base = _summary(inp, "base")
    rows = []
    for group, keys in DRIVER_GROUPS.items():
        row = {"driver": group}
        for case in ("bear", "bull"):
            trial = inp.copy()
            for key in keys:
                trial.a[key]["base"] = trial.a[key][case]
            result = _summary(trial, "base")
            for metric in ("dcf", "nav", "ffo_2027"):
                row[f"{case}_{metric}"] = result[metric] - base[metric]
        rows.append(row)
    return rows


def _grid(name: str, row_label: str, rows, column_label: str, columns, value) -> dict:
    return {"name": name, "row_label": row_label, "rows": list(rows),
            "column_label": column_label, "columns": list(columns),
            "values": [[value(r, c) for c in columns] for r in rows]}


def sensitivity_grids(inp: Inputs) -> list[dict]:
    q = quarterly(inp, "base")
    years = annual(inp, "base", q)
    base = dcf(inp, "base", q, years)
    ret = returns(inp, "base", q)

    def with_values(changes: dict) -> Inputs:
        trial = inp.copy()
        for key, value in changes.items():
            trial.set(key, value, "base")
        return trial

    def occupancy_rent(occupancy, rent):
        trial = shocked(with_values({"W01": occupancy}), "rent", rent)
        return dcf(trial, "base")["per_share"]

    def occupancy_borrowing(occupancy, move):
        trial = shocked(with_values({"W01": occupancy}), "borrowing", move)
        return dcf(trial, "base")["per_share"]

    def cap_vacant(shift, vacant_value):
        return nav(with_values({"W15": vacant_value}), "base", cap_shift=shift)["per_share"]

    shifts = (-0.01, -0.005, 0.0, 0.005, 0.01)
    return [
        _grid("DCF value per share", "Unlevered cost of capital",
              [base["ku"] + d for d in shifts], "Terminal growth",
              (0.015, 0.02, 0.025, 0.03, 0.035),
              lambda k, g: dcf(inp, "base", q, years, ku=k, g=g)["per_share"]),
        _grid("DCF value per share", "Stabilised occupancy", (0.84, 0.88, 0.92, 0.94, 0.95),
              "Market rent change", (-0.10, -0.05, 0.0, 0.05, 0.10), occupancy_rent),
        _grid("DCF value per share", "Stabilised occupancy", (0.84, 0.88, 0.92, 0.94, 0.95),
              "Borrowing cost change", (-0.01, 0.0, 0.01, 0.02), occupancy_borrowing),
        _grid("NAV per share", "Cap rate shift", shifts, "Vacant space value ($/RSF)",
              (0, 100, 200, 300, 400), cap_vacant),
        _grid("12-month target price", "Forward P/FFO", (6.0, 7.0, 8.5, 10.0, 11.5),
              "Forward FFO change", (-0.15, -0.075, 0.0, 0.075, 0.15),
              lambda m, d: m * ret["target_ffo"] * (1 + d)),
    ]
