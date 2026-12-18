"""Write projections, valuation tables and charts to disk."""
from __future__ import annotations

import copy
from pathlib import Path

import openpyxl
import pandas as pd

from . import analysis, charts
from .model import debt_table, load_config, nav, value


def tenant_stress(cfg: dict) -> pd.DataFrame:
    """Value effect of an unplanned loss of U.S. revenue in 2028."""
    base = value(cfg)["intrinsic_value"]
    rows = []
    for loss in (50, 100, 200):
        case = copy.deepcopy(cfg)
        case["forecast"]["us"]["echostar_churn"][1] += loss
        v = value(case)["intrinsic_value"]
        rows.append({"revenue_lost_mm": loss, "intrinsic_value": v, "change": v - base})
    return pd.DataFrame(rows).set_index("revenue_lost_mm")


def valuation_ranges(cfg: dict, results: dict) -> pd.DataFrame:
    base, comps = results["base"], results["comps_implied"]
    ke_grid = results["sensitivities"]["ke_growth"]
    rows = {
        "Equity DCF (cost of equity ±50bp)": (ke_grid.iloc[3, 2], base["intrinsic_value"], ke_grid.iloc[1, 2]),
        "Net asset value (cap rates ±50bp)": (nav(cfg, cfg["nav"]["us_cap_rate"] + 0.005, cfg["nav"]["international_cap_rate"] + 0.005),
                                              nav(cfg),
                                              nav(cfg, cfg["nav"]["us_cap_rate"] - 0.005,
                                                  cfg["nav"]["international_cap_rate"] - 0.005)),
        "EV / EBITDA 2027E comparables": tuple(comps["ev_ebitda"]),
        "P / AFFO 2026E comparables": tuple(comps["p_affo"]),
        "Scenarios (bear / base / bull)": tuple(results["scenarios"]["intrinsic_value"]),
    }
    return pd.DataFrame(rows, index=["low", "central", "high"]).T


def reconciliation(cfg: dict, workbook: Path) -> pd.DataFrame:
    """Python results against the values Excel last calculated in the workbook."""
    book = openpyxl.load_workbook(workbook, data_only=True, read_only=True)
    result = value(cfg)
    implied = analysis.comparables(cfg)[1]
    frame = result["forecast"]
    items = [("Intrinsic value per share", result["intrinsic_value"], "Equity DCF", "C45"),
             ("12-month forward value", result["forward_value"], "12M Target", "C15"),
             ("12-month total return", result["total_return"], "12M Target", "C18"),
             ("Net asset value per share", nav(cfg), "NAV", "C9"),
             ("Comparables, central", implied.loc["central", "midpoint"], "03_Comps", "C68"),
             ("Cost of equity", result["cost_of_equity"], "Equity DCF", "C12"),
             ("Present value of explicit cash flows", result["pv_explicit"], "Equity DCF", "C36"),
             ("Terminal value", result["terminal_value"], "Equity DCF", "C33"),
             ("Adjusted EBITDA 2031E", frame.loc[2031, "adjusted_ebitda"], "AFFO", "M13"),
             ("AFFO 2027E", frame.loc[2027, "affo"], "AFFO", "I20"),
             ("AFFO per share 2031E", frame.loc[2031, "affo_per_share"], "AFFO", "M23")]
    rows = [{"metric": name, "python": py, "excel": book[sheet][cell].value,
             "difference": py - book[sheet][cell].value} for name, py, sheet, cell in items]
    book.close()
    return pd.DataFrame(rows).set_index("metric")


def export_all(cfg: dict, root: Path) -> dict:
    outputs, figures = Path(root) / "outputs", Path(root) / "charts"
    outputs.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    base = value(cfg)
    multiples, implied = analysis.comparables(cfg)
    results = {"base": base, "comps": multiples, "comps_implied": implied,
               "sensitivities": analysis.sensitivities(cfg), "scenarios": analysis.scenarios(cfg),
               "bridge": analysis.correction_bridge(cfg), "reverse": analysis.reverse_dcf(cfg),
               "consensus": analysis.consensus_bridge(cfg), "stress": tenant_stress(cfg)}
    results["ranges"] = valuation_ranges(cfg, results)

    def write(frame: pd.DataFrame, name: str) -> None:
        frame.to_csv(outputs / name, float_format="%.6f", lineterminator="\n")

    write(base["forecast"], "projections.csv")
    write(multiples, "comparables.csv")
    write(implied, "comparables_implied_value.csv")
    write(results["scenarios"], "scenarios.csv")
    write(results["bridge"], "correction_bridge.csv")
    write(results["reverse"], "reverse_dcf.csv")
    write(results["stress"], "tenant_stress.csv")
    write(results["ranges"], "valuation_ranges.csv")
    for name, frame in results["sensitivities"].items():
        frame.to_csv(outputs / f"sensitivity_{name}.csv", float_format="%.6f", lineterminator="\n",
                     index=name != "multiples")
    summary = {k: v for k, v in base.items() if k != "forecast"}
    summary["net_asset_value"] = nav(cfg)
    write(pd.Series(summary, name="value").rename_axis("metric").to_frame(), "valuation_summary.csv")

    workbook = Path(__file__).resolve().parents[1] / "model" / "SBAC_Valuation_Model.xlsx"
    if cfg == load_config() and workbook.exists():
        write(reconciliation(cfg, workbook), "reconciliation.csv")

    price = cfg["market"]["price"]
    charts.football_field(results["ranges"], price, figures)
    charts.operating(base["forecast"], figures)
    charts.per_share(base["forecast"], figures)
    charts.maturities(debt_table(cfg), figures)
    charts.correction_bridge(results["bridge"], figures)
    charts.heatmap(results["sensitivities"]["ke_growth"], price, figures)
    return results
