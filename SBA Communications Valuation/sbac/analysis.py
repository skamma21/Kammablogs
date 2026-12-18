"""Comparable companies, reverse DCF, sensitivities, scenarios and reconciliation."""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .model import ORIGINAL, Shocks, forecast, nav, share_path, value


def with_corrections(cfg: dict, **flags: bool) -> dict:
    out = copy.deepcopy(cfg)
    out["corrections"].update(flags)
    return out


def comparables(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trading multiples and the implied SBAC value per share."""
    m, o = cfg["market"], cfg["outlook_2026"]
    shares = m["class_a_shares"] + m["dilutive_shares"]
    net_debt = sum(row[1] for row in cfg["debt"]) - cfg["capital"]["cash"]
    ebitda = cfg["comps"]["sbac_ebitda_2027_consensus"]
    affo_ps = o["affo"] / o["diluted_shares"]
    rows = {"SBAC": {"ev": m["price"] * shares + net_debt + m["nci"], "ebitda": ebitda,
                     "price": m["price"], "affo": affo_ps, "dividend": cfg["capital"]["dividend_2026"]}}
    for name, p in cfg["peers"].items():
        rows[name] = {"ev": p["price"] * p["shares"] + p["debt"] - p["cash"] + p["nci"],
                      "ebitda": p["ebitda_2027"], "price": p["price"], "affo": p["affo_ps_2026"],
                      "dividend": p["dividend"]}
    table = pd.DataFrame(rows).T
    table = pd.DataFrame({"enterprise_value": table["ev"], "ev_ebitda_2027e": table["ev"] / table["ebitda"],
                          "p_affo_2026e": table["price"] / table["affo"],
                          "dividend_yield": table["dividend"] / table["price"]})
    median = table.loc[list(cfg["peers"])].median()
    implied = {}
    for label, discount in cfg["comps"]["discount"].items():
        by_ev = (median["ev_ebitda_2027e"] * (1 + discount) * ebitda - net_debt - m["nci"]) / shares
        by_affo = median["p_affo_2026e"] * (1 + discount) * affo_ps
        implied[label] = {"ev_ebitda": by_ev, "p_affo": by_affo, "midpoint": 0.5 * (by_ev + by_affo)}
    return table, pd.DataFrame(implied).T


def reverse_dcf(cfg: dict) -> pd.DataFrame:
    """Single-variable values that set intrinsic value equal to the market price."""
    price = cfg["market"]["price"]

    def solve(name, low, high):
        return brentq(lambda x: value(cfg, Shocks(**{name: x}))["intrinsic_value"] - price, low, high)

    base = value(cfg)
    leasing = np.mean(cfg["forecast"]["us"]["new_leasing"][1:])
    escalator = np.mean(cfg["forecast"]["us"]["escalator"][1:])
    churn = np.mean(cfg["forecast"]["us"]["churn"][1:])
    shift = solve("new_leasing", -0.06, 0.06)
    rows = [("Cost of equity", base["cost_of_equity"], solve("cost_of_equity", 0.06, 0.20)),
            ("Terminal growth", base["terminal_growth"], solve("growth", 0.0, 0.06)),
            ("Refinancing rate", base["refinancing_rate"], solve("refinancing", 0.01, 0.15)),
            ("US gross organic growth 2028-31E", escalator + leasing, escalator + leasing + shift),
            ("US net organic growth 2028-31E", escalator + leasing - churn, escalator + leasing - churn + shift)]
    return pd.DataFrame(rows, columns=["driver", "model", "market_implied"]).set_index("driver")


def consensus_bridge(cfg: dict) -> dict:
    """Original market-calibration: consensus-consistent leasing and refinancing, implied Ke."""
    cfg = with_corrections(cfg, **ORIGINAL)
    expect = cfg["market_expectations"]
    rate, target = expect["management_refinancing_rate"], expect["consensus_affo_ps_2028"]
    ke = value(cfg)["cost_of_equity"]

    def affo_gap(shift):
        shocks = Shocks(new_leasing=shift, refinancing=rate)
        return share_path(cfg, forecast(cfg, shocks), ke).loc[2028, "affo_per_share"] - target

    shift = brentq(affo_gap, -0.05, 0.05)
    implied_ke = brentq(lambda k: value(cfg, Shocks(new_leasing=shift, refinancing=rate, cost_of_equity=k))
                        ["intrinsic_value"] - cfg["market"]["price"], 0.07, 0.2)
    leasing = np.mean(cfg["forecast"]["us"]["new_leasing"][1:]) + np.mean(cfg["forecast"]["us"]["escalator"][1:])
    return {"consensus_leasing_shift": shift, "consensus_gross_organic": leasing + shift,
            "market_implied_cost_of_equity": implied_ke}


def grid(cfg: dict, row: str, row_values, column: str, column_values) -> pd.DataFrame:
    data = [[value(cfg, Shocks(**{row: r, column: c}))["intrinsic_value"] for c in column_values]
            for r in row_values]
    return pd.DataFrame(data, index=pd.Index(row_values, name=row), columns=pd.Index(column_values, name=column))


def sensitivities(cfg: dict) -> dict[str, pd.DataFrame]:
    base = value(cfg)
    ke, rate, g = base["cost_of_equity"], base["refinancing_rate"], base["terminal_growth"]
    steps = np.array([-0.01, -0.005, 0, 0.005, 0.01])
    refinancing = [0.05, 0.055, rate, 0.065, 0.07]
    leasing = [-0.01, -0.005, 0.0, 0.005, 0.01]
    nav_grid = pd.DataFrame(
        [[nav(cfg, u, i) for i in (0.08, 0.085, 0.09, 0.095, 0.10)] for u in (0.05, 0.0525, 0.055, 0.0575, 0.06)],
        index=pd.Index([0.05, 0.0525, 0.055, 0.0575, 0.06], name="us_cap_rate"),
        columns=pd.Index([0.08, 0.085, 0.09, 0.095, 0.10], name="international_cap_rate"))
    m, shares = cfg["market"], cfg["market"]["class_a_shares"] + cfg["market"]["dilutive_shares"]
    claims = sum(row[1] for row in cfg["debt"]) - cfg["capital"]["cash"] + m["nci"]
    affo_ps = cfg["outlook_2026"]["affo"] / cfg["outlook_2026"]["diluted_shares"]
    ebitda = cfg["comps"]["sbac_ebitda_2027_consensus"]
    multiples = pd.DataFrame(
        {"p_affo_multiple": [12, 13, 14, 15, 16, 17],
         "value_p_affo": [x * affo_ps for x in (12, 13, 14, 15, 16, 17)],
         "ev_ebitda_multiple": [14, 15, 16, 17, 18, 19],
         "value_ev_ebitda": [(x * ebitda - claims) / shares for x in (14, 15, 16, 17, 18, 19)]})
    return {"ke_growth": grid(cfg, "cost_of_equity", list(ke + steps), "growth", [0.025, 0.0275, g, 0.0325, 0.035]),
            "leasing_refinancing": grid(cfg, "new_leasing", leasing, "refinancing", refinancing),
            "churn_international": grid(cfg, "churn", [-0.005, -0.0025, 0.0, 0.0025, 0.005],
                                        "intl", [-0.02, -0.01, 0.0, 0.01, 0.02]),
            "nav_cap_rates": nav_grid, "multiples": multiples}


def scenarios(cfg: dict) -> pd.DataFrame:
    rows = {}
    for name, shock in cfg["scenarios"].items():
        r = value(cfg, Shocks(**shock))
        rows[name] = {"cost_of_equity": r["cost_of_equity"], "terminal_growth": r["terminal_growth"],
                      "refinancing_rate": r["refinancing_rate"], "intrinsic_value": r["intrinsic_value"],
                      "upside": r["upside"], "forward_value": r["forward_value"],
                      "total_return": r["total_return"]}
    return pd.DataFrame(rows).T


def correction_bridge(cfg: dict) -> pd.DataFrame:
    """Sequential effect of each model correction on the original valuation."""
    labels = {"terminal_timing": "Terminal value timing", "stock_compensation": "Stock-based compensation",
              "terminal_refinancing": "Terminal refinancing of low-coupon debt"}
    flags = dict(ORIGINAL)

    def point(label):
        case = with_corrections(cfg, **flags)
        r = value(case)
        return {"step": label, "intrinsic_value": r["intrinsic_value"], "forward_value": r["forward_value"],
                "total_return": r["total_return"], "nav": nav(case)}

    rows = [point("Original model (7 October 2026)")]
    for key, label in labels.items():
        flags[key] = True
        rows.append(point(label))
    table = pd.DataFrame(rows).set_index("step")
    table["intrinsic_change"] = table["intrinsic_value"].diff().fillna(0)
    return table
