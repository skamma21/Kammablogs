"""Operating, financing and valuation model for SBA Communications.

The functions reproduce the calculation chain of the Excel workbook: site-leasing
revenue build, tower cash flow, EBITDA, debt-funded AFFO, equity cash flow, a
cost-of-equity DCF and a sum-of-parts NAV.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "assumptions.yaml"
ORIGINAL = {"terminal_timing": False, "stock_compensation": False, "terminal_refinancing": False}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@dataclass(frozen=True)
class Shocks:
    """Deviations from the configured case; ``None`` keeps the configured value.

    ``new_leasing`` shifts U.S. new leasing; ``intl`` shifts international organic growth.
    """
    new_leasing: float = 0.0
    churn: float = 0.0
    intl: float = 0.0
    refinancing: float | None = None
    growth: float | None = None
    cost_of_equity: float | None = None
    ke_shift: float = 0.0


def debt_table(cfg: dict) -> pd.DataFrame:
    frame = pd.DataFrame(cfg["debt"], columns=["instrument", "principal", "coupon", "repayment", "secured"])
    for year in cfg["forecast"]["years"]:
        frame[f"in_place_{year}"] = (frame["repayment"] - year).clip(0, 1)
    return frame


def cost_of_capital(cfg: dict) -> dict:
    """Blend of regression and peer bottom-up beta; CAPM cost of equity."""
    d, m = cfg["discount_rate"], cfg["market"]
    shares = m["class_a_shares"] + m["dilutive_shares"]
    debt = sum(row[1] for row in cfg["debt"])
    unlevered = np.mean([beta / (1 + cfg["peers"][name]["debt"] /
                                 (cfg["peers"][name]["price"] * cfg["peers"][name]["shares"]))
                         for name, beta in d["peer_regression_beta"].items()])
    bottom_up = unlevered * (1 + debt / (m["price"] * shares))
    beta = d["regression_weight"] * d["regression_beta"] + (1 - d["regression_weight"]) * bottom_up
    return {"beta": beta, "bottom_up_beta": bottom_up,
            "cost_of_equity": d["risk_free"] + beta * d["equity_risk_premium"],
            "cost_of_debt": d["risk_free"] + d["debt_spread"]}


def operating_forecast(cfg: dict, shocks: Shocks = Shocks()) -> pd.DataFrame:
    """Site-leasing revenue, tower cash flow and Adjusted EBITDA, 2026E-2031E."""
    o, f = cfg["outlook_2026"], cfg["forecast"]
    us, intl = f["us"], f["international"]
    us_bridge, intl_bridge = o["domestic_bridge"], o["international_bridge"]

    us_rev = o["domestic_revenue_2025"] + sum(us_bridge.values())
    intl_rev = o["international_revenue_2025"] + sum(intl_bridge.values())
    us_tcf = us_rev * o["domestic_tcf_margin"]
    us_cost, intl_cost = us_rev - us_tcf, intl_rev - (o["tower_cash_flow"] - us_tcf)
    services_margin = f["services_gross_margin"]
    sga = o["tower_cash_flow"] + o["services_revenue"] * services_margin - o["adjusted_ebitda"]
    tax_rate = ((o["adjusted_ebitda"] - o["net_cash_interest"] - o["non_discretionary_capex"] - o["affo"])
                / (o["tower_cash_flow"] - us_tcf))
    services_per_lease = o["services_revenue"] / us_bridge["new_leases"]

    def row(year, services, t, us_lease, us_net, intl_net):
        tcf = us_rev - us_cost + intl_rev - intl_cost
        sga_t = sga * (1 + f["sga_growth"]) ** t
        return {"year": year, "us_revenue": us_rev, "international_revenue": intl_rev,
                "site_leasing_revenue": us_rev + intl_rev, "services_revenue": services,
                "total_revenue": us_rev + intl_rev + services,
                "us_tower_cash_flow": us_rev - us_cost, "international_tower_cash_flow": intl_rev - intl_cost,
                "tower_cash_flow": tcf, "services_gross_profit": services * services_margin,
                "cash_sga": sga_t, "adjusted_ebitda": tcf + services * services_margin - sga_t,
                "cash_taxes": tax_rate * (intl_rev - intl_cost),
                "maintenance_capex": o["non_discretionary_capex"] * (1 + f["maintenance_capex_growth"]) ** t,
                "us_new_lease_revenue": us_lease, "us_net_organic_growth": us_net,
                "international_net_organic_growth": intl_net}

    rows = [row(2026, o["services_revenue"], 0, us_bridge["new_leases"], np.nan, np.nan)]
    for i, year in enumerate(f["years"]):
        t = i + 1
        leasing = us["new_leasing"][i] + shocks.new_leasing
        churn = us["churn"][i] + shocks.churn
        organic = us["escalator"][i] + leasing - churn
        temporary = us["sprint_churn"][i] + us["echostar_churn"][i]
        us_added = us["capex_revenue_yield"] * 0.5 * (us["growth_capex"][t - 1] + us["growth_capex"][t])
        lease_dollars = us_rev * leasing
        previous_us = us_rev
        us_rev = us_rev * (1 + organic) - temporary + us_added
        us_cost = us_cost * (1 + us["site_cost_growth"]) + us_added * (1 - us["new_site_margin"])

        intl_organic = (intl["escalator"][i] + intl["new_leasing"][i]
                        - intl["churn"][i] - shocks.churn + shocks.intl)
        intl_added = intl["capex_revenue_yield"] * 0.5 * (intl["growth_capex"][t - 1] + intl["growth_capex"][t])
        fx = 1 + intl["fx"][i]
        intl_rev = intl_rev * (1 + intl_organic) * fx + intl_added
        intl_cost = intl_cost * (1 + intl["site_cost_growth"]) * fx + intl_added * (1 - intl["new_site_margin"])
        rows.append(row(year, services_per_lease * lease_dollars, t, lease_dollars,
                        organic - temporary / previous_us, intl_organic))
    return pd.DataFrame(rows).set_index("year")


def forecast(cfg: dict, shocks: Shocks = Shocks()) -> pd.DataFrame:
    """Operating forecast plus financing, AFFO and equity cash flow."""
    o, f, c = cfg["outlook_2026"], cfg["forecast"], cfg["capital"]
    frame = operating_forecast(cfg, shocks)
    debt = debt_table(cfg)
    rate = cost_of_capital(cfg)["cost_of_debt"] if shocks.refinancing is None else shocks.refinancing
    opening = debt["principal"].sum() - c["cash"]

    net_debt = c["target_leverage"] * frame["adjusted_ebitda"]
    borrowing = net_debt.diff()
    borrowing.iloc[0] = net_debt.iloc[0] - opening
    interest = pd.Series(float(o["net_cash_interest"]), index=frame.index)
    for year in f["years"]:
        share = debt[f"in_place_{year}"]
        interest[year] = ((debt["principal"] * debt["coupon"] * share).sum()
                          + rate * (debt["principal"] * (1 - share)).sum()
                          + rate * (net_debt[year - 1] - opening + 0.5 * borrowing[year])
                          - c["cash_yield"] * c["cash"])
    frame["net_debt"], frame["net_borrowing"], frame["net_interest"] = net_debt, borrowing, interest
    frame["affo"] = frame["adjusted_ebitda"] - interest - frame["cash_taxes"] - frame["maintenance_capex"]
    frame["discretionary_capex"] = (np.array(f["us"]["growth_capex"], dtype=float)
                                    + f["international"]["growth_capex"] + f["augmentation_and_land_capex"])
    charge = cfg["corrections"]["stock_compensation"]
    frame["stock_compensation"] = [
        c["stock_compensation_2025"] * (1 + c["stock_compensation_growth"]) ** (i + 1) if charge else 0.0
        for i in range(len(frame))]
    frame["equity_cash_flow"] = (frame["affo"] - frame["discretionary_capex"]
                                 - frame["stock_compensation"] + borrowing)
    frame["valued_cash_flow"] = frame["equity_cash_flow"]
    frame.loc[2026, "valued_cash_flow"] = (
        0.5 * (frame.loc[2026, "affo"] - frame.loc[2026, "discretionary_capex"]
               - frame.loc[2026, "stock_compensation"]) + borrowing[2026])
    return frame


def share_path(cfg: dict, frame: pd.DataFrame, ke: float) -> pd.DataFrame:
    """Dividends, buybacks and diluted share count implied by residual equity cash flow."""
    c, m = cfg["capital"], cfg["market"]
    shares = m["class_a_shares"] + m["dilutive_shares"]
    # Compensation charged as a cash cost is assumed to offset issuance.
    issued = 0.0 if cfg["corrections"]["stock_compensation"] else c["shares_issued_per_year"]
    times = [0.0] + [t + (1 - m["stub_days"] / 365) for t in range(len(cfg["forecast"]["years"]))]
    rows = []
    for i, year in enumerate(frame.index):
        dps = c["dividend_2026"] * (1 + c["dividend_growth"]) ** i
        dividends = (0.5 * dps * shares) if i == 0 else dps * closing
        buyback = frame.loc[year, "valued_cash_flow"] - dividends
        price = m["price"] * (1 + ke - c["dividend_2026"] / m["price"]) ** times[i]
        repurchased = buyback / price
        start = shares if i == 0 else closing
        closing = start - repurchased + (0.5 * issued if i == 0 else issued)
        average = cfg["outlook_2026"]["diluted_shares"] if i == 0 else 0.5 * (start + closing)
        rows.append({"year": year, "dividend_per_share": dps, "dividends": dividends, "buybacks": buyback,
                     "ending_shares": closing, "average_shares": average,
                     "affo_per_share": frame.loc[year, "affo"] / average})
    return pd.DataFrame(rows).set_index("year")


def value(cfg: dict, shocks: Shocks = Shocks()) -> dict:
    """Equity DCF: current intrinsic value and 12-month forward value per share."""
    rates = cost_of_capital(cfg)
    ke = shocks.cost_of_equity if shocks.cost_of_equity is not None else rates["cost_of_equity"] + shocks.ke_shift
    g = cfg["terminal"]["growth"] if shocks.growth is None else shocks.growth
    if ke <= g:
        raise ValueError("cost of equity must exceed terminal growth")
    rate = rates["cost_of_debt"] if shocks.refinancing is None else shocks.refinancing
    flags, t_cfg, f, m = cfg["corrections"], cfg["terminal"], cfg["forecast"], cfg["market"]
    frame = forecast(cfg, shocks)
    shares = m["class_a_shares"] + m["dilutive_shares"]

    last = frame.loc[2031]
    us, intl = f["us"], f["international"]
    run_rate = 0.5 * (us["capex_revenue_yield"] * us["growth_capex"][-1] * us["new_site_margin"]
                      + intl["capex_revenue_yield"] * intl["growth_capex"][-1] * intl["new_site_margin"])
    nopat = last["adjusted_ebitda"] + run_rate - last["maintenance_capex"] - last["cash_taxes"]
    affo = last["affo"] + run_rate
    if flags["terminal_refinancing"]:
        debt = debt_table(cfg)
        affo -= (debt["principal"] * debt["in_place_2031"] * (rate - debt["coupon"])).sum()
    reinvestment = max(0.0, g - t_cfg["capital_free_growth"]) / t_cfg["return_on_new_capital"]
    terminal_flow = (affo * (1 + g) - reinvestment * nopat * (1 + g) + g * last["net_debt"]
                     - last["stock_compensation"] * (1 + g))
    terminal_value = terminal_flow / (ke - g)

    periods = np.array([0.25, 1, 2, 3, 4, 5])
    pv_explicit = (frame["valued_cash_flow"].to_numpy() / (1 + ke) ** periods).sum()
    terminal_period = 5.0 if flags["terminal_timing"] else 5.5
    pv_terminal = terminal_value / (1 + ke) ** terminal_period
    equity = pv_explicit + pv_terminal
    roll = (1 + ke) ** (m["stub_days"] / 365)
    intrinsic = equity / shares * roll - m["dividend_paid_in_stub"]

    path = share_path(cfg, frame, ke)
    forward_flows = frame["valued_cash_flow"].to_numpy()[1:].copy()
    forward_flows[0] *= 0.5
    forward_periods = np.array([0.25, 1, 2, 3, 4])
    forward_equity = ((forward_flows / (1 + ke) ** forward_periods).sum()
                      + terminal_value / (1 + ke) ** (terminal_period - 1))
    forward_shares = 0.5 * (path.loc[2026, "ending_shares"] + path.loc[2027, "ending_shares"])
    dps_next = path.loc[2027, "dividend_per_share"]
    forward = forward_equity / forward_shares * roll - dps_next / 4
    dividends = path.loc[2026, "dividend_per_share"] / 4 + 3 * dps_next / 4
    return {"cost_of_equity": ke, "terminal_growth": g, "refinancing_rate": rate,
            "pv_explicit": pv_explicit, "terminal_cash_flow": terminal_flow,
            "terminal_value": terminal_value, "pv_terminal": pv_terminal, "equity_value": equity,
            "terminal_share": pv_terminal / equity, "intrinsic_value": intrinsic,
            "upside": intrinsic / m["price"] - 1, "forward_value": forward,
            "forward_dividends": dividends,
            "total_return": (forward + dividends) / m["price"] - 1,
            "forecast": frame.join(path)}


def nav(cfg: dict, us_cap: float | None = None, intl_cap: float | None = None) -> float:
    """Net asset value per share on next-twelve-month tower cash flow."""
    n, m = cfg["nav"], cfg["market"]
    frame = operating_forecast(cfg)
    ntm = 0.5 * (frame.loc[2026] + frame.loc[2027])
    equity = (ntm["us_tower_cash_flow"] / (us_cap or n["us_cap_rate"])
              + ntm["international_tower_cash_flow"] / (intl_cap or n["international_cap_rate"])
              + ntm["services_gross_profit"] * n["services_multiple"]
              - ntm["cash_sga"] * n["sga_multiple"]
              - (sum(row[1] for row in cfg["debt"]) - cfg["capital"]["cash"]) - m["nci"])
    if cfg["corrections"]["stock_compensation"]:
        equity -= cfg["capital"]["stock_compensation_2025"] * 1.03 * n["sga_multiple"]
    return equity / (m["class_a_shares"] + m["dilutive_shares"])
