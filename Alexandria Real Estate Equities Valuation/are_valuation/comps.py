"""Trading multiples and a market-by-market property cap rate valuation."""
from __future__ import annotations

from pathlib import Path
from statistics import median

from .forecast import quarterly
from .inputs import ROOT, Inputs, read_csv
from .valuation import VALUATION_QUARTER, nav


def peer_multiples(root: Path = ROOT) -> dict:
    """2026E P/FFO for ARE and peers, and the ARE value implied by the peer multiples."""
    rows = []
    for record in read_csv(root / "data" / "peers.csv"):
        price, ffo = float(record["price_usd"]), float(record["ffo_2026_mid"])
        rows.append({**record, "price_usd": price, "ffo_2026_mid": ffo, "p_ffo": price / ffo})
    subject = next(r for r in rows if r["ticker"] == "ARE")
    peers = [r for r in rows if r["ticker"] != "ARE"]
    multiples = [r["p_ffo"] for r in peers]
    return {
        "rows": rows,
        "peer_median": median(multiples), "peer_low": min(multiples), "peer_high": max(multiples),
        "are_discount": subject["p_ffo"] / median(multiples) - 1,
        "implied_median": median(multiples) * subject["ffo_2026_mid"],
        "implied_low": min(multiples) * subject["ffo_2026_mid"],
        "implied_high": max(multiples) * subject["ffo_2026_mid"],
    }


def property_cap_rate(inp: Inputs, scenario: str = "base") -> dict:
    """Allocate forward NOI to clusters by rent and capitalise each at its own rate.

    With the non-Megacampus correction active, that share of each market is
    capitalised at the non-core rate. Claims and other assets match the NAV bridge.
    """
    q = quarterly(inp, scenario)
    result = nav(inp, scenario, q, VALUATION_QUARTER)
    total_rent = sum(float(m["annual_rental_revenue_mm"]) for m in inp.market)
    shift = inp.v("W14", scenario)
    share = inp.options["noncore_share"] if inp.options["nav_noncore"] else 0.0
    markets = []
    for record in inp.market:
        rent = float(record["annual_rental_revenue_mm"])
        noi = result["forward_noi"] * rent / total_rent
        cap = float(record["base_cap_rate"]) + shift
        value = noi * (1 - share) / cap
        if share:
            value += noi * share / (inp.options["noncore_cap_rate"] + shift)
        markets.append({"market": record["market"], "annual_rent": rent,
                        "occupancy": float(record["occupancy"]), "noi": noi,
                        "cap_rate": noi / value, "value": value})
    operating = sum(m["value"] for m in markets)
    operating_all = operating + result["operating_portfolio"] - result["forward_noi"] / result["cap_rate"]
    equity = result["equity"] - result["operating_portfolio"] + operating_all
    return {"markets": markets, "operating_value": operating_all,
            "per_share": equity / result["shares"]}
