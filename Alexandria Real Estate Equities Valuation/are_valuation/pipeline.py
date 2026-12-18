"""Assemble every valuation view and analysis into one results object."""
from __future__ import annotations

from . import analysis, comps, research
from .inputs import SCENARIOS, apply_revisions, apply_update, load_original, revision_keys
from .valuation import reverse, run_all

HEADLINES = (
    ("dcf", "DCF value per share", lambda r: r["dcf"]["per_share"]),
    ("nav", "NAV per share", lambda r: r["nav"]["per_share"]),
    ("target", "12-month target price", lambda r: r["returns"]["target_price"]),
    ("total_return", "12-month total return", lambda r: r["returns"]["total_return"]),
    ("ffo_2027", "2027E FFO per share", lambda r: r["years"][2027]["ffops"]),
)


def headline(results: dict) -> dict:
    return {key: {s: get(results[s]) for s in SCENARIOS} for key, _, get in HEADLINES}


def value_bridge(original) -> list[dict]:
    """Each audit correction on its own, then all of them together."""
    start = headline(run_all(original))
    rows = [{"key": "original", "title": "Original model", **start}]
    for key, title in revision_keys():
        rows.append({"key": key, "title": title,
                     **headline(run_all(apply_revisions(original, only=key)))})
    rows.append({"key": "revised", "title": "All corrections",
                 **headline(run_all(apply_revisions(original)))})
    return rows


def build() -> dict:
    original = load_original()
    revised = apply_revisions(original)
    updated = apply_update(revised)
    cases = {"original": original, "revised": revised, "update": updated}
    results = {name: run_all(inp) for name, inp in cases.items()}
    return {
        "inputs": cases,
        "results": results,
        "bridge": value_bridge(original),
        "reverse": {name: {s: reverse(inp, s) for s in SCENARIOS} for name, inp in cases.items()},
        "shocks": analysis.shock_table(revised),
        "attribution": analysis.scenario_attribution(revised),
        "grids": analysis.sensitivity_grids(revised),
        "peers": comps.peer_multiples(),
        "property": {s: comps.property_cap_rate(revised, s) for s in SCENARIOS},
        "research": research.correlations(),
        "series": research.load(),
    }
