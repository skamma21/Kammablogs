"""Accounting identities, data integrity and economic behaviour of the model."""
import pytest

from are_valuation.inputs import SCENARIOS, apply_update, load_tranches
from are_valuation.valuation import (bond_value, calibrated_spread, dcf, nav,
                                     notes_market_value, reverse, shocked)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_balance_sheet_and_cash(revised_results, revised, scenario):
    for quarter in revised_results[scenario]["quarters"][1:]:
        assert abs(quarter["bsck"]) < 0.01
        assert quarter["line"] >= 0
        assert quarter["cash"] >= revised.v("B06", scenario) - 0.01
        assert 0 <= quarter["occp"] <= 1


def test_signed_leases_commence_once(revised):
    assert sum(revised.t["sno"]) == pytest.approx(1.0)
    assert sum(revised.t["commit"]) == pytest.approx(1.0)


def test_bond_priced_at_coupon_is_par():
    assert bond_value(1000, 0.05, 0.05, 7.3) == pytest.approx(1000)


def test_debt_calibration_reproduces_disclosed_fair_value(revised):
    spread = calibrated_spread(revised)
    value = sum(bond_value(n["face"], n["coupon"], revised.options["ust_630"] + spread,
                           n["years"] + 0.25) for n in revised.debt)
    assert value == pytest.approx(revised.options["fair_value_630"], abs=0.01)


def test_calibration_holds_out_of_sample(revised):
    """3Q26 10-Q fair value at 30 September 2026 was $9,323mm (not used to calibrate)."""
    assert notes_market_value(revised, "base") == pytest.approx(9323.0, rel=0.01)


def test_tranches_match_supplemental_face():
    assert sum(n["face"] for n in load_tranches()) == pytest.approx(10893.6, abs=0.1)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_nav_components_sum_to_equity(revised_results, scenario):
    n = revised_results[scenario]["nav"]
    assets = sum(n[k] for k in ("operating_portfolio", "vacant_space", "development",
                                "five_projects", "paused_projects", "land", "investments", "cash"))
    claims = n["debt"] + n["hybrid"] - n["capitalised_gna"] - n["working_liabilities"]
    assert n["equity"] == pytest.approx(assets - claims)


def test_scenarios_are_ordered(revised_results):
    for view, key in (("dcf", "per_share"), ("nav", "per_share"), ("returns", "target_price")):
        values = [revised_results[s][view][key] for s in SCENARIOS]
        assert values == sorted(values)


def test_value_moves_the_right_way(revised):
    base = dcf(revised, "base")["per_share"]
    assert dcf(shocked(revised, "rent", -0.1), "base")["per_share"] < base
    assert dcf(shocked(revised, "construction", 0.15), "base")["per_share"] < base
    assert dcf(shocked(revised, "delay", 2), "base")["per_share"] < base
    assert dcf(shocked(revised, "borrowing", 0.015), "base")["per_share"] < base
    assert nav(revised, "base", cap_shift=0.005)["per_share"] < nav(revised, "base")["per_share"]


def test_shocks_leave_inputs_unchanged(revised):
    before = revised.v("L05", "base"), list(revised.t["sno"])
    shocked(revised, "rent", -0.5)
    shocked(revised, "delay", 3)
    assert (revised.v("L05", "base"), revised.t["sno"]) == before


def test_reverse_valuation_reprices_to_market(revised):
    implied = reverse(revised, "base")
    price = implied["price"]
    assert dcf(revised, "base", ku=implied["implied_ku"])["per_share"] == pytest.approx(price)
    trial = revised.copy()
    trial.set("W01", implied["implied_stabilised_occupancy"], "base")
    assert dcf(trial, "base")["per_share"] == pytest.approx(price)


def test_update_is_near_company_guidance(revised):
    from are_valuation.forecast import annual, quarterly
    updated = apply_update(revised)
    year = annual(updated, "base", quarterly(updated, "base"))[2027]
    assert year["ffops"] == pytest.approx(4.75, abs=0.15)
    assert 0.84 <= year["occ"] <= 0.86
    assert year["cint"] == pytest.approx(215, abs=5)
    assert revised.v("G01", "base") == 47.46
