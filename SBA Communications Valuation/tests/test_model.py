"""Validation tests: reproduction of the original valuation, Excel parity and model logic."""
from pathlib import Path

import numpy as np
import openpyxl
import pytest

from sbac import analysis
from sbac.model import ORIGINAL, Shocks, load_config, nav, value

WORKBOOK = Path(__file__).resolve().parents[1] / "model" / "SBAC_Valuation_Model.xlsx"


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def original(cfg):
    return analysis.with_corrections(cfg, **ORIGINAL)


@pytest.fixture(scope="module")
def book():
    return openpyxl.load_workbook(WORKBOOK, data_only=True)


def test_reproduces_original_valuation(original):
    result = value(original)
    assert result["intrinsic_value"] == pytest.approx(188.929, abs=0.001)
    assert result["forward_value"] == pytest.approx(201.006, abs=0.001)
    assert result["total_return"] == pytest.approx(0.2102, abs=0.0001)
    assert nav(original) == pytest.approx(186.520, abs=0.001)
    assert analysis.comparables(original)[1].loc["central", "midpoint"] == pytest.approx(174.927, abs=0.001)


def test_reproduces_original_sensitivity_and_reverse_dcf(original):
    assert value(original, Shocks(new_leasing=-0.0105))["intrinsic_value"] == pytest.approx(171.768, abs=0.001)
    assert value(original, Shocks(refinancing=0.07))["intrinsic_value"] == pytest.approx(174.869, abs=0.001)
    implied = analysis.reverse_dcf(original)["market_implied"]
    assert implied["Cost of equity"] == pytest.approx(0.102153, abs=1e-5)
    assert implied["Refinancing rate"] == pytest.approx(0.072874, abs=1e-5)
    assert implied["US gross organic growth 2028-31E"] == pytest.approx(0.039129, abs=1e-5)
    consensus = analysis.consensus_bridge(original)
    assert consensus["consensus_gross_organic"] == pytest.approx(0.045873, abs=1e-5)
    assert consensus["market_implied_cost_of_equity"] == pytest.approx(0.104053, abs=1e-5)


def test_python_matches_excel(cfg, book):
    result = value(cfg)
    assert result["intrinsic_value"] == pytest.approx(book["Equity DCF"]["C45"].value, abs=1e-6)
    assert result["forward_value"] == pytest.approx(book["12M Target"]["C15"].value, abs=1e-6)
    assert nav(cfg) == pytest.approx(book["NAV"]["C9"].value, abs=1e-6)
    for column, year in zip("HIJKLM", range(2026, 2032)):
        row = result["forecast"].loc[year]
        assert row["affo"] == pytest.approx(book["AFFO"][f"{column}20"].value, abs=1e-6)
        assert row["equity_cash_flow"] == pytest.approx(book["Equity Cash Flow"][f"{column}11"].value, abs=1e-6)
        assert row["affo_per_share"] == pytest.approx(book["AFFO"][f"{column}23"].value, abs=1e-6)


def test_excel_data_tables_match_python(cfg, book):
    sheet = book["Sensitivity"]
    base = value(cfg)
    steps = [-0.01, -0.005, 0, 0.005, 0.01]
    for i, ke_step in enumerate(steps):
        for j, g_step in enumerate([-0.005, -0.0025, 0, 0.0025, 0.005]):
            expected = value(cfg, Shocks(ke_shift=ke_step, growth=base["terminal_growth"] + g_step))
            assert sheet.cell(19 + i, 3 + j).value == pytest.approx(expected["intrinsic_value"], abs=1e-6)


def test_excel_checks_pass_and_no_errors(book):
    assert all(book["Checks"][f"C{r}"].value == "PASS" for r in range(5, 17))
    errors = [(ws.title, c.coordinate) for ws in book for row in ws.iter_rows() for c in row
              if isinstance(c.value, str) and c.value.startswith(("#REF", "#DIV", "#VALUE", "#NAME", "#N/A"))]
    assert not errors


def test_accounting_identities(cfg):
    frame = value(cfg)["forecast"]
    expected = frame["affo"] - frame["discretionary_capex"] - frame["stock_compensation"] + frame["net_borrowing"]
    np.testing.assert_allclose(frame["equity_cash_flow"], expected)
    np.testing.assert_allclose(frame["net_debt"] / frame["adjusted_ebitda"], cfg["capital"]["target_leverage"])
    assert sum(row[1] for row in cfg["debt"]) == pytest.approx(12975)
    assert frame.loc[2026, "affo"] == pytest.approx(cfg["outlook_2026"]["affo"])


@pytest.mark.parametrize("name,low,high,direction", [
    ("cost_of_equity", 0.085, 0.105, -1), ("growth", 0.025, 0.035, 1),
    ("refinancing", 0.05, 0.07, -1), ("new_leasing", -0.005, 0.005, 1), ("churn", -0.003, 0.003, -1)])
def test_value_moves_in_expected_direction(cfg, name, low, high, direction):
    change = value(cfg, Shocks(**{name: high}))["intrinsic_value"] - value(cfg, Shocks(**{name: low}))["intrinsic_value"]
    assert np.sign(change) == direction


def test_reverse_dcf_recovers_price(cfg):
    for driver, key in [("Cost of equity", "cost_of_equity"), ("Refinancing rate", "refinancing")]:
        implied = analysis.reverse_dcf(cfg).loc[driver, "market_implied"]
        assert value(cfg, Shocks(**{key: implied}))["intrinsic_value"] == pytest.approx(cfg["market"]["price"], abs=1e-6)


def test_growth_at_or_above_cost_of_equity_is_rejected(cfg):
    with pytest.raises(ValueError):
        value(cfg, Shocks(growth=0.2))


def test_excel_summary_ranges_match_python(cfg, book):
    sheet = book["Summary"]
    us, intl = cfg["nav"]["us_cap_rate"], cfg["nav"]["international_cap_rate"]
    assert sheet["B20"].value == pytest.approx(nav(cfg, us + 0.005, intl + 0.005), abs=1e-6)
    assert sheet["D20"].value == pytest.approx(nav(cfg, us - 0.005, intl - 0.005), abs=1e-6)
    ke = [value(cfg, Shocks(ke_shift=s))["intrinsic_value"] for s in (0.005, -0.005)]
    assert [sheet["B19"].value, sheet["D19"].value] == pytest.approx(ke, abs=1e-6)
    bear_bull = analysis.scenarios(cfg)["intrinsic_value"]
    assert [sheet["B22"].value, sheet["D22"].value] == pytest.approx([bear_bull["bear"], bear_bull["bull"]], abs=1e-6)
