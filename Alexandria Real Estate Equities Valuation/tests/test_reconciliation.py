"""The Python engine against both Excel workbooks."""
import json
from pathlib import Path

import openpyxl
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = ("bear", "base", "bull")
VIEWS = {
    "dcf": ("dcf", "per_share"), "dcf_target": ("dcf", "per_share_target"),
    "nav": ("nav", "per_share"), "nav_target": ("nav_target", "per_share"),
    "target_price": ("returns", "target_price"), "total_return": ("returns", "total_return"),
}
CELLS = {
    "dcf": ("DCF", ("C44", "C100", "C156")), "dcf_target": ("DCF", ("C54", "C110", "C166")),
    "nav": ("NAV", ("C21", "D21", "E21")), "nav_target": ("NAV", ("F21", "G21", "H21")),
    "target_price": ("Returns", ("D11", "E11", "F11")),
    "total_return": ("Returns", ("D15", "E15", "F15")),
}


@pytest.fixture(scope="module")
def workbook():
    return openpyxl.load_workbook(ROOT / "excel" / "ARE_Valuation_Model.xlsx", data_only=True)


@pytest.mark.parametrize("measure", VIEWS)
def test_matches_original_workbook(original_results, measure):
    expected = json.loads((ROOT / "tests" / "original_workbook_outputs.json").read_text())
    view, key = VIEWS[measure]
    for scenario in SCENARIOS:
        assert original_results[scenario][view][key] == pytest.approx(
            expected[measure][scenario], abs=1e-4)


@pytest.mark.parametrize("measure", VIEWS)
def test_matches_revised_workbook(workbook, revised_results, measure):
    sheet, cells = CELLS[measure]
    view, key = VIEWS[measure]
    for scenario, cell in zip(SCENARIOS, cells):
        assert workbook[sheet][cell].value == pytest.approx(
            revised_results[scenario][view][key], abs=1e-4)


def test_workbook_has_no_formula_errors(workbook):
    errors = [(s.title, c.coordinate) for s in workbook for row in s.iter_rows() for c in row
              if isinstance(c.value, str) and c.value.startswith("#")]
    assert errors == []


def test_workbook_audit_checks_pass(workbook):
    assert workbook["Audit"]["C37"].value == 0
