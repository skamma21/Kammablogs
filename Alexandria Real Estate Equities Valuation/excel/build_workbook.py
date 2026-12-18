"""Apply the audit corrections to the original workbook as live formulas.

Run from the project root:  python excel/build_workbook.py
Then open the result in Excel once (or run excel/recalculate.ps1) to refresh cached values.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from are_valuation.inputs import apply_revisions, load_original, load_yaml, read_csv  # noqa: E402
from are_valuation.pipeline import HEADLINES, build  # noqa: E402
from are_valuation.valuation import calibrated_spread  # noqa: E402

SOURCE = ROOT / "excel" / "original" / "ARE_Valuation_Model_original.xlsx"
TARGET = ROOT / "excel" / "ARE_Valuation_Model.xlsx"
NAVY = "1F2A44"
HEAD = Font(bold=True, color="FFFFFF", name="Calibri", size=10)
TITLE = Font(bold=True, color=NAVY, name="Calibri", size=13)
INPUT = Font(color="0000FF", name="Calibri", size=10)
CALC = Font(color="000000", name="Calibri", size=10)
NOTE = Font(italic=True, color="555555", name="Calibri", size=9)
SCEN = ("bear", "base", "bull")
ACOL = dict(zip(SCEN, "DEF"))


def header(ws, row, values, column=2):
    for offset, value in enumerate(values):
        cell = ws.cell(row, column + offset, value)
        cell.font, cell.fill = HEAD, PatternFill("solid", fgColor=NAVY)
        cell.alignment = Alignment(wrap_text=True, vertical="bottom")


def put(ws, ref, value, fmt=None, font=None):
    cell = ws[ref]
    cell.value = value
    is_formula = isinstance(value, str) and value.startswith("=")
    cell.font = font or (INPUT if isinstance(value, (int, float)) and not is_formula else CALC)
    if fmt:
        cell.number_format = fmt
    return cell


def new_sheet(book, name, title, widths):
    ws = book.create_sheet(name)
    ws.sheet_view.showGridLines = False
    put(ws, "A1", title, font=TITLE)
    ws.column_dimensions["A"].width = 2
    for index, width in enumerate(widths, start=2):
        ws.column_dimensions[get_column_letter(index)].width = width
    return ws


def assumptions(book, params, adjustments):
    """Updated inputs and the new register entries. Returns {name: {scenario: ref}}."""
    ws = book["Assumptions"]
    rows = {ws.cell(r, 1).value: r for r in range(1, ws.max_row + 1)}
    for column in "DEF":
        put(ws, f"{column}{rows['G05']}", 0.0529, "0.00%")
    ws[f"G{rows['G05']}"] = "FRED DGS10"
    ws[f"H{rows['G05']}"] = "10-year Treasury close on 30 September 2026"
    start = ws.max_row + 2
    ws.cell(start, 2, "AUDIT CORRECTIONS").font = Font(bold=True, color=NAVY)
    entries = [
        ("A01", "accrued", "Accrued construction (claim in DCF)", "$mm",
         params["accrued_construction"], "#,##0.0", "2Q26 10-Q balance sheet detail"),
        ("A02", "liabilities", "Net working liabilities (claim in NAV)", "$mm",
         params["net_working_liabilities"], "#,##0.0",
         "Payables, accruals, other liabilities and ARO less receivables and restricted cash"),
        ("A03", "noncore_share", "Share of rent outside Megacampus", "%",
         params["noncore_share"], "0%", "Company: about 80% of rent from Megacampus"),
        ("A04", "noncore_cap", "Cap rate on non-Megacampus income", "%",
         params["noncore_cap_rate"], "0.00%", "2026 non-core disposition guidance 8.5%-9.5%"),
        ("A05", "gna_share", "Share of G&A capitalised in NAV", "x",
         params["gna_capitalised_share"], "0.00", "1.0 = all overhead borne by property owners"),
    ]
    refs = {}
    for offset, (ident, name, label, unit, value, fmt, note) in enumerate(entries, start=1):
        row = start + offset
        ws.cell(row, 1, ident).font = CALC
        ws.cell(row, 2, label).font = CALC
        ws.cell(row, 3, unit).font = CALC
        for s in SCEN:
            put(ws, f"{ACOL[s]}{row}", value, fmt)
        ws.cell(row, 8, note).font = CALC
        refs[name] = {s: f"Assumptions!${ACOL[s]}${row}" for s in SCEN}
    refs["G09"] = {s: f"Assumptions!${ACOL[s]}${rows['G09']}" for s in SCEN}
    refs["G05"] = {s: f"Assumptions!${ACOL[s]}${rows['G05']}" for s in SCEN}
    refs["W10"] = {s: f"Assumptions!${ACOL[s]}${rows['W10']}" for s in SCEN}
    refs["W14"] = {s: f"Assumptions!${ACOL[s]}${rows['W14']}" for s in SCEN}
    return refs


def debt(book, refs, params):
    """Tranche schedule replaces the five estimated buckets."""
    spread = calibrated_spread(apply_revisions(load_original()))
    notes = read_csv(ROOT / "data" / "debt_tranches.csv")
    ws = new_sheet(book, "DebtTranches", "Senior notes by tranche, 30 June 2026 10-Q",
                   [36, 11, 10, 12, 10, 8] + [11] * 7)
    put(ws, "B3", "10-year Treasury, 30 June 2026")
    put(ws, "C3", params["ust_630"], "0.00%")
    put(ws, "B4", "Disclosed fair value, 30 June 2026 ($mm)")
    put(ws, "C4", params["fair_value_630"], "#,##0.0")
    put(ws, "B5", "Calibrated credit spread")
    put(ws, "C5", spread, "0.000%")
    put(ws, "B6", "Valuation date")
    put(ws, "C6", date(2026, 10, 1), "yyyy-mm-dd", INPUT)
    header(ws, 8, ["Tranche", "Face $mm", "Coupon", "Maturity", "Years", "Bucket",
                   "MV at 6/30 (check)", "MV today Bear", "MV today Base", "MV today Bull",
                   "MV 10/1/27 Bear", "MV 10/1/27 Base", "MV 10/1/27 Bull"])
    first = 9
    last = first + len(notes) - 1

    def pv(row, rate, years):
        return (f"=IF(MAX(0,{years})=0,0,C{row}*D{row}*(1-(1+{rate})^-({years}))/({rate})"
                f"+C{row}*(1+{rate})^-({years}))")

    for row, note in enumerate(notes, start=first):
        maturity = date.fromisoformat(note["maturity"])
        bucket = (1 if row == first else 2 if row == first + 1 else
                  3 if maturity.year <= 2033 else 4 if maturity.year <= 2045 else 5)
        put(ws, f"B{row}", note["label"])
        put(ws, f"C{row}", float(note["face_mm"]), "#,##0.0")
        put(ws, f"D{row}", float(note["coupon"]), "0.000%")
        put(ws, f"E{row}", maturity, "yyyy-mm-dd", INPUT)
        put(ws, f"F{row}", f"=(E{row}-$C$6)/365.25", "0.00")
        put(ws, f"G{row}", bucket)
        put(ws, f"H{row}", pv(row, "($C$3+$C$5)", f"F{row}+0.25"), "#,##0.0")
        for index, s in enumerate(SCEN):
            rate = f"({refs['G05'][s]}+$C$5+{refs['G09'][s]}-{refs['G09']['base']})"
            put(ws, f"{'IJK'[index]}{row}", pv(row, rate, f"F{row}-0"), "#,##0.0")
            put(ws, f"{'LMN'[index]}{row}", pv(row, rate, f"F{row}-1"), "#,##0.0")
    total = last + 1
    put(ws, f"B{total}", "Total")
    for column in "CHIJKLMN":
        put(ws, f"{column}{total}", f"=SUM({column}{first}:{column}{last})", "#,##0.0")
    put(ws, f"B{total + 2}", "Calibration check: model less disclosed fair value ($mm)")
    put(ws, f"C{total + 2}", f"=H{total}-C4", "#,##0.0")

    sheet = book["Debt"]
    span = f"DebtTranches!$G${first}:$G${last}"
    for bucket in range(1, 6):
        row = 3 + bucket
        face = f"DebtTranches!$C${first}:$C${last}"
        put(sheet, f"C{row}", f"=SUMIF({span},{bucket},{face})", "#,##0.0")
        put(sheet, f"D{row}",
            f"=SUMPRODUCT(({span}={bucket})*{face}*DebtTranches!$D${first}:$D${last})/C{row}",
            "0.00%")
        put(sheet, f"E{row}",
            f"=SUMPRODUCT(({span}={bucket})*{face}*DebtTranches!$F${first}:$F${last})/C{row}",
            "0.0")
        for target, source in zip("FGHIJK", "IJKLMN"):
            put(sheet, f"{target}{row}",
                f"=SUMIF({span},{bucket},DebtTranches!${source}${first}:${source}${last})",
                "#,##0.0")
    for row, label in zip(range(4, 9), ("Notes due Jan-2027", "Notes due Jan-2028",
                                        "Notes due 2029-2033", "Notes due 2034-2045",
                                        "Notes due 2046+")):
        sheet[f"B{row}"] = label
    sheet["B3"] = "Bucket (summed from DebtTranches)"


def dcf_and_nav(book, refs):
    ws = book["DCF"]
    for base, column, row in (("bear", "C", 0), ("base", "C", 56), ("bull", "C", 112)):
        pv, target, time = 31 + row, 48 + row, f"$O${24 + row}"
        tv, ku = f"C{30 + row}", f"$C${12 + row}"
        put(ws, f"C{pv}", f"={tv}*(1+{ku})^-({time}-0.5)", "#,##0.0")
        put(ws, f"C{target}", f"={tv}*(1+{ku})^-({time}-1.5)", "#,##0.0")
        claim = refs["accrued"][base]
        for result in (42 + row, 52 + row):
            ws[f"C{result}"] = ws[f"C{result}"].value + f"-{claim}"
        ws[f"D{42 + row}"] = "Net of accrued construction (Assumptions A01)"
        ws[f"D{31 + row}"] = "Terminal value discounted on the same mid-year basis as annual flows"

    sens = book["Sens"]
    for line in sens.iter_rows():
        for cell in line:
            if isinstance(cell.value, str) and "^-7.25" in cell.value:
                cell.value = cell.value.replace("^-7.25", "^-6.75")

    nav = book["NAV"]
    nav["B27"] = "Capitalised corporate G&A"
    nav["B28"] = "Net working liabilities"
    for scenario, today, later in zip(SCEN, "CDE", "FGH"):
        for column in (today, later):
            put(nav, f"{column}27",
                f"=-{refs['W10'][scenario]}*{refs['gna_share'][scenario]}/{column}7", "#,##0.0")
            put(nav, f"{column}28", f"=-{refs['liabilities'][scenario]}", "#,##0.0")
            put(nav, f"{column}19", f"={column}16-{column}17-{column}18+{column}27+{column}28",
                "#,##0.0")
            share, cap = refs["noncore_share"][scenario], refs["noncore_cap"][scenario]
            put(nav, f"{column}7",
                f"=(1-{share})*Market!$F$38+{share}*{cap}+{refs['W14'][scenario]}", "0.00%")
    nav["B26"] = "Deductions applied in row 19"
    nav["B25"] = ("Cap rates are analyst estimates by cluster, blended with a 9.0% rate on "
                  "non-Megacampus income. Overhead and working liabilities are deducted below.")


def peers_and_notes(book):
    ws = book["Peers"]
    for row, price, day in ((5, 19.97, "9/30/26"), (6, 61.11, "9/30/26")):
        put(ws, f"C{row}", price, "0.00")
        ws[f"D{row}"] = day
    ws["B7"] = "Kilroy (KRC)"
    put(ws, "C7", 33.27, "0.00")
    ws["D7"] = "9/30/26"
    put(ws, "E7", 3.56, "0.00")
    put(ws, "F7", "=C7/E7", "0.0x")
    ws["I6"] = "Office REIT with modest lab exposure; 30 September 2026 close."
    ws["I7"] = "Office and lab REIT; FY26 guidance midpoint."
    ws["B8"] = "Peer median P/FFO (DOC, BXP, KRC)"
    put(ws, "F8", "=MEDIAN(F5:F7)", "0.0x")
    ws["B9"] = "ARE discount to peer median"
    book["Cover"]["C13"] = ("Revised for audit corrections; original version retained in "
                            "excel/original. See Reconciliation and AuditBridge.")
    book["Cover"]["B14"] = "Revision"
    book["Cover"]["C14"] = "Audit corrections applied; information cutoff unchanged"
    audit = book["Audit"]
    audit["C28"] = "=Debt!C9-(Hist!G93-Hist!G85)"
    audit["D28"] = '=IF(ABS(C28)<=15,"OK","CHECK")'
    audit["E28"] = "Tranche face differs from the supplemental total by under $15mm"
    audit["B36"] = "Debt tranche calibration: model fair value less disclosed ($mm)"
    audit["C36"] = "=DebtTranches!C31"
    audit["D36"] = '=IF(ABS(C36)<=1,"OK","CHECK")'
    audit["C37"] = '=COUNTIF(D4:D36,"CHECK")'


def analysis_sheets(book, bundle):
    results = bundle["results"]

    ws = new_sheet(book, "Reconciliation", "Original workbook against revised workbook",
                   [40, 12, 12, 12, 12, 12, 12, 12, 12, 12])
    header(ws, 3, ["Measure", "Original Bear", "Original Base", "Original Bull",
                   "Revised Bear", "Revised Base", "Revised Bull",
                   "Change Bear", "Change Base", "Change Bull"])
    live = (("DCF value per share", ("DCF!C44", "DCF!C100", "DCF!C156"), "dcf", "per_share"),
            ("NAV per share", ("NAV!C21", "NAV!D21", "NAV!E21"), "nav", "per_share"),
            ("NAV per share at 10/1/27", ("NAV!F21", "NAV!G21", "NAV!H21"),
             "nav_target", "per_share"),
            ("12-month target price", ("Returns!D11", "Returns!E11", "Returns!F11"),
             "returns", "target_price"),
            ("12-month total return", ("Returns!D15", "Returns!E15", "Returns!F15"),
             "returns", "total_return"))
    for row, (label, cells, view, key) in enumerate(live, start=4):
        put(ws, f"B{row}", label)
        fmt = "0.0%" if key == "total_return" else "$0.00"
        for index, s in enumerate(SCEN):
            put(ws, f"{'CDE'[index]}{row}", results["original"][s][view][key], fmt)
            put(ws, f"{'FGH'[index]}{row}", f"={cells[index]}", fmt)
            put(ws, f"{'IJK'[index]}{row}", f"={'FGH'[index]}{row}-{'CDE'[index]}{row}", fmt)
    put(ws, "B11", "Original values are the cached results of the original workbook, which "
                   "the Python engine reproduces. AuditBridge attributes each change.", font=NOTE)

    ws = new_sheet(book, "AuditBridge", "Effect of each correction applied on its own",
                   [52, 11, 11, 11, 11, 11, 11, 70])
    header(ws, 3, ["Correction", "DCF Bear", "DCF Base", "DCF Bull",
                   "NAV Bear", "NAV Base", "NAV Bull", "Finding"])
    findings = {a["key"]: a["finding"] for a in
                load_yaml(ROOT / "assumptions" / "audit_adjustments.yaml")["adjustments"]}
    for row, item in enumerate(bundle["bridge"], start=4):
        put(ws, f"B{row}", item["title"])
        for index, s in enumerate(SCEN):
            put(ws, f"{'CDE'[index]}{row}", item["dcf"][s], "$0.00")
            put(ws, f"{'FGH'[index]}{row}", item["nav"][s], "$0.00")
        put(ws, f"I{row}", findings.get(item["key"], ""))
        ws[f"I{row}"].alignment = Alignment(wrap_text=True, vertical="top")
    put(ws, "B13", "Values computed by the Python engine. Corrections interact, so single "
                   "effects do not sum exactly to the total.", font=NOTE)

    ws = new_sheet(book, "ImpliedCapRate", "Implied cap rate and property-level valuation (base)",
                   [30, 14, 14, 14, 14, 14])
    put(ws, "B3", "Share price")
    put(ws, "C3", "=Assumptions!E7", "$0.00")
    put(ws, "B4", "Equity market value ($mm)")
    put(ws, "C4", "=C3*NAV!D20", "#,##0")
    put(ws, "B5", "Less: NAV claims net of non-operating assets ($mm)")
    put(ws, "C5", "=NAV!D19-NAV!D8", "#,##0")
    put(ws, "B6", "Implied value of operating portfolio ($mm)")
    put(ws, "C6", "=C4-C5", "#,##0")
    put(ws, "B7", "Forward NOI ($mm)")
    put(ws, "C7", "=NAV!D4+NAV!D5+NAV!D6", "#,##0")
    put(ws, "B8", "Implied cap rate")
    put(ws, "C8", "=C7/C6", "0.00%")
    header(ws, 10, ["Market", "Annual rent $mm", "Allocated NOI $mm", "Cluster cap rate",
                    "Value $mm", "Effective cap rate"])
    for offset, source in enumerate(range(29, 38)):
        row = 11 + offset
        put(ws, f"B{row}", f"=Market!B{source}")
        put(ws, f"C{row}", f"=Market!C{source}", "#,##0.0")
        put(ws, f"D{row}", f"=$C$7*C{row}/SUM($C$11:$C$19)", "#,##0.0")
        put(ws, f"E{row}", f"=Market!F{source}+Assumptions!$E$156", "0.00%")
    share, cap = "noncore_share", "noncore_cap"
    rows = {book["Assumptions"].cell(r, 1).value: r
            for r in range(1, book["Assumptions"].max_row + 1)}
    for row in range(11, 20):
        put(ws, f"F{row}", f"=D{row}*(1-Assumptions!$E${rows['A03']})/E{row}"
                           f"+D{row}*Assumptions!$E${rows['A03']}"
                           f"/(Assumptions!$E${rows['A04']}+Assumptions!$E$156)", "#,##0")
        put(ws, f"G{row}", f"=D{row}/F{row}", "0.00%")
    put(ws, "B20", "Total")
    for column in "CDF":
        put(ws, f"{column}20", f"=SUM({column}11:{column}19)", "#,##0")
    put(ws, "G20", "=D20/F20", "0.00%")
    put(ws, "B22", "NAV per share, cluster-by-cluster")
    put(ws, "C22", "=(NAV!D19-NAV!D8+F20+(NAV!D8-C7/NAV!D7))/NAV!D20", "$0.00")

    ws = new_sheet(book, "ReverseValuation", "What the share price implies, solved exactly",
                   [44, 14, 14, 14])
    header(ws, 3, ["Implied variable (one at a time)", "Bear", "Base", "Bull"])
    labels = (("implied_ku", "Unlevered cost of capital", "0.00%"),
              ("implied_stabilised_occupancy", "Stabilised occupancy", "0.0%"),
              ("implied_terminal_growth", "Terminal growth", "0.00%"),
              ("implied_rent_change", "Change in market rents", "0.0%"),
              ("implied_cap_rate", "NAV operating cap rate", "0.00%"))
    for row, (key, label, fmt) in enumerate(labels, start=4):
        put(ws, f"B{row}", label)
        for index, s in enumerate(SCEN):
            value = bundle["reverse"]["revised"][s][key]
            put(ws, f"{'CDE'[index]}{row}", "no solution" if value is None else value, fmt)
    put(ws, "B10", "Each value reconciles the DCF (or NAV) to $47.46 with all other inputs "
                   "unchanged. Python bisection; rerun to refresh.", font=NOTE)

    ws = new_sheet(book, "TwoWaySens", "Two-way sensitivities (revised base)", [30] + [12] * 5)
    row = 3
    for grid in bundle["grids"]:
        put(ws, f"B{row}", f"{grid['name']}: {grid['row_label']} (down) by "
                           f"{grid['column_label']} (across)", font=Font(bold=True, color=NAVY))
        header(ws, row + 1, [grid["row_label"], *grid["columns"]])
        column_format = "$0" if "Vacant" in grid["column_label"] else (
            "0.0x" if "P/FFO" in grid["column_label"] else "0.0%")
        row_format = "0.0x" if "P/FFO" in grid["row_label"] else "0.00%"
        for index in range(len(grid["columns"])):
            ws.cell(row + 1, 3 + index).number_format = column_format
        for offset, (label, values) in enumerate(zip(grid["rows"], grid["values"]), start=2):
            put(ws, f"B{row + offset}", label, row_format, CALC)
            for index, value in enumerate(values):
                put(ws, f"{get_column_letter(3 + index)}{row + offset}", value, "$0.00")
        row += len(grid["rows"]) + 4
    put(ws, f"B{row}", "Computed by the Python engine; the Sens sheet holds the live-formula "
                       "grids.", font=NOTE)

    ws = new_sheet(book, "PostDateUpdate",
                   "Information after the 1 October 2026 valuation date (not part of the "
                   "original view)", [32, 12, 12, 12, 12, 12, 12])
    header(ws, 3, ["Measure", "1 Oct Bear", "1 Oct Base", "1 Oct Bull",
                   "Update Bear", "Update Base", "Update Bull"])
    for row, (key, label, getter) in enumerate(HEADLINES, start=4):
        put(ws, f"B{row}", label)
        fmt = "0.0%" if key == "total_return" else "$0.00"
        for index, s in enumerate(SCEN):
            put(ws, f"{'CDE'[index]}{row}", getter(results["revised"][s]), fmt)
            put(ws, f"{'FGH'[index]}{row}", getter(results["update"][s]), fmt)
    spec = load_yaml(ROOT / "assumptions" / "post_valuation_update.yaml")
    header(ws, 11, ["Input changed", "Bear", "Base", "Bull"])
    changes = list(spec["assumptions"].items()) + list(spec["options"].items())
    for row, (key, value) in enumerate(changes, start=12):
        put(ws, f"B{row}", key)
        for index, s in enumerate(SCEN):
            put(ws, f"{'CDE'[index]}{row}", value[s] if isinstance(value, dict) else value)
    put(ws, f"B{13 + len(changes)}", "Sources and rationale: "
                                     "assumptions/post_valuation_update.yaml.", font=NOTE)

    ws = new_sheet(book, "FundingResearch", "Biotech funding and ARE operating results",
                   [10, 16, 18, 18, 18, 18])
    data = read_csv(ROOT / "data" / "funding_fundamentals.csv")
    header(ws, 3, ["Year", "Life science IPOs", "US R&D investment $bn",
                   "ARE year-end occupancy %", "Same-property NOI %", "Cash same-property NOI %"])
    for row, record in enumerate(data, start=4):
        for column, value in zip("BCDEFG", record.values()):
            put(ws, f"{column}{row}", float(value) if value != "" else None)
        ws[f"B{row}"].number_format = "0"
    end = 3 + len(data)
    first_noi = next(r for r, rec in enumerate(data, start=4)
                     if rec["are_same_property_noi_growth_cash_pct"])
    put(ws, f"B{end + 2}", "Correlation: IPOs (prior year) with cash same-property NOI growth")
    put(ws, f"G{end + 2}", f"=CORREL(C{first_noi - 1}:C{end - 1},G{first_noi}:G{end})", "0.00")
    put(ws, f"B{end + 3}", "Correlation: IPOs (prior year) with year-end occupancy level")
    put(ws, f"G{end + 3}", f"=CORREL(C5:C{end - 1},E6:E{end})", "0.00")
    put(ws, f"B{end + 4}", "Ten to nineteen annual points, many tests and trending series. "
                           "Association only; no causal inference.", font=NOTE)


def main() -> None:
    bundle = build()
    spec = load_yaml(ROOT / "assumptions" / "audit_adjustments.yaml")
    book = openpyxl.load_workbook(SOURCE)
    refs = assumptions(book, spec["parameters"], spec["adjustments"])
    debt(book, refs, spec["parameters"])
    dcf_and_nav(book, refs)
    peers_and_notes(book)
    analysis_sheets(book, bundle)
    book.properties.creator = "skamma21"
    book.properties.lastModifiedBy = "skamma21"
    book.properties.title = "Alexandria Real Estate Equities valuation model"
    book.save(TARGET)
    print(f"wrote {TARGET}")


if __name__ == "__main__":
    main()
