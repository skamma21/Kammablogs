"""Write the results to CSV files and a formatted Excel summary workbook."""
from __future__ import annotations

import csv
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from .inputs import QUARTERS, SCENARIOS
from .pipeline import HEADLINES

NAVY = "1F2A44"


def tables(bundle: dict) -> dict[str, tuple[list, list[list]]]:
    """Flat tables keyed by name: (header, rows)."""
    out = {}
    out["valuation_summary"] = (["case", "measure", *SCENARIOS], [
        [case, label, *[get(res[s]) for s in SCENARIOS]]
        for case, res in bundle["results"].items() for _, label, get in HEADLINES])
    out["audit_value_bridge"] = (
        ["adjustment", *[f"{k}_{s}" for k, _, _ in HEADLINES for s in SCENARIOS]],
        [[row["title"], *[row[k][s] for k, _, _ in HEADLINES for s in SCENARIOS]]
         for row in bundle["bridge"]])

    for case, res in bundle["results"].items():
        keys = [k for k in res["base"]["quarters"][1] if k != "idx"]
        out[f"forecast_quarterly_{case}"] = (["scenario", "line", *QUARTERS], [
            [s, k, *[c[k] for c in res[s]["quarters"][1:]]] for s in SCENARIOS for k in keys])
        years = list(res["base"]["years"])
        fields = list(res["base"]["years"][2029])
        out[f"forecast_annual_{case}"] = (["scenario", "line", *years], [
            [s, k, *[res[s]["years"][y].get(k, "") for y in years]]
            for s in SCENARIOS for k in fields])
        for view in ("dcf", "nav", "returns"):
            out[f"{view}_{case}"] = (["line", *SCENARIOS], [
                [k, *[res[s][view][k] for s in SCENARIOS]] for k in res["base"][view]])

    out["reverse_valuation"] = (["case", "implied_variable", *SCENARIOS], [
        [case, k, *[rev[s][k] for s in SCENARIOS]]
        for case, rev in bundle["reverse"].items() for k in rev["base"]])
    for name, key in (("scenario_shocks", "shocks"), ("scenario_attribution", "attribution"),
                      ("funding_correlations", "research")):
        rows = bundle[key]
        out[name] = (list(rows[0]), [list(r.values()) for r in rows])
    peers = bundle["peers"]["rows"]
    out["peer_multiples"] = (list(peers[0]), [list(r.values()) for r in peers])
    markets = bundle["property"]["base"]["markets"]
    out["property_cap_rate"] = (list(markets[0]), [list(r.values()) for r in markets])
    return out


def write_csv(bundle: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, (header, rows) in tables(bundle).items():
        with open(directory / f"{name}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows([[("" if v is None else round(v, 6) if isinstance(v, float) else v)
                               for v in row] for row in rows])
    with open(directory / "sensitivity_grids.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        for grid in bundle["grids"]:
            writer.writerow([grid["name"], grid["row_label"], grid["column_label"]])
            writer.writerow(["", *[round(c, 6) for c in grid["columns"]]])
            for row, values in zip(grid["rows"], grid["values"]):
                writer.writerow([round(row, 6), *[round(v, 4) for v in values]])
            writer.writerow([])


def write_excel(bundle: dict, path: Path) -> None:
    book = Workbook()
    book.remove(book.active)
    wanted = ("valuation_summary", "audit_value_bridge", "dcf_revised", "nav_revised",
              "returns_revised", "reverse_valuation", "scenario_shocks", "scenario_attribution",
              "peer_multiples", "property_cap_rate", "funding_correlations",
              "forecast_quarterly_revised", "forecast_annual_revised")
    everything = tables(bundle)
    for name in wanted:
        header, rows = everything[name]
        sheet = book.create_sheet(name[:31])
        sheet.append([str(h) for h in header])
        for row in rows:
            sheet.append(row)
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF", name="Calibri", size=10)
            cell.fill = PatternFill("solid", fgColor=NAVY)
            cell.alignment = Alignment(wrap_text=True, vertical="bottom")
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                cell.font = Font(name="Calibri", size=10)
                cell.border = Border(bottom=Side(style="hair", color="D0D4DC"))
                if isinstance(cell.value, float):
                    cell.number_format = "#,##0.00" if abs(cell.value) < 100 else "#,##0"
                    if 0 < abs(cell.value) < 1:
                        cell.number_format = "0.000"
        for index in range(1, len(header) + 1):
            letter = get_column_letter(index)
            longest = max(len(str(c.value)) if isinstance(c.value, str) else 9 for c in sheet[letter][1:] or sheet[letter])
            sheet.column_dimensions[letter].width = min(max(longest + 2, 11), 55)
        sheet.freeze_panes = "B2"
        sheet.sheet_view.showGridLines = False
    book.properties.creator = "skamma21"
    book.save(path)
