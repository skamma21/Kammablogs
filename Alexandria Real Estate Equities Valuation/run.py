"""Rebuild the model outputs, charts and report: python run.py"""
from __future__ import annotations

import argparse
from pathlib import Path

from are_valuation import charts, export
from are_valuation.pipeline import HEADLINES, build

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-report", action="store_true", help="skip the PDF report")
    args = parser.parse_args()

    bundle = build()
    export.write_csv(bundle, ROOT / "outputs")
    export.write_excel(bundle, ROOT / "outputs" / "model_outputs.xlsx")
    charts.build_all(bundle, ROOT / "charts")
    if not args.no_report:
        from are_valuation import report
        report.build(bundle, ROOT)

    for case, results in bundle["results"].items():
        print(f"\n{case}")
        for _, label, get in HEADLINES:
            values = "  ".join(f"{s} {get(results[s]):8.2f}" for s in results)
            print(f"  {label:24s} {values}")


if __name__ == "__main__":
    main()
