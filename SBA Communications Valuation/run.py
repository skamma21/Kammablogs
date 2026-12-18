"""Run the valuation and regenerate outputs, charts and the research report.

    python run.py                    corrected valuation, all outputs
    python run.py --original         print the original 7 October 2026 valuation
    python run.py --config my.yaml   use an alternative assumptions file
"""
from __future__ import annotations

import argparse
from pathlib import Path

from sbac.analysis import with_corrections
from sbac.export import export_all
from sbac.model import DEFAULT_CONFIG, ORIGINAL, load_config, nav, value
from sbac.report import build_report

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--out", default=ROOT, type=Path, help="folder receiving outputs/, charts/, report/")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.original:
        cfg = with_corrections(cfg, **ORIGINAL)
    result = value(cfg)
    print(f"Intrinsic value per share  ${result['intrinsic_value']:.2f}")
    print(f"12-month forward value     ${result['forward_value']:.2f}")
    print(f"12-month total return      {result['total_return']:.1%}")
    print(f"Net asset value per share  ${nav(cfg):.2f}")
    if not args.original:
        results = export_all(cfg, args.out)
        build_report(cfg, results, args.out)
        print(f"Outputs written to {args.out}")


if __name__ == "__main__":
    main()
