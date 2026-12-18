# Model audit and Python-Excel reconciliation

Valuation date: 7 October 2026. The review did not change the valuation date, market inputs, operating
forecast, discount rate or terminal growth.

## Valuation corrections

| Step | Intrinsic value | 12-month value | NAV |
|---|---|---|---|
| Original model | $188.93 | $201.01 | $186.52 |
| Terminal value discounted 5.0 rather than 5.5 years | $195.11 | $207.91 | $186.52 |
| Stock-based compensation charged | $182.80 | $194.88 | $177.72 |
| Below-market debt repriced in terminal year | $179.27 | $190.94 | $177.72 |

1. **Terminal value timing.** Forecast cash flows are discounted at mid-year (2027E at 1.0 years from
   30 June 2026). The first terminal cash flow therefore falls at 6.0 years and its Gordon value at 5.0 years.
   The original used 5.5.
2. **Stock-based compensation.** Adjusted EBITDA and AFFO add it back. The original DCF did not deduct it,
   and the central case also excluded buyback effects on the share count. It is charged at the FY2025 reported
   amount ($75.7mm) growing 3%. This is a methodology judgement and can be switched off.
3. **Terminal refinancing.** The terminal year was based on 2031E interest, which still included coupons
   below the 6.10% refinancing rate.

Each correction has a switch: `corrections` in `config/assumptions.yaml`, and cells C109-C111 on the
workbook's Assumptions tab. With all three off, both reproduce the original valuation.

## Data and workbook corrections

| Item | Original | Corrected |
|---|---|---|
| FY2025 AFFO / per share | $1,442mm / $13.41 | $1,381.4mm / $12.85 (2025 Annual Report) |
| FY2024 AFFO / per share | $1,469mm / $13.54 | $1,445.1mm / $13.37 |
| Q2-2026 cash on Historical tab | Formula returned -$12,750mm | $384.9mm |
| Sensitivity, scenario and reverse DCF tabs | Pasted values | Live Excel data tables (reverse DCF: saved Goal Seek results) |
| International growth in the U.S. leasing sensitivity | Separate control missing | Separate input |

FY2021-FY2023 historical figures remain as originally reported and were not re-verified against recast filings.
None of the historical corrections affects value, because the forecast starts from 2026 company guidance.

## Corrections to earlier presentation statements

| Earlier statement | Correction |
|---|---|
| Listed on NYSE | Listed on NASDAQ |
| 52-week range $175.81-$204.24 | That was the DCF cost-of-equity sensitivity range, not a trading range |
| Enterprise value $34.5bn, market cap $17.6bn | $30.6bn and $18.1bn at the 7 October close |
| Dividend yield 2.67% | 2.93% ($5.00 annualized on $170.38) |
| Market share figures of 12% and 17% | Inconsistent and unsourced; removed |
| $500mm El Salvador 4G investment | Not verified; removed |

## Python and Excel

The Python model implements the same calculations as the workbook. `outputs/reconciliation.csv` lists the
headline figures from each; differences are floating-point rounding only. `tests/test_model.py` checks the
annual projections, valuation outputs and a data table against the values Excel calculated.

Two differences in mechanics:

- Excel reverse-DCF results are Goal Seek values saved in cells; Python solves them with `scipy.optimize.brentq`
  on every run.
- The workbook also holds an FCFF cross-check ($185.20 corrected, $191.32 original) that is not ported to Python.

Excel stores calculated values. After editing inputs, open the workbook, recalculate and save before running
the parity tests.

## Not changed, but worth challenging

- **Beta and equity risk premium** are carried from the original analysis and were not re-estimated.
- **Leverage held at 6.4x** means about a third of terminal equity cash flow is new borrowing.
- **Portfolio exits** (Chile and Ecuador, 10 September 2026) were disclosed after the valuation date and are
  not reflected in the international forecast.
- **FX** depreciation of 1.5% a year and international churn normalizing to 2.5% are assumptions.
