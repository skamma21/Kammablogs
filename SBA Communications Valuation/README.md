# SBA Communications (NASDAQ: SBAC): Equity Research and Valuation

Valuation date **7 October 2026** (official close, $170.38).

**[Research report (PDF)](report/SBAC_Equity_Research.pdf)** ·
**[Excel model](model/SBAC_Valuation_Model.xlsx)** ·
**[Model audit and reconciliation](docs/Model_Audit.md)**

| | Original valuation | After model review |
|---|---|---|
| Intrinsic value per share | $188.93 | **$179.27** |
| Intrinsic upside | 10.9% | **5.2%** |
| 12-month forward value | $201.01 | **$190.94** |
| 12-month expected total return | 21.0% | **15.1%** |
| Net asset value per share | $186.52 | $177.72 |
| Trading comparables | $174.93 | $174.93 |
| View | BUY | Positive, low conviction |

![Valuation ranges](charts/football_field.png)

## Investment thesis

The market appears to treat the 2026 churn from Sprint consolidation and EchoStar as longer lasting than it
is, while U.S. mid-band deployment and international sites support a return to growth.

The review supports the direction of that view but not much margin of safety:

- The price is consistent with a 9.84% cost of equity, against 9.48% estimated here.
- It is also consistent with 4.5% U.S. gross organic growth in 2028-2031, against 5.05% forecast.
- Value depends more on the discount rate than on a differentiated operating forecast.
- The bear case is $123.55 and the bull case $226.58.

## Key findings

- **Leasing economics:** 83% domestic tower cash flow margin; about 2.8% contractual U.S. escalators.
- **Concentration:** T-Mobile, AT&T and Verizon were 66.5% of 2025 revenue.
- **Balance sheet:** $12.98bn pro forma debt, about 6.4x net debt / Adjusted EBITDA; refinancing assumed at 6.10%.
- **Dividend:** about 45% of AFFO in 2027E and covered after discretionary capex and stock-based compensation.
- **Review corrections:** terminal value timing, stock-based compensation and terminal refinancing.

![Correction bridge](charts/correction_bridge.png)

## Methodology

| Method | Role | Basis |
|---|---|---|
| Equity DCF | Primary | AFFO less discretionary capex and stock compensation, plus leverage-neutral borrowing, at cost of equity |
| Net asset value | Supporting | Tower cash flow at 5.5% (U.S.) and 9.0% (international) capitalization rates |
| Comparables | Supporting | EV/EBITDA 2027E and P/AFFO 2026E against American Tower and Crown Castle, 5% discount |
| Reverse DCF | Diagnostic | Single-variable market-implied assumptions |
| Precedent transactions | Context only | Screened; evidence too weak to value from |

## Main assumptions

| Input | Value |
|---|---|
| Cost of equity | 9.48% (risk-free 5.28%, ERP 4.17%, beta 1.008) |
| Terminal growth | 3.0% |
| Refinancing rate | 6.10% |
| U.S. gross organic growth, 2028-2031E | 5.05% |
| U.S. regular churn | 1.2% |
| Target leverage | 6.4x |

All inputs are in [`config/assumptions.yaml`](config/assumptions.yaml).

## Reproduce the analysis

Requires Python 3.11 or later.

```bash
git clone https://github.com/skamma21/Kammablogs.git
cd "Kammablogs/SBA Communications Valuation"
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py                      # regenerates outputs/, charts/ and report/
python run.py --original           # prints the original 7 October valuation
python -m pytest
```

## Contents

| Path | Contents |
|---|---|
| `model/` | Excel model with live forecasts, DCF, NAV, comparables, scenarios and data tables |
| `sbac/` | Python model: operating, financing, valuation, analysis, charts and report |
| `config/` | Editable assumptions |
| `outputs/` | Projections, sensitivities, scenarios, comparables, reverse DCF and reconciliation (CSV) |
| `charts/` | Report charts |
| `report/` | Research report |
| `tests/` | Reproduction, Excel parity and logic tests |

Editing the YAML changes the Python results only. The workbook has its own inputs on the Assumptions and
Sensitivity tabs.

## Subsequent events

Third-quarter results (2 November 2026), the announced portfolio exits and the 9 November 2026 term loan are
described in the report. They are not reflected in the valuation.

## Limitations

- Betas and the equity risk premium were not re-estimated.
- The consensus proxy is a single broker; peer forward AFFO estimates were not available.
- The comparable set has two companies.
- Market prices come from public web sources rather than an exchange feed.
- The terminal value is 70% of equity value.

Original pitch prepared with Julio Torrentos. Model review, Python implementation and report extensions were
developed with AI assistance. This is student research for educational purposes, not investment advice.
