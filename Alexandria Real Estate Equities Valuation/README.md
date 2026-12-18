# Alexandria Real Estate Equities Valuation

Equity research on Alexandria Real Estate Equities (NYSE: ARE), a life science laboratory REIT:
how biotech financing conditions affect lab space demand, and what that means for asset values.

**Valuation date:** 1 October 2026 (price $47.46). Later developments are reported separately.

[Research report (PDF)](report/ARE_Equity_Research_Report.pdf) ·
[Excel model](excel/ARE_Valuation_Model.xlsx) ·
[Model audit](docs/MODEL_AUDIT.md)

## Investment thesis
Cash-flow and asset values sit above the market price, but the expected 12-month total return is
about zero because 2027 FFO falls. The valuation support is narrow and depends on a multi-year
occupancy recovery in markets that are roughly 27-34% vacant.

## Key findings

| At 1 October 2026 | Bear | Base | Bull |
|---|---|---|---|
| DCF value per share | $6.05 | $63.13 | $104.95 |
| NAV per share | $21.80 | $53.47 | $70.66 |
| 12-month target price | $26.47 | $44.26 | $64.51 |
| 12-month total return | -39.1% | -0.7% | 42.0% |
| FFO per share, 2027E | $4.07 | $5.21 | $6.02 |

- The market price is consistent with stabilised occupancy of about 78% (92% assumed) or an
  unlevered cost of capital of about 9.0% (8.1% assumed).
- About three quarters of base DCF enterprise value is terminal value.
- ARE traded at 7.4x 2026 FFO guidance against a peer median of 9.3x.
- IPO activity and R&D investment move with ARE's cash same-property NOI growth, but not reliably
  with occupancy. The samples are small and the results are not causal.

![Value per share by method](charts/valuation_range.png)

### After the valuation date
2027 FFO guidance of $4.50-5.00 (2 December 2026) came in below the original forecast of $5.19.
Updated to that guidance and 16 December market data, base values are: DCF $62.43, NAV $50.39,
12-month target $35.81 against a $38.45 share price.

![Operating occupancy forecast](charts/occupancy_forecast.png)

## Methodology
| View | Approach |
|---|---|
| Operating forecast | Lease-level occupancy and rent bridge, quarterly 3Q26-2028, annual 2029-2034 |
| DCF | Unlevered cash flow at ARE's share, unlevered cost of capital, Gordon terminal value |
| NAV | Operating portfolio, vacancy, development, land, investments, debt, overhead and liabilities |
| Property cap rate | NOI allocated to nine clusters and capitalised separately |
| Comparables | P/FFO against Healthpeak, BXP and Kilroy; P/AFFO for ARE only |
| Reverse valuation | Cost of capital, occupancy, growth, rent and cap rate implied by the price |
| Scenarios | Linked bear, base and bull cases, driver attribution, stresses and two-way grids |

## Valuation assumptions (base)
| Assumption | Value |
|---|---|
| 10-year Treasury / equity risk premium / asset beta | 5.29% / 4.5% / 0.63 |
| Unlevered cost of capital / terminal growth | 8.13% / 2.5% |
| Stabilised occupancy | 92% |
| NAV operating cap rate (blended) | 7.34% |
| 2027 key lease space re-leased within the forecast | 45% |
| Forward P/FFO for the 12-month target | 8.5x |

All inputs are editable in [`assumptions/`](assumptions). Each row carries its source and reason.

## Original work and extensions
The original research (workbook and report dated 1 October 2026) set the valuation date, thesis,
operating forecast, scenario design, DCF and NAV. This project adds the audit corrections, the
Python implementation and tests, property-level and peer analysis, exact reverse valuation, the
funding study, the post-date update and the rewritten report.

## Repository layout
| Path | Contents |
|---|---|
| `are_valuation/` | Python package: inputs, forecast, valuation, analysis, research, charts, report |
| `assumptions/` | Scenario register, timing, audit corrections, post-date update |
| `data/` | Historical quarters, debt tranches, markets, tenants, peers, funding series, sources |
| `excel/` | Completed model, original model, workbook builder |
| `outputs/` | CSV tables and a summary workbook |
| `charts/`, `report/` | Generated figures and the PDF |
| `tests/` | Reconciliation and model validation tests |

## Reproduction
Python 3.10 or later.

```
pip install -r requirements.txt
python run.py
python -m pytest tests
```

`run.py` rebuilds `outputs/`, `charts/` and the report. To rebuild the Excel model (Microsoft
Excel on Windows is needed to recalculate it):

```
python excel/build_workbook.py
powershell -ExecutionPolicy Bypass -File excel/recalculate.ps1
```

The tests read the recalculated workbook, so run both Excel steps before testing a rebuilt model.

## Limitations
- Cluster cap rates, land value, remaining development cost and several leasing inputs are
  estimates.
- The forecast starts from the 30 June 2026 balance sheet and holds working capital flat.
- Peer FFO definitions and property mixes differ; peer AFFO is not compared.
- Funding correlations use 10 to 17 annual observations. They use IPO counts and R&D investment as
  proxies: no consistent long-run series for venture funding, lab vacancy or leasing volume was
  available to redistribute.
- The post-date update needs a $104mm interest calibration to match guidance.
- The equity beta of 1.2 is an assumption.

## Sources
Company filings and supplements, broker market publications, FRED and Jay R. Ritter's IPO data.
See [`data/sources.csv`](data/sources.csv). This is independent student research and is not
investment advice.
