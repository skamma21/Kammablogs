# Model audit and reconciliation

## Method
The original workbook (`excel/original/`) was re-implemented independently in Python. With the
original inputs, the engine reproduces its DCF, NAV, target price and return for all three
scenarios to within $0.0001 per share (`tests/test_reconciliation.py`). Corrections were then
applied one at a time (`outputs/audit_value_bridge.csv`) and written back into the workbook as
formulas. Python and Excel agree on the revised case to the same tolerance.

## Corrections (information available at 1 October 2026)

| Finding | Correction | Base DCF | Base NAV |
|---|---|---|---|
| 10-year Treasury was a 23 September print (5.10%) | 30 September close, 5.29% | 68.34 to 65.16 | 79.93 to 80.70 |
| Debt held in five estimated buckets; market value about $2.1bn below face | 20 tranches from the 10-Q, spread calibrated to disclosed fair value | 68.34 to 64.83 | 79.93 to 76.40 |
| Terminal value discounted on year-end timing, explicit flows mid-year | Mid-year for both | 68.34 to 71.56 | unchanged |
| Accrued construction and working liabilities omitted | Deducted | 68.34 to 66.76 | 79.93 to 75.14 |
| NAV omitted corporate overhead | Capitalised G&A deducted | unchanged | 79.93 to 67.29 |
| One 6.9% cap rate on all income | 9.0% on the 20% outside Megacampus | unchanged | 79.93 to 73.04 |
| **All corrections** | | **68.34 to 63.13** | **79.93 to 53.47** |

Single effects do not sum to the total because the corrections interact.

The debt calibration uses 30 June 2026 data only. As an out-of-sample check, the resulting value
at 30 September is within 1% of the $9,323mm fair value later disclosed in the 3Q26 10-Q.

## Other findings
- Peer prices were from different dates and one was derived from a price target. Replaced with
  30 September closes; the P/FFO discount to the peer median is about 21%, not 33%.
- Reverse valuation used linear interpolation and a first-order occupancy estimate. Both are now
  solved exactly.
- The `Annual` sheet displays 2034 growth capital spending of $295/335/378mm while free cash flow
  uses the $125/100/75mm terminal-year input. Presentation only.
- Python and Excel differ in one respect by design: the Python sensitivity grids rerun the whole
  model, while the original `Sens` sheet uses first-order approximations for occupancy, rents,
  capital spending and asset-sale pricing.
- The original report states that a research brief was not attached; it did not inform the model.

## Judgement areas, not errors
- Debt at market value versus face is worth about $9 per share in the revised base DCF.
- Terminal value is about three quarters of enterprise value.
- The equity beta, cap rates, land value and remaining development cost are estimates.

## Post-valuation-date update
`assumptions/post_valuation_update.yaml` rolls the revised case to 2027 guidance and 16 December
market data. Base 2027 interest expense needs a $104mm calibration to reach guidance; this is a
plug and is labelled as one. Base 2027 FFO is $4.78 against guidance of $4.50 to $5.00. The bear
and bull cases sit outside that range by design.
