# Agency MBS vs. Investment-Grade Corporates

One-year scenario study of agency mortgage-backed securities (MBS) against investment-grade (IG)
corporate bonds, using inputs as of September 4, 2026.

[Research report (PDF)](Saharsh%20Kamma%20Fixed%20Income%20Research.pdf) | [Code listing (PDF)](Saharsh%20Kamma%20Scenario%20Model.pdf) | [Model](relative_value.py)

## Result

| Case | MBS mean | IG mean | IG lead | Extra IG widening to tie |
|---|---|---|---|---|
| Base | 5.11% | 5.47% | 35.1 bp | 21.3 bp |
| Student t, 5 df | 5.11% | 5.58% | 47.4 bp | 27.3 bp |
| Hawkish | 4.51% | 4.74% | 22.6 bp | 10.4 bp |
| Dovish | 5.29% | 5.91% | 62.0 bp | 36.4 bp |

![Return by rate scenario](charts/scenario_returns.png)

## Run it

```
python -m pip install -r requirements.txt
python relative_value.py
python make_charts.py
```

`relative_value.py` prints scenario returns and base-case attribution, then for each probability case
the mean and standard deviation of both returns, the IG advantage and the break-even spread shock.
`make_charts.py` rebuilds the images in `charts/`.

## Method

- **MBS:** 5.78% yield, less duration times the yield change, less income lost on excess prepayments.
  Duration is 6.0 years scaled by baseline CPR over scenario CPR.
- **IG:** 5.46% yield, less default rate times loss given default, plus the price change from
  7.70 years of duration and 103 units of convexity.
- **Probabilities:** a distribution of the terminal mortgage rate cut at 5.2%, 6.2% and 7.2%.
  Base is normal (6.71% mean, 0.753 point standard deviation); Student t uses the same location and scale;
  hawkish and dovish are normal with means of 6.83% and 6.66% and a 0.877 point standard deviation.

## Assumptions

| Scenario | Treasury move | Mortgage rate | CPR | MBS spread shock | IG spread move | IG default | IG recovery |
|---|---|---|---|---|---|---|---|
| Unchanged | 0 bp | 6.70% | 5.05% | 0 bp | 0 bp | 0.30% | 60% |
| Modest decline | -100 bp | 5.70% | 6.72% | 0 bp | -5 bp | 0.25% | 62% |
| Sharp decline | -200 bp | 4.70% | 10.63% | +4 bp | +50 bp | 0.70% | 45% |
| Rise | +100 bp | 7.70% | 4.49% | +4 bp | +15 bp | 0.40% | 55% |

## Scope

The Python code replicates the **forward scenario calculations** of the original Excel project. It takes
the blended CPR outputs of the five-bucket prepayment model as given; it does not fit the prepayment
curve. It does not contain monthly ETF data, so the historical statistics in the report and in
`charts/historical_accuracy.png` are summaries from the Excel workbook and are not reproduced here.

## Limitations

- The scenario duration is applied to the whole rate move, which can overstate the effect of refinancing.
- The MBS spread is a 112 bp nominal spread from first-quarter 2026 data, not an option-adjusted spread.
- Scenario moves, spread shocks, default and recovery rates are judgmental.
- The historical test is given realized yield changes, so it does not test rate forecasting.
- The 2022 stress test informed later revisions and is not independent validation.

## Sources

FRED (Treasury yields, ICE BofA corporate spreads, Freddie Mac mortgage rates), Fannie Mae (prepayment
data) and iShares (fund data). This is research for discussion, not investment advice.
