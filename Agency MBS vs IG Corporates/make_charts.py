"""Charts for the research note, generated from relative_value.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
import relative_value as rv

OUT = Path(__file__).parent / "charts"
NAVY, TEAL, RED = "#15293f", "#006c68", "#9c3f2e"
LABELS = ["Unchanged", "-100 bp", "-200 bp", "+100 bp"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)

OUT.mkdir(exist_ok=True)
ig, x = rv.corporate(), np.arange(4)

fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(x - .2, 100 * rv.mbs, .4, color=TEAL, label="Agency MBS")
ax.bar(x + .2, 100 * ig, .4, color=NAVY, label="IG corporates")
ax.axhline(0, color="black", lw=.7)
ax.set(xticks=x, xticklabels=LABELS, ylabel="One-year total return (%)", title="Return by rate scenario")
ax.legend(frameon=False)
save(fig, "scenario_returns.png")

contrib = rv.weights(rv.cases["Base"]) * (ig - rv.mbs) * 1e4
values = [*contrib, contrib.sum()]
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(LABELS + ["Net"], values, color=[TEAL if v > 0 else RED for v in contrib] + [NAVY])
ax.bar_label(bars, fmt="%+.1f", padding=2)
ax.axhline(0, color="black", lw=.7)
ax.margins(y=.12)
ax.set(ylabel="Basis points", title="Contribution to the IG advantage, base case")
save(fig, "return_attribution.png")

order = np.argsort(rv.treasury)
fig, (a, b) = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, y, title in [(a, 100 * rv.cpr, "Prepayment rate, CPR (%)"), (b, rv.duration, "MBS duration (years)")]:
    ax.plot(1e4 * rv.treasury[order], y[order], "o-", color=TEAL)
    ax.set(xlabel="Treasury move (bp)", title=title)
save(fig, "prepayment_duration.png")

ties = {n: brentq(lambda bp: rv.weights(d) @ (rv.corporate(bp) - rv.mbs), 0, 100) for n, d in rv.cases.items()}
fig, ax = plt.subplots(figsize=(8, 4))
grid = np.linspace(0, 45, 91)
for (name, dist), color in zip(rv.cases.items(), [NAVY, TEAL, RED, "#8a7a3c"]):
    p = rv.weights(dist)
    ax.plot(grid, [p @ (rv.corporate(bp) - rv.mbs) * 1e4 for bp in grid], color=color,
            label=f"{name} (ties at {ties[name]:.1f} bp)")
ax.axhline(0, color="black", lw=.7)
ax.set(xlabel="Extra IG spread widening in the rising-rate scenario (bp)",
       ylabel="IG minus MBS (bp)", title="Break-even spread shock")
ax.legend(frameon=False, fontsize=9)
save(fig, "break_even.png")

# Historical statistics are workbook summaries; relative_value.py does not recompute them.
fig, ax = plt.subplots(figsize=(8, 3.6))
for off, vals, color, label in [(-.2, [68, 89], TEAL, "Model"), (.2, [123, 210], "#9aa5b1", "Carry only")]:
    ax.bar_label(ax.bar(np.arange(2) + off, vals, .4, color=color, label=label), padding=2)
ax.set(xticks=[0, 1], xticklabels=["Agency MBS", "IG corporates"], ylabel="Monthly RMSE (bp)",
       title="Historical error, 2010-2025 (workbook summary)")
ax.margins(y=.15)
ax.legend(frameon=False)
save(fig, "historical_accuracy.png")
