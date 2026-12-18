"""Report charts."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAVY, BLUE, GREY, LIGHT, RED = "#0B2A4D", "#4A6D8C", "#8C8C8C", "#C9D3DD", "#9E3B33"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlelocation": "left", "savefig.dpi": 200})


def _save(fig, folder: Path, name: str) -> None:
    fig.savefig(folder / name, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def football_field(ranges: pd.DataFrame, price: float, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for i, (label, row) in enumerate(ranges.iterrows()):
        ax.barh(i, row["high"] - row["low"], left=row["low"], color=LIGHT, height=0.55)
        ax.plot([row["central"]] * 2, [i - 0.27, i + 0.27], color=NAVY, lw=2)
        ax.text(row["low"] - 2, i, f"${row['low']:.0f}", ha="right", va="center", color=GREY)
        ax.text(row["high"] + 2, i, f"${row['high']:.0f}", ha="left", va="center", color=GREY)
        ax.text(row["central"], i - 0.42, f"${row['central']:.0f}", ha="center", color=NAVY, fontsize=8)
    ax.axvline(price, color=RED, ls="--", lw=1)
    ax.text(price, len(ranges) - 0.4, f"Price ${price:.2f}", color=RED, ha="center", fontsize=8)
    ax.set_yticks(range(len(ranges)), ranges.index)
    ax.set_ylim(len(ranges) - 0.2, -0.75)
    ax.set_xlim(ranges["low"].min() - 20, ranges["high"].max() + 20)
    ax.set_xlabel("Value per share (US$)")
    _save(fig, folder, "football_field.png")


def operating(frame: pd.DataFrame, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    x = np.arange(len(frame))
    ax.bar(x, frame["us_revenue"], color=NAVY, label="U.S. site leasing")
    ax.bar(x, frame["international_revenue"], bottom=frame["us_revenue"], color=BLUE, label="International site leasing")
    ax.bar(x, frame["services_revenue"], bottom=frame["site_leasing_revenue"], color=LIGHT, label="Services")
    ax.plot(x, frame["adjusted_ebitda"], color=RED, marker="o", label="Adjusted EBITDA")
    ax.set_xticks(x, [f"{y}E" for y in frame.index])
    ax.set_ylabel("US$ millions")
    ax.set_ylim(0, frame["total_revenue"].max() * 1.25)
    ax.legend(frameon=False, ncol=2, fontsize=8)
    _save(fig, folder, "revenue_ebitda.png")


def per_share(frame: pd.DataFrame, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    x = np.arange(len(frame))
    ax.bar(x - 0.2, frame["affo_per_share"], 0.4, color=NAVY, label="AFFO per share")
    ax.bar(x + 0.2, frame["dividend_per_share"], 0.4, color=LIGHT, label="Dividend per share")
    for i, v in enumerate(frame["affo_per_share"]):
        ax.text(i - 0.2, v + 0.2, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{y}E" for y in frame.index])
    ax.set_ylabel("US$")
    ax.set_ylim(0, frame["affo_per_share"].max() * 1.2)
    ax.legend(frameon=False)
    _save(fig, folder, "affo_dividend.png")


def maturities(debt: pd.DataFrame, folder: Path) -> None:
    table = debt.assign(year=np.floor(debt["repayment"]).astype(int))
    grouped = table.groupby(["year", "secured"])["principal"].sum().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    years = grouped.index.astype(str)
    ax.bar(years, grouped.get(True, 0), color=NAVY, label="Tower securities (anticipated repayment)")
    ax.bar(years, grouped.get(False, 0), bottom=grouped.get(True, 0), color=LIGHT, label="Senior notes (maturity)")
    for i, total in enumerate(grouped.sum(axis=1)):
        ax.text(i, total + 40, f"${total:,.0f}", ha="center", fontsize=8)
    ax.set_ylabel("US$ millions")
    ax.set_ylim(0, grouped.sum(axis=1).max() * 1.3)
    ax.legend(frameon=False, fontsize=8)
    _save(fig, folder, "debt_maturities.png")


def correction_bridge(table: pd.DataFrame, folder: Path) -> None:
    values = table["intrinsic_value"].to_list()
    labels = ["Original\nmodel", "Terminal\ntiming", "Stock-based\ncompensation", "Terminal\nrefinancing", "Corrected"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(0, values[0], color=GREY)
    for i in range(1, 4):
        change = values[i] - values[i - 1]
        ax.bar(i, abs(change), bottom=min(values[i], values[i - 1]), color=BLUE if change > 0 else RED)
        ax.text(i, max(values[i], values[i - 1]) + 1, f"{change:+.2f}", ha="center")
    ax.bar(4, values[-1], color=NAVY)
    for i, v in ((0, values[0]), (4, values[-1])):
        ax.text(i, v + 1, f"${v:.2f}", ha="center")
    ax.set_xticks(range(5), labels)
    ax.set_ylim(140, max(values) + 10)
    ax.set_ylabel("US$ per share (from 140)")
    _save(fig, folder, "correction_bridge.png")


def heatmap(grid: pd.DataFrame, price: float, folder: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("v", ["#D9A5A0", "#FFFFFF", "#8FA9C2"])
    norm = TwoSlopeNorm(vcenter=price, vmin=min(grid.values.min(), price - 1), vmax=max(grid.values.max(), price + 1))
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.imshow(grid.values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_xticks(range(grid.shape[1]), [f"{v:.2%}" for v in grid.columns])
    ax.set_yticks(range(grid.shape[0]), [f"{v:.2%}" for v in grid.index])
    ax.set_xlabel("Terminal growth")
    ax.set_ylabel("Cost of equity")
    for (i, j), v in np.ndenumerate(grid.values):
        ax.text(j, i, f"${v:.0f}", ha="center", va="center")
    _save(fig, folder, "sensitivity_ke_growth.png")
