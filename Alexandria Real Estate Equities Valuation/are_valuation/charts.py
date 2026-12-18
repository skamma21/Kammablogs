"""Static charts used in the research report and README."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .inputs import QUARTERS, SCENARIOS  # noqa: E402

NAVY, BLUE, GREY, LIGHT, RED = "#1F2A44", "#3D6A9F", "#8A8F99", "#C9D3E0", "#9C3B32"
CASE_COLOURS = {"bear": RED, "base": NAVY, "bull": BLUE}

plt.rcParams.update({
    "text.parse_math": False,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GREY,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "figure.figsize": (7.0, 3.2),
})


def _save(figure, directory: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(directory / f"{name}.png", metadata={"Software": None})
    plt.close(figure)


def _quarter_lines(bundle, directory, key, title, name, scale=1.0, label=""):
    figure, axis = plt.subplots()
    for s in SCENARIOS:
        values = [c[key] * scale for c in bundle["results"]["revised"][s]["quarters"][1:]]
        axis.plot(QUARTERS, values, color=CASE_COLOURS[s], label=s.title(), linewidth=1.8)
    axis.set_title(title)
    axis.set_ylabel(label)
    axis.legend(ncol=3)
    _save(figure, directory, name)


def valuation_range(bundle, directory):
    views = [("DCF", "dcf", "per_share"), ("NAV", "nav", "per_share"),
             ("12-month target", "returns", "target_price")]
    result = bundle["results"]["revised"]
    peers = bundle["peers"]
    spans = [(label, result["bear"][v][k], result["base"][v][k], result["bull"][v][k])
             for label, v, k in views]
    spans.append(("Peer P/FFO", peers["implied_low"], peers["implied_median"],
                  peers["implied_high"]))
    figure, axis = plt.subplots()
    for row, (label, low, mid, high) in enumerate(spans):
        axis.barh(row, high - low, left=low, color=LIGHT, height=0.55)
        axis.plot([mid, mid], [row - 0.28, row + 0.28], color=NAVY, linewidth=2.5)
        for value, align, offset in ((low, "right", -1), (high, "left", 1)):
            axis.text(value + offset, row, f"${value:.0f}", va="center", ha=align)
        axis.text(mid, row - 0.4, f"${mid:.0f}", va="bottom", ha="center", fontsize=8)
    price = result["base"]["returns"]["price"]
    axis.axvline(price, color=RED, linestyle="--", linewidth=1)
    axis.text(price, len(spans) - 0.4, f"Price ${price:.2f}", color=RED, ha="center", fontsize=8)
    axis.set_yticks(range(len(spans)), [s[0] for s in spans])
    axis.set_ylim(len(spans) - 0.2, -0.8)
    axis.set_xlim(left=-8, right=max(s[3] for s in spans) * 1.15)
    axis.set_title("Value per share by method, bear to bull (revised case)")
    _save(figure, directory, "valuation_range")


def bridge(bundle, directory):
    rows = bundle["bridge"]
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), sharey=True)
    labels = [r["title"] for r in rows[1:-1]]
    for axis, key, title in zip(axes, ("dcf", "nav"), ("DCF", "NAV")):
        start = rows[0][key]["base"]
        deltas = [r[key]["base"] - start for r in rows[1:-1]]
        axis.barh(range(len(deltas)), deltas, color=[NAVY if d >= 0 else RED for d in deltas])
        axis.axvline(0, color=GREY, linewidth=0.8)
        axis.set_title(f"{title}: ${start:.2f} to ${rows[-1][key]['base']:.2f}")
        axis.set_xlabel("Effect of each correction alone ($/share)")
    axes[0].set_yticks(range(len(labels)),
                       [l if len(l) < 34 else l.rsplit(" ", 2)[0] + "\n" + " ".join(l.rsplit(" ", 2)[1:])
                        for l in labels], fontsize=7.5)
    axes[0].invert_yaxis()
    _save(figure, directory, "audit_bridge")


def nav_breakdown(bundle, directory):
    n = bundle["results"]["revised"]["base"]["nav"]
    steps = [("Operating\nportfolio", n["operating_portfolio"]), ("Vacant\nspace", n["vacant_space"]),
             ("Develop-\nment", n["development"] + n["five_projects"] + n["paused_projects"]),
             ("Land", n["land"]), ("Other\ninvestments", n["investments"]), ("Cash", n["cash"]),
             ("Debt", -n["debt"]), ("Hybrid", -n["hybrid"]), ("Overhead", n["capitalised_gna"]),
             ("Other\nliabilities", n["working_liabilities"])]
    figure, axis = plt.subplots(figsize=(7.0, 3.4))
    running = 0.0
    for index, (_, value) in enumerate(steps):
        axis.bar(index, abs(value) / 1000, bottom=min(running, running + value) / 1000,
                 color=NAVY if value >= 0 else RED)
        axis.text(index, max(running, running + value) / 1000 + 0.3, f"{value / 1000:+.1f}",
                  ha="center", fontsize=8)
        running += value
    axis.bar(len(steps), running / 1000, color=BLUE)
    axis.text(len(steps), running / 1000 + 0.3, f"{running / 1000:.1f}", ha="center", fontsize=8)
    axis.set_xticks(range(len(steps) + 1), [s[0] for s in steps] + ["Equity\nNAV"], fontsize=7.5)
    axis.set_title(f"Base NAV build, $bn (${n['per_share']:.2f} per share)")
    _save(figure, directory, "nav_breakdown")


def debt_maturities(bundle, directory):
    buckets: dict[str, float] = {}
    for note in bundle["inputs"]["revised"].debt:
        year = 2026 + int((note["years"] + 0.75))
        label = str(year) if year <= 2036 else "2049-54"
        buckets[label] = buckets.get(label, 0) + note["face"]
    labels = [str(y) for y in range(2027, 2037)] + ["2049-54"]
    figure, axis = plt.subplots()
    axis.bar(labels, [buckets.get(l, 0) / 1000 for l in labels], color=NAVY)
    axis.set_title("Senior note maturities at 30 June 2026, $bn")
    axis.tick_params(axis="x", labelsize=8)
    _save(figure, directory, "debt_maturities")


def markets(bundle, directory):
    rows = bundle["inputs"]["revised"].market
    figure, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    names = [r["market"] for r in rows]
    for axis, column, title, scale, colour in (
            (axes[0], "annual_rental_revenue_mm", "Annual rental revenue, $mm", 1, NAVY),
            (axes[1], "occupancy", "Operating occupancy, %", 100, BLUE)):
        values = [float(r[column]) * scale for r in rows]
        axis.barh(names, values, color=colour)
        for index, value in enumerate(values):
            axis.text(value, index, f" {value:,.0f}", va="center", fontsize=7.5)
        axis.set_title(title)
        axis.set_xlim(0, max(values) * 1.18)
    axes[0].invert_yaxis()
    _save(figure, directory, "portfolio_by_market")


def funding(bundle, directory):
    series = bundle["series"]
    years = sorted(series["occupancy"])
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.2), sharex=True)
    top.bar(years, [series["ipos"][y] for y in years], color=NAVY)
    top.set_title("US life science IPOs")
    bottom.plot(years, [series["occupancy"][y] for y in years], color=NAVY, label="Year-end occupancy, %")
    bottom.set_xticks(years[::2])
    bottom.set_title("ARE operating occupancy (%) and cash same-property NOI growth (%)")
    twin = bottom.twinx()
    noi_years = sorted(series["cash_noi_growth"])
    twin.plot(noi_years, [series["cash_noi_growth"][y] for y in noi_years], color=RED,
              linestyle="--", label="Cash same-property NOI growth, % (right)")
    twin.spines["top"].set_visible(False)
    handles = bottom.get_lines() + twin.get_lines()
    bottom.legend(handles, [h.get_label() for h in handles], fontsize=7.5, loc="lower left")
    _save(figure, directory, "funding_and_fundamentals")


def sensitivity(bundle, directory):
    grid = bundle["grids"][0]
    values = np.array(grid["values"])
    figure, axis = plt.subplots(figsize=(7.0, 3.0))
    axis.imshow(values, cmap="Blues", aspect="auto")
    axis.set_xticks(range(len(grid["columns"])), [f"{c:.1%}" for c in grid["columns"]])
    axis.set_yticks(range(len(grid["rows"])), [f"{r:.2%}" for r in grid["rows"]])
    axis.set_xlabel(grid["column_label"])
    axis.set_ylabel(grid["row_label"])
    for (row, column), value in np.ndenumerate(values):
        axis.text(column, row, f"${value:.0f}", ha="center", va="center",
                  color="white" if value > values.mean() else "black")
    axis.set_title("Base DCF value per share")
    _save(figure, directory, "dcf_sensitivity")


def build_all(bundle: dict, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    _quarter_lines(bundle, directory, "occp", "Operating occupancy, %", "occupancy_forecast", 100)
    _quarter_lines(bundle, directory, "ffops", "FFO per share by quarter, $", "ffo_forecast")
    _quarter_lines(bundle, directory, "ndx", "Net debt and hybrid to EBITDA, x", "leverage_forecast")
    for builder in (valuation_range, bridge, nav_breakdown, debt_maturities, markets, funding,
                    sensitivity):
        builder(bundle, directory)
