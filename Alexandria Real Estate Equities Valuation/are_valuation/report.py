"""Equity research report (PDF)."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

from .inputs import SCENARIOS, read_csv

REPOSITORY = ("https://github.com/skamma21/Kammablogs/tree/main/"
              "Alexandria%20Real%20Estate%20Equities%20Valuation")
NAVY = colors.HexColor("#1F2A44")
RULE = colors.HexColor("#C9D3E0")
SHADE = colors.HexColor("#EEF1F6")
GREY = colors.HexColor("#555B66")
WIDTH = 7.0 * inch

BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, leading=12.4, spaceAfter=6)
BULLET = ParagraphStyle("bullet", parent=BODY, leftIndent=11, bulletIndent=1, spaceAfter=3)
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=13, leading=16, textColor=NAVY,
                    spaceBefore=8, spaceAfter=6, keepWithNext=1)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10, leading=13, textColor=NAVY,
                    spaceBefore=5, spaceAfter=3, keepWithNext=1)
TITLE = ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=17, leading=21,
                       textColor=NAVY, spaceAfter=3)
CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=7.8, leading=9.6)
HCELL = ParagraphStyle("hcell", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
NOTE = ParagraphStyle("note", parent=BODY, fontSize=7.4, leading=9, textColor=GREY)


def money(value, digits=2):
    if value is None:
        return "n/a"
    return f"{'-' if value < 0 else ''}${abs(value):,.{digits}f}"


def pct(value, digits=1):
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def whole(value):
    return f"{value:,.0f}"


def times(value):
    return f"{value:.1f}x"


def p(text):
    return Paragraph(text, BODY)


def bullets(items):
    return [Paragraph(item, BULLET, bulletText="\u2022") for item in items]


def table(rows, widths=None, note=None):
    if widths is None:
        rest = len(rows[0]) - 1
        widths = [WIDTH * 0.34] + [WIDTH * 0.66 / rest] * rest
    body = [[Paragraph(str(c), HCELL if r == 0 else CELL) for c in row]
            for r, row in enumerate(rows)]
    grid = Table(body, colWidths=widths, repeatRows=1)
    grid.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.4, RULE),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SHADE]),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    parts = [grid]
    if note:
        parts += [Spacer(1, 2), Paragraph(note, NOTE)]
    parts.append(Spacer(1, 8))
    return KeepTogether(parts)


def figure(root, name, width=WIDTH):
    path = str(root / "charts" / f"{name}.png")
    w, h = ImageReader(path).getSize()
    return KeepTogether([Image(path, width=width, height=width * h / w), Spacer(1, 8)])


def _decorate(canvas, document):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(0.75 * inch, 10.45 * inch, 7.75 * inch, 10.45 * inch)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(GREY)
    canvas.drawString(0.75 * inch, 10.52 * inch, "Alexandria Real Estate Equities (NYSE: ARE)")
    canvas.drawRightString(7.75 * inch, 10.52 * inch, "Valuation date 1 October 2026")
    canvas.drawString(0.75 * inch, 0.45 * inch,
                      "Independent student research. Not investment advice.")
    canvas.drawRightString(7.75 * inch, 0.45 * inch, str(document.page))
    canvas.restoreState()


def _summary_section(bundle, root):
    res = bundle["results"]
    rv, og = res["revised"], res["original"]
    base = rv["base"]
    implied = bundle["reverse"]["revised"]["base"]
    price = base["returns"]["price"]
    d, n, years = base["dcf"], base["nav"], base["years"]

    def row(label, fmt, get):
        return [label, *[fmt(get(rv[s])) for s in SCENARIOS]]

    return [
        Paragraph("Asset value holds, narrowly, while earnings reset", TITLE),
        Paragraph("Saharsh Kamma \u00b7 Equity research \u00b7 Valuation date 1 October 2026 \u00b7 "
                  f"Price {money(price)} (30 September 2026 close) \u00b7 Later information is "
                  "shown separately in Section 10", NOTE),
        Paragraph("Investment thesis", H1),
        p("Cash-flow and asset values sit above the market price, but the next twelve months "
          "offer roughly no total return because 2027 FFO falls. Intrinsic value and the "
          "near-term price point in different directions, and the analysis does not assume "
          "they converge."),
        table([["At 1 October 2026", "Bear", "Base", "Bull"],
               row("DCF value per share", money, lambda r: r["dcf"]["per_share"]),
               row("NAV per share", money, lambda r: r["nav"]["per_share"]),
               row("12-month target price", money, lambda r: r["returns"]["target_price"]),
               row("12-month total return", pct, lambda r: r["returns"]["total_return"]),
               row("FFO per share 2026E", money, lambda r: r["years"][2026]["ffops"]),
               row("FFO per share 2027E", money, lambda r: r["years"][2027]["ffops"]),
               row("Operating occupancy, YE2027", pct, lambda r: r["years"][2027]["occ"]),
               row("Net debt and hybrid / EBITDA, 4Q26E", times,
                   lambda r: r["returns"]["leverage_4q26"])]),
        *bullets([
            "<b>Valuation support is real but much narrower than first estimated.</b> Correcting "
            f"the original model lowers base NAV from {money(og['base']['nav']['per_share'])} to "
            f"{money(n['per_share'])} and base DCF from {money(og['base']['dcf']['per_share'])} "
            f"to {money(d['per_share'])}.",
            "<b>Earnings, not assets, drive the 12-month price.</b> Base FFO per share goes "
            f"from {money(years[2026]['ffops'])} in 2026E to {money(years[2027]['ffops'])} in "
            "2027E as capitalised interest rolls off, key leases expire and assets are sold.",
            f"<b>The recovery carries the value.</b> {pct(d['terminal_share'], 0)} of base DCF "
            "enterprise value is terminal value, which assumes occupancy moves toward 92% in "
            "markets that are 27-34% vacant today.",
            "<b>The market price implies</b> stabilised occupancy of about "
            f"{pct(implied['implied_stabilised_occupancy'], 0)}, or an unlevered cost of "
            f"capital of {pct(implied['implied_ku'])} against {pct(d['ku'])} assumed.",
            "<b>Strongest counter-argument.</b> If lab demand does not recover, the bear case "
            "applies: equity is a thin residual and DCF value is about "
            f"{money(rv['bear']['dcf']['per_share'], 0)} a share.",
        ]),
        figure(root, "valuation_range", WIDTH * 0.92),
    ]


def _business_section(bundle, root):
    market = bundle["inputs"]["revised"].market
    total = sum(float(m["annual_rental_revenue_mm"]) for m in market)
    tenants = read_csv(root / "data" / "top_tenants.csv")
    lab = read_csv(root / "data" / "lab_market.csv")[:11]
    return [
        PageBreak(),
        Paragraph("1. Business and portfolio", H1),
        p("ARE is a self-managed REIT that owns, operates and develops laboratory and office "
          "campuses for life science and technology tenants. It concentrates assets in large "
          "\"Megacampus\" clusters, which produce about 80% of annual rental revenue. Greater "
          "Boston, San Diego and the San Francisco Bay Area dominate the portfolio."),
        table([["Market", "Annual rental revenue ($mm)", "Share", "Operating occupancy",
                "Cap rate assumed"]] +
              [[m["market"], f"{float(m['annual_rental_revenue_mm']):,.1f}",
                pct(float(m["annual_rental_revenue_mm"]) / total),
                pct(float(m["occupancy"])), pct(float(m["base_cap_rate"]), 2)] for m in market],
              note="Source: ARE 2Q26 supplemental. Cap rates are analyst estimates."),
        figure(root, "portfolio_by_market"),
        Paragraph("Tenant concentration and credit", H2),
        p("Large pharmaceutical companies anchor the tenant list, but about 43% of annual "
          "rental revenue comes from tenants that are neither investment grade nor large-cap "
          "public companies, and large-cap does not mean investment grade."),
        table([["Tenant", "Share of annual rental revenue", "Rating"]] +
              [[t["tenant"], pct(float(t["share_of_annual_rental_revenue"])), t["rating"]]
               for t in tenants]),
        Paragraph("2. Lab real estate market: supply and demand", H1),
        p("All three core clusters are heavily oversupplied after the 2021-23 development "
          "wave, and net absorption is flat to negative. No scenario assumes a market-driven "
          "recovery inside twelve months."),
        table([["Datapoint (broker or company)", "Value", "Period"]] +
              [[r["datapoint"], (pct(float(r["value"])) if r["unit"] == "%" else
                                 f"{float(r['value']):,.0f}k SF" if r["unit"] == "000 SF" else
                                 f"{float(r['value']):,.2f} {r['unit']}"), r["period"]]
               for r in lab],
              [WIDTH * 0.6, WIDTH * 0.22, WIDTH * 0.18],
              note="Definitions differ by broker: vacancy counts empty space; availability "
                   "adds occupied space being marketed. Figures are cited, not merged."),
        p("ARE's portfolio runs 8-12 percentage points above the market occupancy it measures "
          "for its own clusters. That is evidence of asset quality, not of market recovery."),
        Paragraph("Occupancy bridge embedded in the forecast", H2),
        *bullets([
            "About 1.4 million RSF of executed but unoccupied leases ($69mm of annual rent) "
            "commences by 2Q27.",
            "1.38 million RSF of key 2027 expirations ($100.5mm) leaves with downtime; the "
            "base case re-leases 45% inside the horizon at 80% of expiring rent.",
            "Novartis does not renew 255,000 RSF ($21mm) at 100 Technology Square in 2028.",
            "Base speculative leasing is 225,000 RSF a quarter at $40/RSF with four quarters "
            "of free rent.",
        ]),
        figure(root, "occupancy_forecast"),
    ]


def _funding_section(bundle, root):
    name = {"ipos": "Life science IPOs", "rd_growth": "US R&amp;D investment growth",
            "occupancy_change": "Occupancy change", "cash_noi_growth": "Cash same-property NOI"}
    rows = [["Driver", "Outcome", "Lag (yrs)", "n", "Pearson r", "Spearman", "95% interval",
             "r excl. 2025"]]
    for c in bundle["research"]:
        rows.append([name[c["driver"]], name[c["outcome"]], c["lag_years"], c["n"],
                     f"{c['pearson']:.2f}", f"{c['spearman']:.2f}",
                     f"{c['ci_low']:.2f} to {c['ci_high']:.2f}", f"{c['pearson_ex_2025']:.2f}"])
    return [
        Paragraph("3. Biotech financing and laboratory demand", H1),
        p("The transmission runs from capital raised, to tenant research budgets and hiring, "
          "to leasing, with management citing a 9-12 month lag. Recent funding has improved "
          "(US biopharma venture capital of $16.3bn and 13 IPOs in 1H26), but it is "
          "concentrated in large clinical-stage rounds while early-stage formation, the main "
          "source of new lab demand, remains weak. Only the bull case adds a demand response."),
        figure(root, "funding_and_fundamentals"),
        p("The table tests annual association between funding indicators and ARE's reported "
          "results at lags of zero to two years. No consistent long-run series for biotech "
          "venture funding, lab vacancy or leasing volume was available for redistribution, so "
          "IPO counts and R&amp;D investment serve as proxies and those three are discussed "
          "only with current cited datapoints."),
        table(rows, [WIDTH * w for w in (.2, .19, .07, .05, .1, .1, .17, .12)],
              note="Sources: Jay R. Ritter IPO data (Table 4g); FRED Y006RC1A027NBEA; ARE Forms "
                   "10-K. Bootstrap intervals resample years and ignore serial dependence."),
        p("IPO activity one year earlier moves with cash same-property NOI growth, and R&amp;D "
          "growth moves with it in the same year. Neither shows a dependable link with "
          "occupancy. With ten observations for NOI, twelve specifications tested, trending "
          "series and changing company definitions, these are descriptive associations. They "
          "do not show that funding causes operating results, and they are not used to set "
          "any forecast input."),
    ]


def _financial_section(bundle, root):
    base = bundle["results"]["revised"]["base"]
    years = base["years"]
    lines = (
        ("Total revenue (consolidated)", "rev", whole),
        ("Cash NOI, ARE share (2H only in 2026)", "noia", whole),
        ("Capitalised interest", "cint", whole), ("Interest expense", "iexp", whole),
        ("FFO as adjusted", "ffo", whole), ("FFO per share", "ffops", money),
        ("AFFO per share", "affops", money), ("Dividend per share", "dps", money),
        ("AFFO / dividends", "cov", lambda v: f"{v:.2f}x"), ("Occupancy, year end", "occ", pct),
        ("Net debt / EBITDA", "ndx", times),
        ("Unlevered free cash flow (2H only in 2026)", "ufcf", whole))
    span = range(2026, 2031)
    return [
        Paragraph("4. Financial performance and projections", H1),
        p("Five quarters of reported results (2Q25 to 2Q26) reconcile exactly from GAAP net "
          "income to Nareit FFO and FFO as adjusted. FFO per share as adjusted fell from $2.33 "
          "in 2Q25 to $1.73 in 2Q26, and the quarterly dividend was cut 45% to $0.72 in 4Q25."),
        table([["Base case ($mm unless stated)", *[f"{y}E" for y in span]]] +
              [[label, *[fmt(years[y][key]) for y in span]] for label, key, fmt in lines],
              [WIDTH * 0.4] + [WIDTH * 0.12] * 5,
              note="AFFO is analyst-defined; ARE does not report it. It deducts straight-line "
                   "rent, lease amortisation, realised venture gains, building improvements and "
                   "re-leasing costs; capitalised interest and lease-up costs are treated as "
                   "growth capital and are deducted in the DCF."),
        figure(root, "ffo_forecast"),
        Paragraph("Development pipeline and capital spending", H2),
        p("Completing the largely pre-leased 2027-28 group costs an estimated $650mm for about "
          "$85mm of incremental NOI, a yield on remaining cost above the cost of capital even "
          "though yields on total cost are well below original underwriting. Five projects "
          "under evaluation are the swing item: the base case pivots half to advanced "
          "technology use and the bear case pauses all of them. Sunk cost is excluded from "
          "the decision, and only remaining cost is deducted in NAV."),
        Paragraph("Balance sheet, dispositions and refinancing", H2),
        p("Senior notes of $10.9bn carry a 4.0% coupon and a 10.9-year average life; only "
          "$775mm matures through 2028. A $1.0bn 7.25% junior subordinated note was issued in "
          "August 2026 and is treated as debt in leverage and in both valuation bridges. "
          "Funding depends on asset sales and partial-interest sales, which remove income: "
          "pending and planned transactions are modelled separately, and ARE keeps only its "
          "remaining share. Real estate impairments were about $2.2bn across 2025 and $222mm "
          "in 2Q26."),
        figure(root, "debt_maturities"),
        figure(root, "leverage_forecast"),
    ]


def _valuation_section(bundle, root):
    base = bundle["results"]["revised"]["base"]
    inp = bundle["inputs"]["revised"]
    peers = bundle["peers"]
    d, n, ret = base["dcf"], base["nav"], base["returns"]
    price = ret["price"]
    reverse_rows = (
        ("Unlevered cost of capital", "implied_ku", lambda v: pct(v, 2)),
        ("Stabilised occupancy", "implied_stabilised_occupancy", pct),
        ("Terminal growth", "implied_terminal_growth", lambda v: pct(v, 2)),
        ("Change in market rents", "implied_rent_change", pct),
        ("NAV operating cap rate", "implied_cap_rate", lambda v: pct(v, 2)))
    bridge = (
        ("PV of 4Q26-2028 cash flows", d["pv_quarterly"]),
        ("PV of 2029-2033 cash flows", d["pv_annual"]),
        ("PV of terminal value", d["pv_terminal"]), ("Enterprise value", d["enterprise_value"]),
        ("Cash", d["cash"]), ("Non-real-estate investments after haircut", d["investments"]),
        ("Unsold land", d["land"]), ("Paused projects", d["paused_projects"]),
        ("Accrued construction", d["accrued_construction"]),
        ("Senior notes and credit line (market value)", -d["debt"]),
        ("Hybrid notes", -d["hybrid"]), ("Equity value", d["equity"]))
    cluster = bundle["property"]["base"]
    return [
        Paragraph("5. Valuation", H1),
        Paragraph("Discounted cash flow", H2),
        p("Unlevered free cash flow at ARE's share is discounted at an unlevered cost of "
          f"capital of {pct(d['ku'], 2)}: a {pct(inp.v('G05', 'base'), 2)} Treasury yield plus "
          f"an asset beta of {d['asset_beta']:.2f} times a {pct(inp.v('G06', 'base'))} equity "
          "risk premium. A REIT pays no entity-level tax, so no tax shield is applied. Flows "
          "are quarterly to 2028 and annual to 2033, with a Gordon terminal value at "
          f"{pct(d['g'])} growth, discounted on the same mid-year basis."),
        table([["Base DCF bridge", "$mm", "Per share"]] +
              [[label, whole(value), money(value / d["shares"])] for label, value in bridge],
              [WIDTH * 0.56, WIDTH * 0.22, WIDTH * 0.22],
              note="Debt at face instead of market value gives "
                   f"{money(d['per_share_debt_at_face'])} per share. The exit cap rate implied "
                   f"by the terminal value is {pct(d['implied_exit_cap'], 2)}."),
        figure(root, "dcf_sensitivity"),
        Paragraph("Net asset value", H2),
        p("Operating income, development, land, other investments and claims are valued "
          f"separately. The blended operating cap rate is {pct(n['cap_rate'], 2)}: cluster "
          "rates on Megacampus income and 9.0% on the 20% outside it. Development is counted "
          "only as undelivered income capitalised at a 100bp premium less remaining cost, so "
          "spent capital is not added again."),
        figure(root, "nav_breakdown"),
        CondPageBreak(2.4 * inch),
        Paragraph("Property-level cap rate valuation", H2),
        table([["Cluster", "Forward NOI ($mm)", "Effective cap rate", "Value ($mm)"]] +
              [[m["market"], whole(m["noi"]), pct(m["cap_rate"], 2), whole(m["value"])]
               for m in cluster["markets"]],
              note="Capitalising cluster by cluster gives NAV of "
                   f"{money(cluster['per_share'])} per share against {money(n['per_share'])} "
                   "with one blended rate. NOI is allocated by rent share because cluster NOI "
                   "is not disclosed."),
        CondPageBreak(2.4 * inch),
        Paragraph("Public comparables, P/FFO and P/AFFO", H2),
        table([["Company", "Price, 30 Sep 2026", "FY26 FFO midpoint", "P/FFO"]] +
              [[r["company"], money(r["price_usd"]), money(r["ffo_2026_mid"]), times(r["p_ffo"])]
               for r in peers["rows"]]),
        p(f"ARE trades {pct(-peers['are_discount'], 0)} below the peer median of "
          f"{times(peers['peer_median'])}. Applying the peer range to ARE gives "
          f"{money(peers['implied_low'], 0)} to {money(peers['implied_high'], 0)}, which "
          "overstates value because 2026 FFO still includes income that is about to fall and "
          "peers hold different assets (Healthpeak has medical office and senior housing; BXP "
          "and Kilroy are mainly office). On base next-twelve-month figures ARE trades at "
          f"{times(ret['p_ffo'])} FFO and {times(ret['p_affo'])} AFFO. Peer AFFO is not defined "
          "on a common basis and is not compared."),
        Paragraph("12-month target price", H2),
        p("The target is a market price, not an intrinsic value: forward FFO for 4Q27-3Q28 "
          "times 7.0x, 8.5x and 10.0x in bear, base and bull. The base return splits into "
          f"{pct(ret['attribution_operating'])} from earnings, "
          f"{pct(ret['attribution_multiple'])} from the multiple and "
          f"{pct(ret['attribution_dividend'])} from dividends."),
        CondPageBreak(2.4 * inch),
        Paragraph("Implied cap rate and reverse DCF", H2),
        table([[f"Value that reprices to {money(price)}", "Bear", "Base", "Bull"]] +
              [[label, *[fmt(bundle["reverse"]["revised"][s][key]) for s in SCENARIOS]]
               for label, key, fmt in reverse_rows],
              note="One variable at a time with all else unchanged. n/a: no value in the search "
                   "range reprices the share. These are consistency checks, not evidence of "
                   "what investors believe."),
        Paragraph("Reconciling the methods", H2),
        p("NAV capitalises today's contractual income at private-market rates. The DCF charges "
          "for the 2027-28 occupancy trough, all capital spending and a gradual recovery. The "
          "multiple prices falling FFO and high leverage. The three are reported side by side "
          "and not averaged. NAV depends least on a recovery; the DCF is the most exposed to "
          "long-run assumptions."),
    ]


def _scenario_section(bundle, root):
    inp = bundle["inputs"]["revised"]
    assumptions = (
        ("Leasing of other vacancy, 000 RSF a quarter", "L04", whole),
        ("2027 key space re-leased", "L19", pct), ("Renewal cash rent change", "L10", pct),
        ("Stabilised occupancy", "W01", pct),
        ("Cap rate shift", "W14", lambda v: f"{v * 1e4:+.0f}bp"),
        ("Remaining committed cost, $mm", "D09", whole),
        ("2027 capital recycling, $mm", "X12", whole),
        ("New senior note yield", "B03", lambda v: pct(v, 2)),
        ("Equity risk premium", "G06", pct))

    def deltas(row, keys):
        return [f"{row[k]:+.2f}" for k in keys]

    story = [
        Paragraph("6. Scenario analysis", H1),
        p("Scenarios move linked assumptions together: weak demand brings slower leasing, lower "
          "rents, longer downtime, more credit loss, wider cap rates, paused projects, smaller "
          "asset sales and a dividend cut. No probabilities are assigned."),
        table([["Assumption", "Bear", "Base", "Bull"]] +
              [[label, *[fmt(inp.v(key, s)) for s in SCENARIOS]]
               for label, key, fmt in assumptions]),
        table([["Move one group from base", "Bear DCF", "Bear NAV", "Bull DCF", "Bull NAV"]] +
              [[r["driver"], *deltas(r, ("bear_dcf", "bear_nav", "bull_dcf", "bull_nav"))]
               for r in bundle["attribution"]], note="Change in value per share, $."),
        table([["One-driver stress (base)", "DCF", "NAV", "Target", "2027E FFO"]] +
              [[r["shock"], *deltas(r, ("d_dcf", "d_nav", "d_target", "d_ffo_2027"))]
               for r in bundle["shocks"]],
              note="Change in $ per share. The borrowing stress raises Treasury and floating "
                   "rates together; NAV can rise because existing fixed-rate debt is worth less "
                   "while cap rates are held fixed, which flatters NAV in a real rate shock."),
    ]
    formats = {
        "Market rent change": lambda v: f"{v:+.0%}", "Borrowing cost change": lambda v: f"{v:+.1%}",
        "Vacant space value ($/RSF)": lambda v: f"${v:,.0f}",
        "Forward FFO change": lambda v: f"{v:+.1%}",
        "Stabilised occupancy": lambda v: f"{v:.0%}", "Cap rate shift": lambda v: f"{v:+.2%}",
        "Forward P/FFO": times,
    }
    for grid in bundle["grids"][1:]:
        rows = [[f"{grid['row_label']} / {grid['column_label'].lower()}",
                 *[formats[grid["column_label"]](c) for c in grid["columns"]]]]
        rows += [[formats[grid["row_label"]](label), *[money(v) for v in values]]
                 for label, values in zip(grid["rows"], grid["values"])]
        story += [CondPageBreak(1.9 * inch), Paragraph(f"{grid['name']} sensitivity", H2),
                  table(rows)]
    return story


def _catalyst_section():
    return [
        Paragraph("7. Catalysts", H1),
        p("As set out at the valuation date."),
        table([["Catalyst", "Window", "Supports base case if", "Undermines it if"],
               ["3Q26 results", "Late Oct 2026", "FFO at least $1.50; pending sales close",
                "FFO below $1.45; sales slip"],
               ["Investor Day and 2027 guidance", "2 Dec 2026", "FFO guide near $5.20",
                "FFO guide below $4.80"],
               ["Year-end occupancy and leverage", "Late Jan 2027",
                "Occupancy 86.2-87.8%, leverage at most 6.5x", "Leverage above 7x"],
               ["2027 key expirations", "2027", "45% or more backfilled", "Under 30% backfilled"],
               ["Early-stage biotech funding", "Quarterly", "Two or more quarters of recovery",
                "Renewed contraction"],
               ["Novartis space", "Before Mar 2028", "Backfill signed early",
                "No tenant at expiry"]],
              [WIDTH * w for w in (.27, .15, .3, .28)]),
        Paragraph("8. Downside risks", H1),
        *bullets([
            "<b>Oversupply persists.</b> Cluster vacancy near 30% keeps rents and concessions "
            "under pressure for years.",
            "<b>Funding and tenant credit.</b> Unrated and pre-revenue tenants can wind down; "
            "the bear case raises credit loss to 2.5% of rent a year.",
            "<b>Leverage and dividend.</b> Coverage below about 1.1x or leverage above about "
            "7.25x would threaten a further cut.",
            "<b>Capital recycling.</b> Sales at higher cap rates than assumed reduce both NAV "
            "and earnings, and delays raise borrowing.",
            "<b>Capitalisation roll-off.</b> More paused projects move interest and carry into "
            "expense.",
            "<b>Rates.</b> A higher Treasury yield raises the cost of capital and, for new "
            "debt, interest expense.",
            "<b>Obsolescence.</b> Research automation or conversion to non-laboratory uses "
            "could hold long-run demand below the 92% stabilised occupancy assumed.",
        ]),
    ]


def _closing_sections(bundle, root):
    res = bundle["results"]
    rv, up = res["revised"], res["update"]
    base = rv["base"]
    price = base["returns"]["price"]
    peers = bundle["peers"]
    measures = (
        ("DCF value per share", lambda r: r["dcf"]["per_share"]),
        ("NAV per share", lambda r: r["nav"]["per_share"]),
        ("12-month target price", lambda r: r["returns"]["target_price"]),
        ("2027E FFO per share", lambda r: r["years"][2027]["ffops"]))
    update_rows = [["Measure", "1 Oct base", "Update bear", "Update base", "Update bull"],
                   ["Share price", money(price),
                    *[money(up[s]["returns"]["price"]) for s in SCENARIOS]]]
    update_rows += [[label, money(get(rv["base"])), *[money(get(up[s])) for s in SCENARIOS]]
                    for label, get in measures]
    return [
        CondPageBreak(3.5 * inch),
        Paragraph("9. Changes from the original model", H1),
        p("The original workbook is reproduced by an independent Python implementation to "
          "within $0.0001 a share. An audit then made the corrections below, all using "
          "information available on 1 October 2026."),
        table([["Correction (applied alone)", "Base DCF", "Base NAV", "Base target"]] +
              [[r["title"], money(r["dcf"]["base"]), money(r["nav"]["base"]),
                money(r["target"]["base"])] for r in bundle["bridge"]],
              [WIDTH * 0.55, WIDTH * 0.15, WIDTH * 0.15, WIDTH * 0.15]),
        figure(root, "audit_bridge"),
        *bullets([
            "Peer prices dated on different days, including one derived from a price target, "
            "were replaced with 30 September closes. The discount to the peer median is "
            f"{pct(-peers['are_discount'], 0)}, not the 33% first reported.",
            "Reverse-valuation figures are now solved exactly; implied stabilised occupancy "
            "was previously a linear approximation.",
            "A presentation inconsistency was found: the original Annual sheet displays 2034 "
            "growth capital spending that differs from the figure its free cash flow uses. "
            "Values are unaffected.",
        ]),
        Paragraph("10. Subsequent developments (after the valuation date)", H1),
        p("This section uses information released after 1 October 2026. It does not restate "
          "the original view."),
        *bullets([
            "<b>3Q26 (26 October):</b> FFO as adjusted of $1.54 a share; operating occupancy "
            "87.1%; $637.9mm of real estate impairments and a net loss of $638.5mm.",
            "<b>Investor Day (2 December):</b> 2027 FFO guidance of $4.50-5.00 (midpoint $4.75, "
            "26% below 2026); year-end 2027 occupancy of 84-86%; same-property NOI down "
            "4.5-6.5%; 2026 disposition guidance cut from $1.9bn to $1.15bn.",
            "<b>7 December:</b> the $0.72 quarterly dividend was maintained; a co-chief "
            "operating officer's resignation and a new buyback authorisation were disclosed.",
        ]),
        table(update_rows, note="Updated inputs with the 16 December 2026 price and Treasury "
                                "yield; same starting balance sheet and discounting dates. Base "
                                "2027 interest includes a $104mm calibration to guidance that "
                                "the debt schedule does not explain."),
        p("Guidance fell below the $4.80 level identified as undermining the base case, so the "
          "original 2027 FFO forecast was too high. Updated base FFO and the target price fall "
          "accordingly. The DCF moves little because a lower Treasury yield offsets weaker "
          "near-term cash flow and the long-run occupancy assumption is unchanged, so it is "
          "the least tested of the three measures."),
        Paragraph("11. Conclusion", H1),
        p("At the valuation date ARE offered asset and cash-flow value above its price (NAV "
          f"{money(base['nav']['per_share'])}, DCF {money(base['dcf']['per_share'])}, price "
          f"{money(price)}) with a flat expected twelve-month return "
          f"({pct(base['returns']['total_return'])}). The case for owning it rests on a "
          "multi-year occupancy recovery that the evidence does not yet show. Events since "
          "then weaken the earnings path. The items to watch are the 2027 backfill, asset-sale "
          "execution, leverage and early-stage funding."),
        Paragraph("Limitations", H2),
        *bullets([
            "Cluster cap rates, land value, remaining development cost and several leasing "
            "inputs are estimates; few 2026 transaction cap rates are disclosed.",
            "The forecast starts from the 30 June 2026 balance sheet, and working capital is "
            "held flat.",
            "The equity beta of 1.2 is an assumption; a five-year monthly regression to August "
            "2026 gives about 1.15.",
            "Refinancing after 2028 is approximated from the 2028 interest rate.",
        ]),
        Paragraph("Sources", H2),
        p("ARE earnings releases, supplemental reports, Forms 10-K, 10-Q and 8-K (SEC EDGAR); "
          "Healthpeak, BXP and Kilroy releases; CBRE, Cushman &amp; Wakefield, Savills, JLL and "
          "Colliers life science market publications; J.P. Morgan, BioPharma Dive and TD Cowen "
          "funding summaries; FRED; Jay R. Ritter IPO data. The register with links is in "
          "data/sources.csv."),
        Spacer(1, 6),
        p(f"Model, code and data: <a href=\"{REPOSITORY}\" color=\"#1F4E9A\"><u>"
          "github.com/skamma21/Kammablogs: Alexandria Real Estate Equities Valuation</u></a>"),
    ]


def build(bundle: dict, root: Path) -> Path:
    path = root / "report" / "ARE_Equity_Research_Report.pdf"
    path.parent.mkdir(exist_ok=True)
    story = [*_summary_section(bundle, root), *_business_section(bundle, root),
             *_funding_section(bundle, root), *_financial_section(bundle, root),
             *_valuation_section(bundle, root), *_scenario_section(bundle, root),
             *_catalyst_section(), *_closing_sections(bundle, root)]
    document = SimpleDocTemplate(
        str(path), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        topMargin=0.72 * inch, bottomMargin=0.7 * inch, invariant=1,
        title="Alexandria Real Estate Equities: equity research report", author="Saharsh Kamma")
    document.build(story, onFirstPage=_decorate, onLaterPages=_decorate)
    return path
