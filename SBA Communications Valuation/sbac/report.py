"""Equity research report (PDF)."""
from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .model import ORIGINAL, debt_table, nav, value
from .analysis import with_corrections

PROJECT_URL = "https://github.com/skamma21/Kammablogs/tree/main/SBA%20Communications%20Valuation"
NAVY = colors.HexColor("#0B2A4D")
RULE = colors.HexColor("#C9D3DD")
SHADE = colors.HexColor("#EEF2F6")
WIDTH = 7.0 * inch


def _styles():
    base = getSampleStyleSheet()["BodyText"]
    body = ParagraphStyle("body", parent=base, fontName="Helvetica", fontSize=9.2, leading=12.4, spaceAfter=5)
    return {
        "body": body,
        "title": ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22,
                                textColor=NAVY, spaceAfter=2),
        "h1": ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=15,
                             textColor=NAVY, spaceBefore=8, spaceAfter=5),
        "h2": ParagraphStyle("h2", parent=body, fontName="Helvetica-Bold", fontSize=9.8, textColor=NAVY,
                             spaceBefore=4, spaceAfter=3),
        "bullet": ParagraphStyle("bullet", parent=body, leftIndent=11, bulletIndent=2, spaceAfter=3),
        "cell": ParagraphStyle("cell", parent=body, fontSize=8, leading=10, spaceAfter=0),
        "note": ParagraphStyle("note", parent=body, fontSize=7.4, leading=9.2, textColor=colors.HexColor("#555555")),
    }


def build_report(cfg: dict, results: dict, root: Path) -> Path:
    root = Path(root)
    out = root / "report" / "SBAC_Equity_Research.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    st = _styles()
    story = []

    base, bridge, comps = results["base"], results["bridge"], results["comps"]
    original = value(with_corrections(cfg, **ORIGINAL))
    original_nav = nav(with_corrections(cfg, **ORIGINAL))
    frame = base["forecast"]
    price = cfg["market"]["price"]
    scen, reverse, sens = results["scenarios"], results["reverse"], results["sensitivities"]
    implied = results["comps_implied"]
    debt = debt_table(cfg)

    def P(text, style="body"):
        story.append(Paragraph(text, st[style]))

    def H(text):
        story.append(CondPageBreak(1.4 * inch))
        story.append(Paragraph(text, st["h1"]))

    def bullets(items):
        for item in items:
            story.append(Paragraph(item, st["bullet"], bulletText="•"))

    def table(rows, widths, caption=None, wrap=False):
        if wrap:
            rows = [[Paragraph(str(c), st["cell"]) if i else c for c in row] for i, row in enumerate(rows)]
        t = Table(rows, colWidths=[w * inch for w in widths], repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), "Helvetica", 8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SHADE]),
            ("LINEBELOW", (0, -1), (-1, -1), 0.6, NAVY), ("ALIGN", (1, 0), (-1, -1), "LEFT" if wrap else "RIGHT"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
        block = [Paragraph(caption, st["h2"])] if caption else []
        story.append(KeepTogether(block + [t, Spacer(1, 7)]))

    def chart(name, caption, width=WIDTH):
        image = Image(str(root / "charts" / name))
        scale = width / image.imageWidth
        image.drawWidth, image.drawHeight = width, image.imageHeight * scale
        story.append(KeepTogether([Paragraph(caption, st["h2"]), image, Spacer(1, 6)]))

    money = lambda v: f"-${-v:,.2f}" if v < 0 else f"${v:,.2f}"
    pct = "{:.1%}".format
    mm = "{:,.0f}".format

    # ------------------------------------------------------------------ cover
    P("SBA Communications Corporation (NASDAQ: SBAC)", "title")
    P("Equity research | Telecommunications tower REITs | Valuation date: 7 October 2026 (official close)")
    P("Saharsh Kamma. Original pitch prepared with Julio Torrentos.", "note")
    table([["", "Original (7 Oct 2026)", "After model review"],
           ["Share price", money(price), money(price)],
           ["Intrinsic value per share (equity DCF)", money(original["intrinsic_value"]), money(base["intrinsic_value"])],
           ["Intrinsic upside", pct(original["upside"]), pct(base["upside"])],
           ["12-month forward value", money(original["forward_value"]), money(base["forward_value"])],
           ["12-month expected total return", pct(original["total_return"]), pct(base["total_return"])],
           ["Net asset value per share", money(original_nav), money(nav(cfg))],
           ["Comparables, central", money(implied.loc["central", "midpoint"]), money(implied.loc["central", "midpoint"])],
           ["Cost of equity", "{:.2%}".format(original["cost_of_equity"]), "{:.2%}".format(base["cost_of_equity"])],
           ["Rating", "BUY", "Positive, low conviction"]], [3.0, 1.6, 1.6])
    H("Summary")
    P(f"The original research rated SBAC a BUY with intrinsic value of {money(original['intrinsic_value'])} and a "
      f"12-month value of {money(original['forward_value'])}. A review of the model found three valuation errors: the "
      "terminal value was discounted half a year too far, stock-based compensation was never charged to equity "
      "holders, and the terminal year kept below-market coupons on debt that must eventually be refinanced. Corrected, "
      f"intrinsic value is {money(base['intrinsic_value'])}, {pct(base['upside'])} above the valuation-date price.")
    P("The direction of the original thesis holds: SBAC is modestly undervalued if its cost of equity is near 9.5% "
      "and U.S. leasing recovers after the Sprint and EchoStar churn. The margin of safety is thin. The market price "
      f"is consistent with a cost of equity of {reverse.loc['Cost of equity', 'market_implied']:.2%}, only "
      f"{(reverse.loc['Cost of equity', 'market_implied'] - base['cost_of_equity']) * 1e4:.0f}bp above the estimate "
      f"used here, and the bear case is worth {money(scen.loc['bear', 'intrinsic_value'])}.")
    chart("football_field.png", "Exhibit 1: Valuation ranges per share")
    story.append(PageBreak())

    # ------------------------------------------------------------------ thesis
    H("Investment thesis")
    P("The original thesis was that the market was capitalizing temporary churn as if it were permanent, while U.S. "
      "carriers continued to deploy mid-band 5G and international markets, particularly Latin America, offered "
      "further growth. Each leg is tested below.")
    table([["Original argument", "Evidence", "Assessment"],
           ["2026 churn is temporary",
            "2026 outlook removes about $55mm of Sprint consolidation revenue and $56mm of EchoStar revenue. Excluding "
            "both, U.S. organic growth is about 3.4%.",
            "Supported for Sprint and EchoStar. It does not rule out further consolidation churn."],
           ["Carrier mid-band spending supports leasing",
            "Reported 2026 capital plans: AT&T about $23-24bn, Verizon $16-16.5bn, T-Mobile about $10bn. SBAC guides "
            "to only $33-37mm of new U.S. leasing.",
            "Carrier capex is not tower revenue. Recovery from the 2026 trough is an assumption, not yet observed."],
           ["Latin America adds growth",
            "Millicom acquisition added about 7,100 sites (2025). International revenue is about 32% of the 2026 "
            "outlook; Brazil was 13.6% of 2025 site-leasing revenue.",
            "Adds revenue at lower margins with currency and consolidation risk; capitalized at a higher rate."],
           ["The market underprices SBAC",
            f"Price implies a {reverse.loc['Cost of equity', 'market_implied']:.2%} cost of equity or "
            f"{reverse.loc['US gross organic growth 2028-31E', 'market_implied']:.1%} U.S. gross organic growth "
            "against 5.05% assumed.",
            "Holds, with much less room than originally presented."]],
          [1.55, 3.0, 2.45], wrap=True)
    P("Most of the gap between value and price comes from the discount rate rather than from a differentiated "
      "operating forecast. In the original decomposition, above-consensus leasing added $7.47 per share, a more "
      "conservative refinancing rate removed $12.23 and the lower cost of equity added $23.31. The investment case "
      "is therefore mainly a view that the market is demanding too high a return.")

    # ------------------------------------------------------------------ business
    H("Business overview")
    P("SBA Communications is a real estate investment trust that owns and operates wireless communication "
      "infrastructure. At 30 June 2026 it held 46,390 sites, 17,362 in the United States and 29,028 "
      "internationally. Site leasing provides recurring revenue from antenna space leased to wireless carriers "
      "under multi-year contracts. Site development, a services business, provides consulting and construction and "
      "is cyclical.")
    table([["2025 share of total revenue", "T-Mobile", "AT&T", "Verizon", "Three carriers"],
           ["SBAC", "31.1%", "20.3%", "15.1%", "66.5%"]], [2.6, 1.0, 1.0, 1.0, 1.2],
          "Exhibit 2: Tenant concentration (2025 Form 10-K)")
    H("Tower leasing economics")
    P("A tower has largely fixed costs: ground rent, maintenance, property tax and monitoring. Adding a tenant or an "
      "amendment to an existing site adds revenue with little cost, so incremental margins are high. Domestic tower "
      "cash flow margin was 83.4% in the second quarter of 2026; the 2026 outlook implies about 69% internationally. "
      "U.S. leases typically carry fixed annual escalators (the 2026 bridge implies about 2.8%), and international "
      "escalators are often linked to local inflation. Net organic growth equals escalators plus new leases and "
      "amendments, less churn. About 71% of SBAC's towers sit on land it owns or controls for more than 20 years.")
    table([["Domestic bridge, $mm", "2026 outlook", "Model 2027E", "Model 2028E"],
           ["Escalators", "51.5", "51.0", "52.6"], ["New leases and amendments", "35.0", "34.6", "37.5"],
           ["Regular churn", "(22.5)", "(21.8)", "(22.5)"], ["Sprint churn", "(55.5)", "(10.0)", "0.0"],
           ["EchoStar churn", "(56.0)", "0.0", "0.0"]], [3.0, 1.3, 1.3, 1.3], "Exhibit 3: U.S. organic revenue bridge")

    H("Industry dynamics")
    bullets([
        "<b>Demand drivers.</b> Mobile data growth and fixed wireless access require capacity, met with additional "
        "spectrum and denser networks. New spectrum usually means new radios, which produces amendment revenue.",
        "<b>Spectrum pipeline.</b> An upper C-band auction expected in 2027 is the main identified source of a "
        "2028-2030 amendment cycle. Its timing and the deployment pace are uncertain.",
        "<b>Customer concentration.</b> Three U.S. carriers set the pace of leasing and negotiate master lease "
        "agreements. Consolidation removes overlapping sites, as after the Sprint merger.",
        "<b>Substitution.</b> Satellite direct-to-device service is a long-dated risk in rural coverage; it is not a "
        "substitute for dense urban capacity on current technology.",
        "<b>Rates.</b> Tower REITs are long-duration, leveraged assets. The 10-year Treasury yield was 5.28% on the "
        "valuation date.",
    ])

    H("Competitive positioning")
    rows = [["", "EV / EBITDA 2027E", "P / AFFO 2026E", "Dividend yield", "Net debt / 2026E EBITDA"]]
    for name, lev in zip(["SBAC", "AMT", "CCI"], ["6.4x", "4.9x", "6.4x"]):
        r = comps.loc[name]
        rows.append([name, f"{r['ev_ebitda_2027e']:.1f}x", f"{r['p_affo_2026e']:.1f}x", pct(r["dividend_yield"]), lev])
    table(rows, [1.4, 1.4, 1.4, 1.2, 1.6], "Exhibit 4: Public tower REIT comparables (7 October 2026)")
    table([["", "SBA Communications", "American Tower", "Crown Castle"],
           ["Business mix", "Towers and site development", "Towers plus U.S. data centers",
            "U.S. towers only after the May 2026 sale of fiber and small cells"],
           ["Geography", "U.S., Latin America, Africa", "Broad global portfolio", "United States"],
           ["Capital structure", "Higher leverage, secured tower securities and notes",
            "Lowest leverage of the three; large minority interests", "Leverage similar to SBAC"],
           ["Comparability", "", "EV includes minority interests; data centers support a different multiple",
            "Closest U.S. comparison; 2026 reflects a restructured business"]],
          [1.2, 1.9, 1.95, 1.95], "Exhibit 5: Differences that affect comparability", wrap=True)
    P("SBAC trades below the peer median. A 5% discount (range 0% to 10%) is retained because SBAC has the weakest "
      "2026-2027 AFFO per share path, higher leverage than American Tower and meaningful emerging-market exposure. "
      "Its margins and share repurchase record argue against a wider discount. With only two peers, comparables are "
      "a cross-check rather than a primary method.")

    # ------------------------------------------------------------------ projections
    H("Financial projections")
    years = [f"{y}E" for y in frame.index]

    def line(label, column, fmt=mm):
        return [label] + [fmt(v) for v in frame[column]]

    table([["$mm except per share"] + years,
           line("U.S. site leasing", "us_revenue"), line("International site leasing", "international_revenue"),
           line("Services", "services_revenue"), line("Total revenue", "total_revenue"),
           line("Tower cash flow", "tower_cash_flow"), line("Adjusted EBITDA", "adjusted_ebitda"),
           line("Net cash interest", "net_interest"), line("Cash taxes", "cash_taxes"),
           line("Maintenance capex", "maintenance_capex"), line("AFFO", "affo"),
           line("Discretionary capex", "discretionary_capex"), line("Stock-based compensation", "stock_compensation"),
           line("Net borrowing", "net_borrowing"), line("Equity cash flow", "equity_cash_flow"),
           line("AFFO per share ($)", "affo_per_share", "{:.2f}".format),
           line("Dividend per share ($)", "dividend_per_share", "{:.2f}".format),
           line("Average diluted shares (mm)", "average_shares", "{:.1f}".format)],
          [2.2] + [0.8] * 6, "Exhibit 6: Forecast (2026E equals the Q2-2026 outlook midpoint)")
    chart("revenue_ebitda.png", "Exhibit 7: Revenue and Adjusted EBITDA")
    P("Key assumptions: U.S. new leasing rises from 1.9% of revenue in 2026 to 2.4% by 2030; U.S. regular churn is "
      "1.2%; international churn falls from 5.4% in 2026 to 2.5% from 2028; currency depreciates 1.5% a year; "
      "leverage is held at 6.4x Adjusted EBITDA and residual cash funds buybacks. Gross U.S. organic growth averages "
      "5.05% in 2028-2031 and net organic growth 3.85%.")

    H("Capital expenditures, AFFO and dividend sustainability")
    P("Maintenance capex is small, about $70mm in 2026. Discretionary capex of roughly $450-470mm a year funds new "
      "towers (mainly international), augmentations and land purchases. AFFO deducts only maintenance capex, so it "
      "overstates distributable cash; the DCF also deducts discretionary capex and stock-based compensation.")
    d = frame.loc[2027]
    free = d["affo"] - d["discretionary_capex"] - d["stock_compensation"]
    P(f"The dividend is well covered. The 2027E dividend of about ${d['dividends']:,.0f}mm is "
      f"{d['dividends'] / d['affo']:.0%} of AFFO. AFFO less discretionary capex and stock-based compensation is "
      f"${free:,.0f}mm, which covers it without new borrowing. Buybacks in the forecast depend on borrowing to hold "
      "leverage; they are the first use of cash to fall if EBITDA or credit conditions weaken.")
    chart("affo_dividend.png", "Exhibit 8: AFFO and dividend per share")
    P("AFFO per share falls slightly in 2027 as low-coupon debt reprices, then grows as churn ends. Much of the "
      "later growth comes from a shrinking share count, which depends on repurchase prices and leverage capacity.")

    H("Balance sheet, refinancing and interest-rate exposure")
    total = debt["principal"].sum()
    near = debt[debt["repayment"] < 2029.5]["principal"].sum()
    coupon = (debt["principal"] * debt["coupon"]).sum() / total
    P(f"Pro forma debt is ${total:,.0f}mm at a weighted coupon of {coupon:.2%}, with net debt of "
      f"${total - cfg['capital']['cash']:,.0f}mm, about 6.4x Adjusted EBITDA (management target range 6.0-7.0x). "
      f"About ${near:,.0f}mm reaches its repayment date or maturity by mid-2029. Refinancing is modelled at "
      f"{base['refinancing_rate']:.2%} (10-year yield plus 82bp), above the 5.25% management assumed for the "
      "November 2026 tower securities. The instruments are fixed rate, so the exposure is to rates at refinancing "
      "rather than to near-term floating-rate resets.")
    chart("debt_maturities.png", "Exhibit 9: Debt by repayment or maturity year")
    cover = frame["adjusted_ebitda"] / frame["net_interest"]
    table([["", *years], ["Net interest ($mm)", *[mm(v) for v in frame["net_interest"]]],
           ["EBITDA / interest", *[f"{v:.1f}x" for v in cover]]], [2.2] + [0.8] * 6,
          "Exhibit 10: Interest cost and coverage")

    # ------------------------------------------------------------------ valuation
    H("Valuation methodology")
    P("<b>Equity DCF (primary).</b> Equity cash flow is AFFO less discretionary capex and stock-based compensation, "
      "plus the borrowing that holds leverage at 6.4x. It is discounted at the cost of equity, so net debt is not "
      "deducted again. Cash flows are discounted at mid-year from 30 June 2026, rolled to 7 October 2026 and reduced "
      "for the September dividend.")
    P(f"<b>Cost of equity.</b> 5.28% risk-free rate, 4.17% equity risk premium (Damodaran) and a beta of 1.008 "
      f"(60% SBAC regression beta of 1.009, 40% peer beta relevered for SBAC's debt) give "
      f"{base['cost_of_equity']:.2%}.")
    P(f"<b>Terminal value.</b> Gordon growth at 3.0%, with reinvestment required for growth above 1.5% at a 9% "
      f"return on new capital. The terminal value is {base['terminal_share']:.0%} of equity value.")
    table([["DCF bridge", "$mm"], ["Present value of 2H2026-2031E cash flows", mm(base["pv_explicit"])],
           ["Terminal value at end-2031", mm(base["terminal_value"])],
           ["Present value of terminal value", mm(base["pv_terminal"])],
           ["Equity value at 30 June 2026", mm(base["equity_value"])],
           ["Intrinsic value per share, 7 October 2026", money(base["intrinsic_value"])]], [3.6, 1.4])
    P(f"<b>12-month value.</b> Cash flows through June 2027 are removed and the remainder re-discounted on the "
      f"forward share count, giving {money(base['forward_value'])}. With {money(base['forward_dividends'])} of "
      f"dividends the expected total return is {pct(base['total_return'])}, compared with a "
      f"{base['cost_of_equity']:.1%} cost of equity.")
    H("Changes from the original model")
    chart("correction_bridge.png", "Exhibit 11: Original to reviewed intrinsic value")
    bullets([
        "<b>Terminal timing.</b> Explicit cash flows use mid-year discounting, so the Gordon value of flows starting "
        "in mid-2032 sits at end-2031 less half a year: 5.0 years from June 2026, not 5.5.",
        "<b>Stock-based compensation.</b> AFFO adds it back, and the original DCF neither deducted it nor reflected "
        "the resulting share dilution. It is now charged at the 2025 reported $75.7mm, growing 3%.",
        "<b>Terminal refinancing.</b> Debt still carrying below-market coupons in 2031 is repriced in the terminal "
        "cash flow.",
        "2025 AFFO was also corrected to the reported $1,381.4mm ($12.85 per share). This does not change value, "
        "because the forecast starts from 2026 guidance.",
    ])
    H("Other methods")
    P(f"<b>Net asset value</b> capitalizes next-twelve-month tower cash flow at 5.5% (U.S.) and 9.0% "
      f"(international), adds services, and deducts corporate overhead, stock compensation, net debt and minority "
      f"interest: {money(nav(cfg))} per share. The result depends heavily on the U.S. capitalization rate, for which "
      "transaction evidence is weak.")
    P(f"<b>Comparables</b> apply a 5% discount to the peer median: {money(implied.loc['central', 'ev_ebitda'])} on "
      f"EV/EBITDA 2027E and {money(implied.loc['central', 'p_affo'])} on P/AFFO 2026E.")
    P("<b>Precedent transactions</b> were screened and rejected as a valuation method. The U.S. tower deals with "
      "usable data are small rural portfolios struck at lower interest rates, and larger deals disclose no usable "
      "earnings figure.")
    labels = {"Cost of equity": "{:.2%}", "Terminal growth": "{:.2%}", "Refinancing rate": "{:.2%}"}
    table([["Single variable that justifies $170.38", "Model", "Market-implied"]]
          + [[name, labels.get(name, "{:.2%}").format(r["model"]), labels.get(name, "{:.2%}").format(r["market_implied"])]
             for name, r in reverse.iterrows()], [3.6, 1.2, 1.4], "Exhibit 12: Reverse DCF")

    # ------------------------------------------------------------------ sensitivities
    H("Sensitivity and scenario analysis")
    chart("sensitivity_ke_growth.png", "Exhibit 13: Intrinsic value by cost of equity and terminal growth")

    def grid_table(frame_, caption, corner, rfmt, cfmt):
        rows_ = [[corner] + [cfmt(c) for c in frame_.columns]]
        rows_ += [[rfmt(i)] + [money(v) for v in row] for i, row in zip(frame_.index, frame_.values)]
        table(rows_, [2.0] + [1.0] * frame_.shape[1], caption)

    grid_table(sens["leasing_refinancing"], "Exhibit 14: U.S. new leasing and refinancing rate",
               "Leasing change \\ rate", "{:+.1%}".format, "{:.2%}".format)
    grid_table(sens["churn_international"], "Exhibit 15: Churn and international organic growth",
               "Churn change \\ intl.", "{:+.2%}".format, "{:+.0%}".format)
    grid_table(sens["nav_cap_rates"], "Exhibit 16: NAV by capitalization rate", "U.S. \\ international",
               "{:.2%}".format, "{:.1%}".format)
    m = sens["multiples"]
    table([["P / AFFO 2026E", "Value", "EV / EBITDA 2027E", "Value"]]
          + [[f"{r.p_affo_multiple:.0f}x", money(r.value_p_affo), f"{r.ev_ebitda_multiple:.0f}x",
              money(r.value_ev_ebitda)] for r in m.itertuples()], [1.5, 1.2, 1.5, 1.2],
          "Exhibit 17: Valuation multiples")
    table([["", "Bear", "Base", "Bull"],
           ["U.S. new-lease rate change", "-1.05pp", "0", "+0.50pp"], ["Churn change", "+0.30pp", "0", "-0.20pp"],
           ["International organic change", "-1.0pp", "0", "+0.5pp"],
           ["Refinancing rate", "7.00%", "6.10%", "5.50%"], ["Terminal growth", "2.50%", "3.00%", "3.25%"],
           ["Cost of equity", *["{:.2%}".format(v) for v in scen["cost_of_equity"]]],
           ["Intrinsic value", *[money(v) for v in scen["intrinsic_value"]]],
           ["12-month total return", *[pct(v) for v in scen["total_return"]]]],
          [2.8, 1.2, 1.2, 1.2], "Exhibit 18: Scenarios")
    table([["Additional U.S. revenue lost in 2028 ($mm)", "Intrinsic value", "Change"]]
          + [[mm(i), money(r["intrinsic_value"]), money(r["change"])] for i, r in results["stress"].iterrows()],
          [3.6, 1.3, 1.1], "Exhibit 19: Tenant loss stress")

    # ------------------------------------------------------------------ catalysts and risks
    H("Investment catalysts")
    bullets([
        "Fourth-quarter 2026 results and the 2027 outlook: evidence that U.S. new leasing has passed its trough.",
        "End of Sprint churn and a decline in Brazilian consolidation churn during 2027.",
        "Refinancing of 2027 maturities at or below the modelled 6.10%.",
        "Upper C-band auction and early carrier deployment plans.",
        "Recovery on the EchoStar claim (not included in value) or renewed strategic interest in the company.",
    ])
    H("Downside risks")
    table([["Risk", "Why it matters", "Signal to watch"],
           ["Higher required return", "Largest value driver; +50bp removes more than $10 per share", "10-year yield, sector beta"],
           ["Weak U.S. leasing", "Price is consistent with about "
            f"{reverse.loc['US gross organic growth 2028-31E', 'market_implied']:.1%} gross organic growth",
            "New-lease dollars each quarter"],
           ["Refinancing cost", "6.4x leverage and low coupons make AFFO sensitive", "Pricing of new issuance"],
           ["Carrier consolidation or default", "Three customers provide 66.5% of revenue", "M&A, MLA renewals"],
           ["International and currency", "Lower margins, Brazil consolidation, depreciation", "Churn, BRL"],
           ["Technology substitution", "Affects terminal growth", "Satellite direct-to-device capability"]],
          [1.7, 3.4, 1.9], wrap=True)

    # ------------------------------------------------------------------ subsequent events
    H("Events after the valuation date (not reflected in any figure above)")
    bullets([
        "<b>2 November 2026, third-quarter results.</b> 2026 AFFO per share outlook of $12.15-12.37 and Adjusted "
        "EBITDA of $1,918-1,928mm. The company reported repurchasing 1.7mm shares for $300mm at an average of "
        "$179.68 in the quarter.",
        "<b>Portfolio exits.</b> The same release reported the sale of the towers in Chile and Ecuador on "
        "10 September 2026 and an agreement to sell those in Peru. The Chile and Ecuador sale preceded the valuation "
        "date but was not incorporated in the original model.",
        "<b>9 November 2026.</b> A $2.0bn term loan (Term SOFR plus 0.750-1.375%, maturing November 2029) was "
        "announced, with $1.165bn to repay the 2021-1C tower securities. This replaces fixed-rate debt with "
        "floating-rate debt and adds interest-rate exposure.",
    ])
    P("These events should be incorporated in a new valuation with a new date and market inputs. No updated price "
      "target is given here.")

    H("Investment conclusion")
    P(f"On the valuation date SBAC offered {pct(base['upside'])} intrinsic upside and a "
      f"{pct(base['total_return'])} expected 12-month total return. The original BUY is directionally defensible "
      "because the expected return exceeds the cost of equity and the dividend is well covered. Conviction is low: "
      "the value rests on the discount rate and on a leasing recovery not yet visible, and a 50bp change in cost of "
      "equity is enough to eliminate the upside. An investor requiring a 10% margin of safety would hold rather than "
      "buy at $170.38.")
    table([["The view would weaken if", "Threshold"],
           ["Cost of equity", f"above {reverse.loc['Cost of equity', 'market_implied']:.2%}"],
           ["Refinancing rate", f"above {reverse.loc['Refinancing rate', 'market_implied']:.2%}"],
           ["U.S. gross organic growth, 2028-31E",
            f"below {reverse.loc['US gross organic growth 2028-31E', 'market_implied']:.1%}"]], [3.6, 2.0])

    H("Sources and limitations")
    for source in [
        'SBA Communications, <link href="https://www.sec.gov/Archives/edgar/data/0001034054/000119312526330639/d154311dex991.htm" color="#0B2A4D">second-quarter 2026 results (8-K, 3 August 2026)</link>',
        'SBA Communications, <link href="https://www.sec.gov/Archives/edgar/data/1034054/000103405426000002/sbac-20251231x10k.htm" color="#0B2A4D">Form 10-K for 2025</link> and 2025 Annual Report',
        'SBA Communications, <link href="https://www.sec.gov/Archives/edgar/data/1034054/000119312526443666/d185668dex991.htm" color="#0B2A4D">third-quarter 2026 results</link> and <link href="https://www.sec.gov/Archives/edgar/data/1034054/000119312526452559/d165122d8k.htm" color="#0B2A4D">8-K of 9 November 2026</link> (subsequent events only)',
        'U.S. Department of the Treasury, daily par yield curve; Damodaran Online, implied equity risk premium',
        'American Tower and Crown Castle second-quarter 2026 releases; MarketScreener consensus; Yahoo Finance and StockAnalysis prices',
        'Carrier capital plans from trade-press reporting; consensus AFFO proxy from a single published broker note (Raymond James, 5 October 2026)',
    ]:
        story.append(Paragraph(source, st["bullet"], bulletText="•"))
    P("Limitations: betas were not re-estimated in this review; peer forward AFFO estimates were not available; "
      "the consensus proxy rests on one broker; pro forma cash of $570mm comes from the earnings call (the filing "
      "roll-forward gives $581.6mm); the EchoStar claim and edge-computing options are not valued.", "note")
    P("This is independent student research for educational purposes. It is not investment advice or an offer to "
      "buy or sell any security.", "note")
    story.append(Spacer(1, 8))
    P(f'Model, code and data: <link href="{PROJECT_URL}" color="#0B2A4D"><u>{PROJECT_URL}</u></link>')

    def footer(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.line(0.75 * inch, 0.62 * inch, 7.75 * inch, 0.62 * inch)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(NAVY)
        canvas.drawString(0.75 * inch, 0.47 * inch, "SBA Communications (SBAC) | Valuation date 7 October 2026")
        canvas.drawRightString(7.75 * inch, 0.47 * inch, str(doc.page))
        canvas.restoreState()

    document = SimpleDocTemplate(str(out), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                                 topMargin=0.65 * inch, bottomMargin=0.85 * inch,
                                 title="SBA Communications (SBAC) Equity Research", author="Saharsh Kamma",
                                 invariant=1)
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    return out
