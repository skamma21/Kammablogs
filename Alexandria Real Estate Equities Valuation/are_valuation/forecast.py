"""Quarterly (3Q26-4Q28) and annual (2029-2034) operating and financing forecast.

The line items mirror the ForecastQ and Annual sheets of the Excel model so the
two implementations can be reconciled line by line. Units are $ millions and
thousands of rentable square feet unless stated.
"""
from __future__ import annotations

from .inputs import Inputs

N = 10  # forecast quarters


def _sum(q: list[dict], key: str, first: int, last: int) -> float:
    return sum(q[i][key] for i in range(first, last + 1))


def quarterly(inp: Inputs, s: str) -> list[dict]:
    """Return 11 quarter records: index 0 is the 2Q26 actual, 1-10 are forecasts."""
    a = lambda key: inp.v(key, s)  # noqa: E731
    h, t = inp.h, inp.t
    tm = lambda key, i: t[key][i - 1]  # noqa: E731
    oprsf0 = h[65] - h[66]
    debt = inp.debt

    d = dict(
        oprsf=oprsf0, sno_rem=a("L01"), occ=h[64] * oprsf0, rrc=(h[96] - a("L44") + a("L45")) * 4,
        cum_gesc=0, cum_gsno=0, cum_gdev=0, cum_gspec=0, cum_gkrel=0, cum_kexpr=0, cum_nkl=0,
        cum_nks=0, cum_dsp=0, cumburn=0, cnoi=h[96], sln=0, sl=h[48], rnoi=h[95], ropx=h[8],
        rev=h[7], cint=h[57], maturing_1=debt[0]["face"], maturing_2=debt[1]["face"],
        newn=0, hyb=0, line=h[85], ncip=0, nci=h[56], gain=10.3, ffo=h[40], dps=h[67],
        cash=h[74], ebitda=h[60] / 4, nd=h[61], invb=h[79], hybb=0,
        cash_at_book=h[74],
    )
    d["vac"] = d["oprsf"] - d["occ"]
    d["rrg"] = d["rrc"]
    d["debt"] = sum(b["face"] for b in debt) + d["line"]
    d["eq"] = h[89] + h[90] + h[88]
    d["netre"] = d["debt"] + d["eq"] - d["invb"] - d["cash"]
    long_debt = sum(b["face"] for b in debt[2:])
    q = [d]

    for i in range(1, N + 1):
        p, c = q[i - 1], {"idx": i}
        q.append(c)

        # Occupancy
        c["oprsf"] = (p["oprsf"] + a("D02") * tm("dev_a", i) + a("D05") * tm("dev_b", i)
                      - a("X18") * tm("vacsold", i))
        c["sno_c"] = a("L01") * tm("sno", i)
        c["sno_rem"] = p["sno_rem"] - c["sno_c"]
        c["dva"] = a("D02") * a("D03") * tm("dev_a", i)
        c["dvb"] = a("D05") * a("D06") * tm("dev_b", i)
        c["spec"] = (min(a("L04"), max(0, p["oprsf"] - p["occ"] - p["sno_rem"]))
                     if i > a("L06") else 0)
        c["k26r"] = a("L12") * a("L14") * (i == 1 + a("L15"))
        c["k27r"] = a("L17") * a("L19") * (i == 3 + a("L20"))
        c["k28r"] = a("L22") * a("L24") * (i == 7 + a("L25"))
        c["kexp"] = a("L12") * tm("key26", i) + a("L17") * tm("key27", i) + a("L22") * tm("key28", i)
        c["nkexp"] = tm("nk_rsf", i)
        c["nkren"] = c["nkexp"] * a("L09")
        c["nkvac"] = c["nkexp"] - c["nkren"] + (a("L48") if i <= 2 else 0)
        c["occ"] = min(c["oprsf"], p["occ"] + c["sno_c"] + c["dva"] + c["dvb"] + c["spec"]
                       + c["k26r"] + c["k27r"] + c["k28r"] - c["kexp"] - c["nkvac"])
        c["vac"] = c["oprsf"] - c["occ"]
        c["occp"] = c["occ"] / c["oprsf"]
        c["occs"] = (c["occ"] + c["sno_rem"]) / c["oprsf"]

        # Cash rent run-rate
        lag = lambda offset, key: tm(key, i - offset) if i - offset >= 1 else 0  # noqa: E731
        lagq = lambda offset, key: q[i - offset][key] if i - offset >= 1 else 0  # noqa: E731
        free = int(a("L07"))
        c["esc"] = p["rrc"] * a("L27") / 4
        c["snoc"] = a("L02") * lag(int(a("L03")), "sno")
        c["dvac"] = a("D01") * lag(int(a("D07")), "dev_a")
        c["dvbc"] = a("D04") * lag(int(a("D07")), "dev_b")
        c["burn"] = a("D08") * tm("burn", i)
        c["specc"] = a("L05") / 1000 * lagq(free, "spec")
        c["krelc"] = (a("L13") / a("L12") * a("L16") * lagq(free, "k26r")
                      + a("L18") / a("L17") * a("L21") * lagq(free, "k27r")
                      + a("L23") / a("L22") * a("L26") * lagq(free, "k28r"))
        c["kexpr"] = -(a("L13") * tm("key26", i) + a("L18") * tm("key27", i)
                       + a("L23") * tm("key28", i))
        c["nkl"] = -c["nkvac"] * tm("nk_rate", i) / 1000
        c["nks"] = c["nkren"] * tm("nk_rate", i) / 1000 * a("L10")
        programme = a("X12") * tm("prog27", i) + a("X16") * tm("prog28", i)
        c["dsp"] = -(a("X05") * tm("fabian", i) + a("X02") * tm(f"hfs|{s.title()}", i)
                     + programme * (1 - a("X13") - a("X15")) * a("X14"))
        c["rrc"] = p["rrc"] + sum(c[k] for k in (
            "esc", "snoc", "dvac", "dvbc", "burn", "specc", "krelc", "kexpr", "nkl", "nks", "dsp"))

        # GAAP (commencement basis) run-rate
        c["gesc"] = p["rrg"] * a("L27") / 4
        c["gsno"] = a("L02") * tm("sno", i)
        c["gdev"] = a("D01") * tm("dev_a", i) + a("D04") * tm("dev_b", i)
        c["gspec"] = a("L05") / 1000 * c["spec"]
        c["gkrel"] = (a("L13") / a("L12") * a("L16") * c["k26r"]
                      + a("L18") / a("L17") * a("L21") * c["k27r"]
                      + a("L23") / a("L22") * a("L26") * c["k28r"])
        c["rrg"] = p["rrg"] + sum(c[k] for k in (
            "gesc", "gsno", "gdev", "gspec", "gkrel", "kexpr", "nkl", "nks", "dsp"))
        for name, source in (("gesc", "gesc"), ("gsno", "gsno"), ("gdev", "gdev"),
                             ("gspec", "gspec"), ("gkrel", "gkrel"), ("kexpr", "kexpr"),
                             ("nkl", "nkl"), ("nks", "nks"), ("dsp", "dsp")):
            c[f"cum_{name}"] = p[f"cum_{name}"] + c[source]
        c["cumburn"] = p["cumburn"] + c["burn"]

        # Revenue, expenses, NOI
        c["vcar"] = a("L29") * (c["vac"] - q[0]["vac"]) / 1000 / 4
        c["crd"] = a("L28") * c["rrc"] / 4
        c["cnoi"] = c["rrc"] / 4 - c["vcar"] - c["crd"]
        c["sll"] = max(a("L33"), a("L31") - a("L32") * (i - 1) - c["cumburn"] / 4)
        c["sln"] = (c["rrg"] - (c["rrc"] - c["cumburn"])) / 4
        c["amz"] = max(a("L36"), a("L34") - a("L35") * (i - 1))
        c["sl"] = c["sll"] + c["sln"]
        c["rnoi"] = c["cnoi"] + c["sl"] + c["amz"]
        c["ropx"] = (a("L46") * c["occ"] + a("L47") * c["oprsf"] + a("L29") * c["vac"]) / 1000 / 4
        c["rent"] = c["rnoi"] + c["ropx"]
        c["oth"] = a("L30")
        c["rev"] = c["rent"] + c["oth"]

        # Capitalisation
        c["basis"] = a("D20") if i == 1 else a("D21") if i == 2 else a("D22") if i <= 6 else a("D23")
        cap_rate = inp.options.get("capitalisation_rate_2027", h[59]) if i > 2 else h[59]
        c["cint"] = c["basis"] * 1000 * cap_rate / 4
        c["ccar"] = c["basis"] * 1000 * a("D26") / 4
        c["ecar"] = max(0, a("D25") - c["basis"]) * a("D27") * a("D26") * 1000 / 4

        # Debt and interest on beginning balances
        c["maturing_1"] = p["maturing_1"] * (1 - tm("b1mat", i))
        c["maturing_2"] = p["maturing_2"] * (1 - tm("b2mat", i))
        c["matur"] = p["maturing_1"] * tm("b1mat", i) + p["maturing_2"] * tm("b2mat", i)
        c["tout"] = p["line"] - a("B08") if p["line"] > a("B07") else 0
        c["newn"] = p["newn"] + c["tout"]
        hybrid_face = inp.options.get("hybrid_face", 1000)
        c["hyb"] = p["hyb"] + hybrid_face * tm("hyb", i)
        c["hybn"] = hybrid_face * tm("hyb", i) * (1 - a("B05"))
        coupon = (p["maturing_1"] * debt[0]["coupon"] + p["maturing_2"] * debt[1]["coupon"]
                  + sum(b["face"] * b["coupon"] for b in debt[2:]))
        hybrid_interest = c["hyb"] * a("B04") / 4 * (a("B10") if i == 1 else 1)
        c["gint"] = (coupon / 4 + p["newn"] * a("B03") / 4 + c["tout"] * a("B03") / 8 + p["line"] * (a("B01") + a("B02")) / 4
                     + hybrid_interest + a("L42")
                     + (inp.options.get("interest_calibration", 0) / 4 if i > 2 else 0))
        c["iexp"] = c["gint"] - c["cint"]

        # FFO
        c["ncip"] = p["ncip"] + a("X09") * a("X10") * tm(f"part|{s.title()}", i) * a("X11") \
            + programme * a("X13") * a("X14")
        c["nci"] = a("L37") * c["rnoi"] + c["ncip"] / 4
        c["gna"] = a("W09") if i <= 2 else a("W10") / 4 if i <= 6 else a("W10") * (1 + a("W11")) / 4
        c["gain"] = a("W12") if i <= 2 else a("W13") / 4
        c["tax"] = a("B09") / 4
        c["ffo"] = (c["rnoi"] + c["oth"] + a("L38") - c["gna"] - c["iexp"] - a("L39") - c["nci"]
                    - c["tax"] + c["gain"] - a("L40") - c["ecar"])
        c["sh"] = a("G02") + a("G04") * i
        c["ffops"] = c["ffo"] / c["sh"]
        stub = h[26]
        loss = 3.3 if i == 1 else 0
        c["ni"] = c["ffo"] + c["nci"] - a("W19") - stub - loss
        c["nic"] = c["ni"] - (c["nci"] - a("W20") * a("W19"))

        # Recurring cash
        c["bimp"] = a("L43") * c["occ"] / 1000 / 4
        c["rti"] = c["nkren"] * a("L11") / 1000
        c["kti"] = (c["k26r"] + c["k27r"] + c["k28r"]) * a("L08") / 1000
        c["lti"] = c["spec"] * a("L08") / 1000
        own = 1 - a("L37")
        c["affo"] = (c["ffo"] - c["gain"] - own * (c["sl"] + c["amz"]) + a("L41") + a("L42")
                     - own * (c["bimp"] + c["rti"] + c["kti"]))
        c["affops"] = c["affo"] / c["sh"]
        c["affos"] = c["affo"] - own * c["lti"] - c["cint"] - c["ccar"]
        c["dps"] = a("V01") if i <= 3 else a("V02") if i <= 6 else a("V03")
        c["div"] = c["dps"] * (a("G03") + a("G04") * i)
        c["cov"] = c["affo"] / c["div"]

        # Cash flow, sales, balance sheet
        c["cons"] = (a("D09") * tm("commit", i)
                     + (a("D29") if i <= 2 else a("D30") if i <= 6 else a("D31"))
                     + (0 if i <= 2 else a("D11") / 4 if i <= 6 else a("D12") / 4))
        c["capx"] = sum(c[k] for k in ("cons", "cint", "ccar", "bimp", "rti", "kti", "lti"))
        jv = a("X09") * a("X10") * tm(f"part|{s.title()}", i)
        pending = a("X01") * tm(f"hfs|{s.title()}", i)
        process = a("X07") * a("X08") * tm(f"inproc|{s.title()}", i)
        c["dgr"] = a("X04") * tm("fabian", i) + pending + process + jv + programme
        c["dpt"] = jv + programme * a("X13")
        c["dland"] = (a("X04") * a("X06") * tm("fabian", i) + pending * a("X03") + process
                      + programme * a("X15"))
        c["dout"] = (c["dgr"] - c["dpt"]) * (1 - a("X17"))
        c["dprt"] = c["dpt"] * (1 - a("X17"))
        c["ncid"] = c["nci"] - a("L37") * (c["bimp"] + c["rti"] + c["kti"] + c["lti"])
        c["cfo"] = (c["ni"] + a("W19") + a("L39") + stub - c["sl"] - c["amz"] + a("L41")
                    + a("L42") + loss)
        c["cfpre"] = (c["cfo"] - c["capx"] + c["dout"] + c["dprt"] - c["div"] - c["ncid"]
                      + c["hybn"] - c["matur"] + c["tout"])
        c["avail"] = p["cash"] + c["cfpre"] - a("B06")
        c["line"] = max(0, p["line"] - c["avail"])
        c["cash"] = a("B06") + max(0, c["avail"] - p["line"])
        c["debt"] = c["maturing_1"] + c["maturing_2"] + long_debt + c["newn"] + c["line"]
        c["netre"] = (p["netre"] + c["capx"] - c["dout"] - (a("W19") + a("L39") + stub)
                      + c["sl"] + c["amz"] - a("L42") - loss)
        c["invb"] = p["invb"]
        c["hybb"] = p["hybb"] + c["hybn"]
        c["eq"] = p["eq"] + c["ni"] + a("L41") - c["div"] - c["ncid"] + c["dprt"]
        c["bsck"] = c["netre"] + c["invb"] + c["cash"] - c["debt"] - c["hybb"] - c["eq"]

        # Credit metrics
        c["ebitda"] = c["rnoi"] + c["oth"] - c["gna"] + c["gain"] + a("L41") + a("L38") - c["ecar"]
        c["nd"] = c["debt"] + c["hyb"] - c["cash"]
        c["ndx"] = c["nd"] / (c["ebitda"] * 4)
        c["ndx50"] = (c["nd"] - c["hyb"] * 0.5) / (c["ebitda"] * 4)
        c["fcc"] = c["ebitda"] / (c["gint"] - a("L42"))
        c["liq"] = c["cash"] + 5000 - c["line"]

        # Unlevered free cash flow, ARE share
        c["noia"] = c["cnoi"] * own - c["ncip"] / 4
        c["capa"] = c["cons"] + c["cint"] + c["ccar"] + own * (c["bimp"] + c["rti"] + c["kti"] + c["lti"])
        c["dspa"] = c["dout"] + c["dprt"]
        c["ufcf"] = (c["noia"] + c["oth"] + a("L38") - c["gna"] - c["tax"] - c["ecar"]
                     - c["capa"] + c["dspa"])
    return q


def annual(inp: Inputs, s: str, q: list[dict]) -> dict[int, dict]:
    """Calendar 2026-2034. 2026 cash-flow lines cover the second half only."""
    a = lambda key: inp.v(key, s)  # noqa: E731
    h = inp.h
    hist = inp.hist
    own = 1 - a("L37")
    years: dict[int, dict] = {}
    spans = {2026: (1, 2), 2027: (3, 6), 2028: (7, 10)}

    for year, (first, last) in spans.items():
        total = lambda key: _sum(q, key, first, last)  # noqa: E731,B023
        y = years[year] = {}
        y["occ"] = q[last]["occp"]
        for name, key in (("noia", "noia"), ("oth", "oth"), ("gna", "gna"), ("ecar", "ecar"),
                          ("dsp", "dspa"), ("ufcf", "ufcf"), ("gain", "gain"), ("cint", "cint"),
                          ("iexp", "iexp"), ("ffo", "ffo"), ("ffops", "ffops"), ("affo", "affo"),
                          ("dps", "dps"), ("div", "div"), ("rev", "rev")):
            y[name] = total(key)
        y["core"], y["five"], y["ndev"], y["ssg"] = y["noia"], 0, 0, 0
        y["gcap"] = total("cons") + total("cint") + total("ccar")
        y["rcap"] = total("capa") - y["gcap"]
        y["cashint"] = total("gint") - a("L42") * (last - first + 1)
        y["sh"] = sum(q[i]["sh"] for i in range(first, last + 1)) / (last - first + 1)
        y["nd"] = q[last]["nd"]
        y["ebitda"] = q[last]["ebitda"] * 4
        if year == 2026:
            prior = {k: sum(float(hist[r][c]) for c in ("1Q26", "2Q26"))
                     for k, r in (("rev_i", 5), ("rev_o", 6), ("ffo", 40), ("ffops", 43), ("dps", 67))}
            y["rev"] += prior["rev_i"] + prior["rev_o"]
            y["ffo"] += prior["ffo"]
            y["ffops"] += prior["ffops"]
            y["dps"] += prior["dps"]

    previous = years[2028]
    for year in range(2029, 2035):
        y = years[year] = {}
        terminal = year == 2034
        y["occ"] = previous["occ"] + a("W02") * (a("W01") - previous["occ"])
        y["ssg"] = (inp.v("G11", s) if terminal
                    else a({2029: "W03", 2030: "W04", 2031: "W05", 2032: "W06", 2033: "W07"}[year]))
        base_core = q[N]["noia"] * 4 if year == 2029 else previous["core"]
        y["core"] = base_core * (1 + y["ssg"]) * y["occ"] / previous["occ"]
        y["five"] = {2029: a("D14"), 2030: a("D15")}.get(year, a("D16"))
        y["ndev"] = 0 if year < 2031 else previous["ndev"] * (1 + y["ssg"]) + a("D33") * a("D34")
        y["noia"] = y["core"] + y["five"] + y["ndev"]
        y["rev"] = previous["rev"] * y["noia"] / previous["noia"]
        y["oth"] = a("L30") * 4
        y["gna"] = previous["gna"] * (1 + a("W11"))
        y["ecar"] = previous["ecar"] * (1 - a("D28"))
        y["rcap"] = a("W08") * y["occ"] * q[N]["oprsf"] / 1000 * own
        y["gcap"] = a("W21") if terminal else (
            a("D32") + a("D24") * 1000 * a("D26") + (a("D33") if year <= 2032 else 0)
            + (a("D13") if year == 2029 else 0))
        y["dsp"] = 0
        y["ufcf"] = (y["noia"] + y["oth"] + a("L38") * 4 - y["gna"] - a("B09") - y["ecar"]
                     - y["rcap"] - y["gcap"] + y["dsp"])
        y["gain"] = a("W13")
        y["cint"] = a("D24") * 1000 * inp.options.get("capitalisation_rate_2027", h[59])
        y["cashint"] = previous["nd"] * (q[N]["gint"] - a("L42")) * 4 / q[N]["nd"]
        y["iexp"] = y["cashint"] + a("L42") * 4 - y["cint"]
        y["sh"] = previous["sh"] + 4 * a("G04")
        y["ffo"] = (y["noia"] + y["oth"] + a("L38") * 4 - y["gna"] - y["iexp"] - a("L39") * 4
                    - a("B09") + y["gain"] - a("L40") * 4 - y["ecar"])
        y["ffops"] = y["ffo"] / y["sh"]
        y["affo"] = y["ffo"] - y["gain"] + a("L41") * 4 + a("L42") * 4 - y["rcap"]
        y["dps"] = a("V04")
        y["div"] = y["dps"] * (y["sh"] - a("G02") + a("G03"))
        y["nd"] = previous["nd"] - (y["ufcf"] - y["cashint"] - y["div"] + y["gain"])
        y["ebitda"] = y["noia"] / own + y["oth"] - y["gna"] + y["gain"] + a("L41") * 4 \
            + a("L38") * 4 - y["ecar"]
        previous = y

    for y in years.values():
        y["affops"] = y["affo"] / y["sh"]
        y["ndx"] = y["nd"] / y["ebitda"]
        y["cov"] = y["affo"] / y["div"]
    return years
