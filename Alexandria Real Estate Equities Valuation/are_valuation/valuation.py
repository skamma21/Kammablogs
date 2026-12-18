"""DCF, net asset value, multiples, implied cap rate, reverse DCF and 12-month return."""
from __future__ import annotations

from .forecast import annual, quarterly
from .inputs import SCENARIOS, Inputs

VALUATION_QUARTER = 1   # 3Q26 closes before the 1 October 2026 valuation date
TARGET_QUARTER = 5      # 3Q27 closes before the 1 October 2027 target date
ANNUAL_TIMES = {2029: 2.75, 2030: 3.75, 2031: 4.75, 2032: 5.75, 2033: 6.75}


# --------------------------------------------------------------------- debt
def bond_value(face: float, coupon: float, rate: float, years: float) -> float:
    if years <= 0:
        return 0.0
    discount = (1 + rate) ** -years
    return face * coupon * (1 - discount) / rate + face * discount


def calibrated_spread(inp: Inputs) -> float:
    """Spread over the 10-year Treasury that reproduces the disclosed 6/30/26 fair value."""
    target = inp.options["fair_value_630"]
    ust = inp.options["ust_630"]
    low, high = 0.0, 0.06
    for _ in range(80):
        mid = (low + high) / 2
        value = sum(bond_value(b["face"], b["coupon"], ust + mid, b["years"] + 0.25)
                    for b in inp.debt)
        low, high = (mid, high) if value > target else (low, mid)
    return mid


def notes_market_value(inp: Inputs, s: str, elapsed: float = 0.0, retired: tuple = ()) -> float:
    spread = inp.v("G09", s)
    if inp.options["debt_method"] == "tranches":
        scenario_shift = spread - inp.v("G09", "base")
        spread = calibrated_spread(inp) + scenario_shift
    rate = inp.v("G05", s) + spread
    return sum(bond_value(b["face"], b["coupon"], rate, b["years"] - elapsed)
               for k, b in enumerate(inp.debt) if k not in retired)


def debt_claim(inp: Inputs, s: str, q: list[dict], at: int) -> float:
    """Notes plus revolver at market value (or face when option G10 is zero)."""
    c = q[at]
    face = c["debt"]
    if inp.v("G10", s) != 1:
        return face
    retired = tuple(k for k, key in enumerate(("maturing_1", "maturing_2")) if c[key] == 0)
    return notes_market_value(inp, s, 0.0 if at == VALUATION_QUARTER else 1.0, retired) \
        + c["newn"] + c["line"]


# ---------------------------------------------------------------------- DCF
def cost_of_capital(inp: Inputs, s: str, q: list[dict]) -> dict:
    a = lambda key: inp.v(key, s)  # noqa: E731
    equity = a("G01") * a("G02")
    net_debt = q[VALUATION_QUARTER]["nd"]
    beta = (a("G07") * equity + a("G08") * net_debt) / (equity + net_debt)
    ku = a("G05") + beta * a("G06") + a("G13")
    return {"equity_market_value": equity, "net_debt": net_debt, "asset_beta": beta,
            "ku": ku, "g": a("G11")}


def _quarter_time(i: int) -> float:
    return (i - 1.5) / 4


def terminal_time(inp: Inputs) -> float:
    return 6.75 if inp.options["tv_mid_year"] else 7.25


def bridge_items(inp: Inputs, s: str, q: list[dict]) -> dict:
    """Assets and claims outside the forecast cash flows."""
    a = lambda key: inp.v(key, s)  # noqa: E731
    sold_land = sum(c["dland"] for c in q[1:])
    items = {
        "investments": q[VALUATION_QUARTER]["invb"] * (1 - a("X22")),
        "land": max(0, a("X19") - sold_land) * a("X20"),
        "paused_projects": a("D17") * a("D18") * a("D19"),
        "accrued_construction": -inp.options.get("accrued_construction", 0) if inp.options["claims"] else 0,
    }
    items["other"] = items["investments"] + items["land"] + items["paused_projects"] \
        + items["accrued_construction"]
    return items


def dcf(inp: Inputs, s: str, q: list[dict] | None = None, years: dict | None = None,
        ku: float | None = None, g: float | None = None) -> dict:
    q = q or quarterly(inp, s)
    years = years or annual(inp, s, q)
    cc = cost_of_capital(inp, s, q)
    ku = cc["ku"] if ku is None else ku
    g = cc["g"] if g is None else g
    items = bridge_items(inp, s, q)
    t_term = terminal_time(inp)

    def present_value(shift: float, first: int) -> tuple[float, float, float]:
        explicit_q = sum(q[i]["ufcf"] * (1 + ku) ** -(_quarter_time(i) - shift)
                         for i in range(first, 11))
        explicit_a = sum(years[y]["ufcf"] * (1 + ku) ** -(t - shift)
                         for y, t in ANNUAL_TIMES.items())
        tv = years[2034]["ufcf"] / (ku - g)
        return explicit_q, explicit_a, tv * (1 + ku) ** -(t_term - shift)

    pv_q, pv_a, pv_tv = present_value(0.0, VALUATION_QUARTER + 1)
    ev = pv_q + pv_a + pv_tv
    cash = q[VALUATION_QUARTER]["cash"]
    debt = debt_claim(inp, s, q, VALUATION_QUARTER)
    hybrid = q[VALUATION_QUARTER]["hyb"]
    equity = ev + cash + items["other"] - debt - hybrid
    shares = q[VALUATION_QUARTER]["sh"]

    t_pv = present_value(1.0, TARGET_QUARTER + 1)
    target_equity = (sum(t_pv) + q[TARGET_QUARTER]["cash"] + items["other"]
                     - debt_claim(inp, s, q, TARGET_QUARTER) - q[TARGET_QUARTER]["hyb"])
    return {
        **cc, "ku": ku, "g": g, "pv_quarterly": pv_q, "pv_annual": pv_a, "pv_terminal": pv_tv,
        "enterprise_value": ev, "terminal_share": pv_tv / ev,
        "terminal_value": years[2034]["ufcf"] / (ku - g),
        "implied_exit_cap": years[2034]["noia"] / (years[2034]["ufcf"] / (ku - g)),
        "cash": cash, "debt": debt, "debt_face": q[VALUATION_QUARTER]["debt"], "hybrid": hybrid,
        **items, "equity": equity, "shares": shares, "per_share": equity / shares,
        "per_share_debt_at_face": (equity + debt - q[VALUATION_QUARTER]["debt"]) / shares,
        "per_share_target": target_equity / q[TARGET_QUARTER]["sh"],
    }


# ---------------------------------------------------------------------- NAV
def market_cap_rate(inp: Inputs, s: str) -> float:
    total = sum(float(m["annual_rental_revenue_mm"]) for m in inp.market)
    core = sum(float(m["annual_rental_revenue_mm"]) * float(m["base_cap_rate"])
               for m in inp.market) / total
    if inp.options["nav_noncore"]:
        share = inp.options["noncore_share"]
        core = (1 - share) * core + share * inp.options["noncore_cap_rate"]
    return core + inp.v("W14", s)


def nav(inp: Inputs, s: str, q: list[dict] | None = None, at: int = VALUATION_QUARTER,
        cap_shift: float = 0.0) -> dict:
    q = q or quarterly(inp, s)
    a = lambda key: inp.v(key, s)  # noqa: E731
    c, own = q[at], 1 - a("L37")
    target = at == TARGET_QUARTER
    cap = market_cap_rate(inp, s) + cap_shift

    in_place = (c["rrg"] - 4 * c["vcar"] - 4 * c["crd"]) * own - c["ncip"]
    signed = c["sno_rem"] / a("L01") * a("L02") * (1 - a("W18")) * own
    known_2028 = a("L23") * (1 - a("L24") * a("L26"))
    known_2027 = 0 if target else a("L18") * (1 - a("L19") * a("L21"))
    vacates = -(known_2027 + known_2028) * own
    vacated_rsf = a("L22") * (1 - a("L24")) + (0 if target else a("L17") * (1 - a("L19")))
    noi = in_place + signed + vacates

    operating = noi / cap + vacated_rsf * a("W15") / 1000 * own
    vacant = c["vac"] * a("W15") / 1000 * own
    delivered = lambda key: sum(inp.t[key][:at])  # noqa: E731
    pipeline_noi = (a("D01") * (1 - delivered("dev_a")) + a("D04") * (1 - delivered("dev_b"))) * own
    remaining_cost = a("D09") * (1 - delivered("commit"))
    development = pipeline_noi / (cap + a("W16")) - remaining_cost
    near_capex = a("D11") / 4 if target else a("D11")
    five = a("D16") / (cap + a("W16")) - (near_capex + a("D12") + a("D13"))

    items = bridge_items(inp, s, q)
    gross = (operating + vacant + development + five + items["paused_projects"] + items["land"]
             + items["investments"] + c["cash"])
    debt = debt_claim(inp, s, q, at)
    gna_drag = -(a("W10") * inp.options.get("gna_capitalised_share", 1.0)) / cap \
        if inp.options["nav_gna"] else 0
    liabilities = -inp.options.get("net_working_liabilities", 0) if inp.options["claims"] else 0
    equity = gross - debt - c["hyb"] + gna_drag + liabilities
    other = equity - operating
    return {
        "cap_rate": cap, "in_place_noi": in_place, "signed_noi": signed, "known_vacates": vacates,
        "forward_noi": noi, "operating_portfolio": operating, "vacant_space": vacant,
        "development": development, "five_projects": five,
        "paused_projects": items["paused_projects"], "land": items["land"],
        "investments": items["investments"], "cash": c["cash"], "gross_asset_value": gross,
        "debt": debt, "hybrid": c["hyb"], "capitalised_gna": gna_drag,
        "working_liabilities": liabilities, "equity": equity, "shares": c["sh"],
        "per_share": equity / c["sh"],
        "implied_cap_rate": noi / (inp.v("G01", s) * c["sh"] - other),
    }


# ------------------------------------------------------ multiples and return
def forward_sum(q: list[dict], key: str, start: int) -> float:
    return sum(q[i][key] for i in range(start, start + 4))


def returns(inp: Inputs, s: str, q: list[dict] | None = None) -> dict:
    q = q or quarterly(inp, s)
    a = lambda key: inp.v(key, s)  # noqa: E731
    price = a("G01")
    ffo_entry = forward_sum(q, "ffops", 2)
    affo_entry = forward_sum(q, "affops", 2)
    ffo_target = forward_sum(q, "ffops", 6)
    affo_target = forward_sum(q, "affops", 6)
    target = a("W17") * ffo_target
    dividends = forward_sum(q, "dps", 2)
    entry_multiple = price / ffo_entry
    return {
        "price": price, "ntm_ffo": ffo_entry, "ntm_affo": affo_entry,
        "p_ffo": entry_multiple, "p_affo": price / affo_entry,
        "target_ffo": ffo_target, "target_affo": affo_target, "target_multiple": a("W17"),
        "target_price": target, "target_p_affo": target / affo_target,
        "dividends": dividends, "price_return": target / price - 1,
        "dividend_yield": dividends / price, "total_return": (target - price + dividends) / price,
        "coverage": forward_sum(q, "affo", 2) / forward_sum(q, "div", 2),
        "min_coverage": min(c["cov"] for c in q[1:]),
        "peak_leverage": max(c["ndx"] for c in q[1:]),
        "leverage_4q26": q[2]["ndx"], "min_liquidity": min(c["liq"] for c in q[1:]),
        "attribution_operating": (ffo_target - ffo_entry) * entry_multiple / price,
        "attribution_multiple": (a("W17") - entry_multiple) * ffo_target / price,
        "attribution_dividend": dividends / price,
    }


def run(inp: Inputs, scenario: str) -> dict:
    q = quarterly(inp, scenario)
    years = annual(inp, scenario, q)
    return {
        "quarters": q, "years": years, "dcf": dcf(inp, scenario, q, years),
        "nav": nav(inp, scenario, q), "nav_target": nav(inp, scenario, q, TARGET_QUARTER),
        "returns": returns(inp, scenario, q),
    }


def run_all(inp: Inputs) -> dict:
    return {s: run(inp, s) for s in SCENARIOS}


# ------------------------------------------------------------------- reverse
def solve(function, target: float, low: float, high: float) -> float | None:
    """Bisection for a monotonic function; None when the target is not bracketed."""
    f_low, f_high = function(low) - target, function(high) - target
    if f_low * f_high > 0:
        return None
    for _ in range(70):
        mid = (low + high) / 2
        f_mid = function(mid) - target
        if f_low * f_mid <= 0:
            high = mid
        else:
            low, f_low = mid, f_mid
    return mid


def reverse(inp: Inputs, scenario: str = "base") -> dict:
    """The single-variable changes that each reconcile value with the market price."""
    price = inp.v("G01", scenario)
    q = quarterly(inp, scenario)
    years = annual(inp, scenario, q)

    def value_with(key: str, value: float) -> float:
        trial = inp.copy()
        trial.set(key, value, scenario)
        return dcf(trial, scenario)["per_share"]

    def rent_shock(shock: float) -> float:
        return dcf(shocked(inp, "rent", shock), scenario)["per_share"]

    nav_base = nav(inp, scenario, q)
    return {
        "price": price,
        "implied_ku": solve(lambda k: dcf(inp, scenario, q, years, ku=k)["per_share"],
                            price, 0.055, 0.20),
        "implied_stabilised_occupancy": solve(lambda v: value_with("W01", v), price, 0.40, 1.0),
        "implied_terminal_growth": solve(lambda v: dcf(inp, scenario, q, years, g=v)["per_share"],
                                         price, -0.10, dcf(inp, scenario, q, years)["ku"] - 0.01),
        "implied_rent_change": solve(rent_shock, price, -0.6, 0.6),
        "implied_cap_rate": nav_base["implied_cap_rate"],
    }


def shocked(inp: Inputs, driver: str, amount: float) -> Inputs:
    """A copy of the inputs with one economic driver moved."""
    trial = inp.copy()
    scale = {
        "rent": ("L02", "L05", "L13", "L18", "L23", "D01", "D04"),
        "construction": ("D09", "D11", "D12", "D13", "D29", "D30", "D31", "D32"),
        "asset_sales": ("X01", "X04", "X07", "X09", "X12", "X16"),
    }
    if driver in scale:
        for key in scale[driver]:
            for s in SCENARIOS:
                trial.a[key][s] *= 1 + amount
        if driver == "rent":
            for s in SCENARIOS:
                trial.h[96] = inp.h[96] * (1 + amount)
    elif driver == "borrowing":
        # Treasury, floating and new-issue rates move together.
        for key in ("G05", "B01", "B03"):
            for s in SCENARIOS:
                trial.a[key][s] += amount
    elif driver == "delay":
        steps = int(amount)
        for key in ("sno", "dev_a", "dev_b"):
            weights = trial.t[key]
            moved = [0.0] * len(weights)
            for k, w in enumerate(weights):
                moved[min(k + steps, len(weights) - 1)] += w
            trial.t[key] = moved
    else:
        raise ValueError(driver)
    return trial
