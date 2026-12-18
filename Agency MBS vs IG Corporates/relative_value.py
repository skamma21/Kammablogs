"""One-year agency MBS and IG return comparison, September 2026.
Replication from the scenario inputs in the valuation workbooks.
Rates and returns in decimals. Spread shocks in basis points.
"""
import numpy as np
from scipy.stats import norm, t
from scipy.optimize import brentq

# Unchanged, modest decline, sharp decline, rise
treasury = np.array([0, -100, -200, 100]) / 10000
cpr = np.array([.0504775894711982, .0671900271528696,
                .106267228748465, .0449136044067034])
duration = 6 * cpr[0] / cpr
dy = treasury + np.array([0, 0, 4, 4]) / 10000
drag = .5 * np.maximum(cpr - cpr[0], 0) * (.0578 - (.0466 + treasury))
mbs = .0578 - duration * dy - drag

def corporate(extra_bp=0):
    shock = np.array([0, -5, 50, 15 + extra_bp]) / 10000
    default = np.array([.003, .0025, .007, .004])
    recovery = np.array([.60, .62, .45, .55])
    dy_ig = treasury + shock
    return .0546 - default * (1 - recovery) - 7.70 * dy_ig + 51.5 * dy_ig**2

def weights(dist):
    cuts = dist.cdf([.052, .062, .072])
    return np.diff([0, *cuts, 1])[[2, 1, 0, 3]]

scale = .00877013698630137
cases = {'Base': norm(.0671, .007532), 'Student t': t(5, .0671, .007532),
         'Hawkish': norm(.0683, scale), 'Dovish': norm(.0666, scale)}

def moments(p, returns):
    mean = p @ returns
    return mean, np.sqrt(p @ (returns - mean)**2)

if __name__ == '__main__':
    ig = corporate()
    print('Scenario MBS, IG (%) and base contribution (bp)')
    print(np.c_[100*mbs, 100*ig, weights(cases['Base'])*(ig-mbs)*10000])
    print('Case | MBS mean, SD | IG mean, SD (%) | IG lead (bp) | extra widening to tie (bp)')
    for name, dist in cases.items():
        p = weights(dist)
        gap = lambda bp: p @ (corporate(bp) - mbs) * 10000
        tie = brentq(gap, 0, 100)
        print(name, *np.round([100*x for r in [mbs,ig] for x in moments(p,r)]
                             + [gap(0),tie], 4))
