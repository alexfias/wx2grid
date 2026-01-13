from __future__ import annotations
import numpy as np
import pandas as pd

from wx2grid.calendar import season_mask
from wx2grid.metrics.event import find_events_below


def mean_cf(x: pd.Series) -> float:
    return float(x.mean())


def p05_cf(x: pd.Series) -> float:
    return float(np.nanquantile(x.to_numpy(), 0.05))


def ramp_p95_down(x: pd.Series) -> float:
    dx = x.diff()
    # down ramps are negative; take 5th percentile (most negative) and return magnitude
    q05 = float(np.nanquantile(dx.to_numpy()[1:], 0.05))
    return float(-q05)


def longest_lull_hours(x: pd.Series, thr: float, season: str | None = None, min_hours: int = 1) -> int:
    if season is not None:
        m = season_mask(x.index, season)
        x = x.loc[m]
    ev = find_events_below(x, thr=thr, min_hours=min_hours)
    if ev.empty:
        return 0
    return int(ev["duration_h"].max())


def count_lulls_over(x: pd.Series, thr: float, season: str | None, min_duration_h: int) -> int:
    if season is not None:
        x = x.loc[season_mask(x.index, season)]
    ev = find_events_below(x, thr=thr, min_hours=min_duration_h)
    return int(len(ev))
