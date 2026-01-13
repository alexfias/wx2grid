import pandas as pd
from wx2grid.metrics.event import find_events_below

def test_find_events_below_basic():
    idx = pd.date_range("2000-01-01", periods=10, freq="H", tz="UTC")
    x = pd.Series([0.2,0.05,0.04,0.03,0.2,0.2,0.08,0.07,0.2,0.2], index=idx)
    ev = find_events_below(x, thr=0.1, min_hours=2)
    assert len(ev) == 2
    assert int(ev["duration_h"].max()) == 3
