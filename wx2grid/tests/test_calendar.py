import pandas as pd
from wx2grid.calendar import slice_year, drop_leap_day

def test_drop_leap_day():
    idx = pd.date_range("2020-02-28", periods=48, freq="H", tz="UTC")
    s = pd.Series(range(len(idx)), index=idx)
    out = drop_leap_day(s)
    assert not ((out.index.month == 2) & (out.index.day == 29)).any()

def test_slice_year_bounds():
    idx = pd.date_range("2019-12-31", periods=48, freq="H", tz="UTC")
    s = pd.Series(range(len(idx)), index=idx)
    y2020 = slice_year(s, 2020)
    assert y2020.index.min().year == 2020
    assert y2020.index.max().year == 2020
