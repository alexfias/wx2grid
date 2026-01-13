from __future__ import annotations
import pandas as pd


def slice_year(df: pd.DataFrame | pd.Series, year: int) -> pd.DataFrame | pd.Series:
    """
    Slice [year-01-01, year+1-01-01) in the df's timezone.
    """
    tz = df.index.tz
    start = pd.Timestamp(f"{year}-01-01", tz=tz)
    end = pd.Timestamp(f"{year+1}-01-01", tz=tz)
    return df.loc[(df.index >= start) & (df.index < end)]


def season_mask(index: pd.DatetimeIndex, season: str) -> pd.Series:
    """
    Meteorological seasons:
      DJF: Dec-Jan-Feb
      MAM: Mar-Apr-May
      JJA: Jun-Jul-Aug
      SON: Sep-Oct-Nov

    Note: DJF includes Dec of the SAME calendar year. For within-year slicing,
    you typically compute DJF on the year-sliced data; this means Dec belongs to that year.
    That’s fine as long as you’re consistent and document it.
    """
    season = season.upper()
    m = index.month
    if season == "DJF":
        return (m == 12) | (m == 1) | (m == 2)
    if season == "MAM":
        return (m >= 3) & (m <= 5)
    if season == "JJA":
        return (m >= 6) & (m <= 8)
    if season == "SON":
        return (m >= 9) & (m <= 11)
    raise ValueError(f"Unknown season: {season}")


def drop_leap_day(df: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    mask = ~((df.index.month == 2) & (df.index.day == 29))
    return df.loc[mask]
