from __future__ import annotations
import pandas as pd

from wx2grid.dataset import Dataset
from wx2grid.calendar import slice_year, drop_leap_day
from wx2grid.metrics.weather import (
    mean_cf, p05_cf, ramp_p95_down, longest_lull_hours, count_lulls_over
)


def run_weather_year_metrics(
    ds: Dataset,
    thresholds: tuple[float, ...] = (0.10,),
    seasons: tuple[str, ...] = ("DJF", "JJA"),
    drop_leap: bool = True,
) -> pd.DataFrame:
    """
    Returns tidy table with columns:
      year, region, carrier, metric, value
    """
    agg = ds.aggregate(by=("region", "carrier"))
    if drop_leap:
        agg = drop_leap_day(agg)

    records: list[dict] = []

    for year in ds.years():
        y = slice_year(agg, year)
        if y.empty:
            continue

        # iterate groups (region, carrier)
        for (region, carrier) in y.columns:
            s = y[(region, carrier)].dropna()

            records.append({"year": year, "region": region, "carrier": carrier, "metric": "mean_annual", "value": mean_cf(s)})
            records.append({"year": year, "region": region, "carrier": carrier, "metric": "ramp_p95_down", "value": ramp_p95_down(s)})

            for season in seasons:
                records.append({"year": year, "region": region, "carrier": carrier, "metric": f"mean_{season}", "value": mean_cf(s.loc[s.index[season_mask(s.index, season)]] )})
                records.append({"year": year, "region": region, "carrier": carrier, "metric": f"p05_{season}", "value": p05_cf(s.loc[s.index[season_mask(s.index, season)]] )})

            for thr in thresholds:
                # focus lulls on DJF by default in v0.1
                records.append({
                    "year": year, "region": region, "carrier": carrier,
                    "metric": f"longest_lull_DJF_thr{thr:.2f}",
                    "value": longest_lull_hours(s, thr=thr, season="DJF", min_hours=1),
                })
                records.append({
                    "year": year, "region": region, "carrier": carrier,
                    "metric": f"count_lulls_DJF_thr{thr:.2f}_ge48h",
                    "value": count_lulls_over(s, thr=thr, season="DJF", min_duration_h=48),
                })

    return pd.DataFrame.from_records(records)
