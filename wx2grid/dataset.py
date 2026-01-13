from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import pandas as pd


REQUIRED_ASSET_COLS = {"carrier", "region"}


@dataclass(frozen=True)
class Dataset:
    """
    Canonical container for wx2grid.

    p_max_pu: columns are asset IDs, index is tz-aware DateTimeIndex (UTC recommended).
    assets: index is asset IDs, with at least columns: carrier, region, (optional) weight.
    """
    p_max_pu: pd.DataFrame
    assets: pd.DataFrame

    @staticmethod
    def from_pmaxpu(p_max_pu: pd.DataFrame, assets: pd.DataFrame, tz: str = "UTC") -> "Dataset":
        if not isinstance(p_max_pu.index, pd.DatetimeIndex):
            raise TypeError("p_max_pu must have a DatetimeIndex")
        if p_max_pu.index.tz is None:
            # enforce tz-aware
            p_max_pu = p_max_pu.tz_localize(tz)
        else:
            p_max_pu = p_max_pu.tz_convert(tz)

        # assets checks
        if assets.index.name is None:
            assets = assets.copy()
            assets.index.name = "asset"
        missing = REQUIRED_ASSET_COLS - set(assets.columns)
        if missing:
            raise ValueError(f"assets missing required columns: {sorted(missing)}")

        # align
        cols_missing_in_assets = set(p_max_pu.columns) - set(assets.index)
        if cols_missing_in_assets:
            raise ValueError(f"p_max_pu has columns not in assets index: {sorted(cols_missing_in_assets)[:10]}...")

        assets = assets.loc[p_max_pu.columns].copy()
        if "weight" not in assets.columns:
            assets["weight"] = 1.0

        # basic regularity check (don’t be too strict in v0.1)
        if p_max_pu.index.has_duplicates:
            raise ValueError("p_max_pu index has duplicates")

        return Dataset(p_max_pu=p_max_pu, assets=assets)

    def years(self) -> list[int]:
        return sorted(self.p_max_pu.index.year.unique().tolist())

    def aggregate(self, by: tuple[str, ...] = ("region", "carrier")) -> pd.DataFrame:
        """
        Weighted aggregation to time × group. Group labels are tuples in columns.
        """
        a = self.assets
        w = a["weight"].astype(float)

        # group key for each asset
        keys = a[list(by)].astype(str).agg("|".join, axis=1)

        # weighted average per group: sum(w*x)/sum(w)
        xw = self.p_max_pu.mul(w, axis=1)
        num = xw.groupby(keys, axis=1).sum()
        den = w.groupby(keys).sum()
        out = num.div(den, axis=1)

        # make columns a MultiIndex to keep structure
        mi = pd.MultiIndex.from_tuples([tuple(k.split("|")) for k in out.columns], names=list(by))
        out.columns = mi
        return out
