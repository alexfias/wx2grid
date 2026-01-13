from __future__ import annotations
import pandas as pd
import numpy as np


def find_events_below(
    x: pd.Series,
    thr: float,
    min_hours: int = 1,
    join_gaps: int = 0,
) -> pd.DataFrame:
    """
    Find contiguous events where x < thr.
    join_gaps: allow short gaps (in hours) inside an event (useful for noisy thresholds)

    Returns DataFrame with start, end, duration_h, min_value, mean_value, deficit.
    deficit = sum(max(0, thr - x)) over event (unit: "p.u. hours").
    """
    if not isinstance(x.index, pd.DatetimeIndex):
        raise TypeError("x must have DatetimeIndex")
    if x.empty:
        return pd.DataFrame(columns=["start", "end", "duration_h", "min_value", "mean_value", "deficit"])

    # boolean low mask
    low = (x < thr).astype(int)

    # If join_gaps > 0: fill short 0-runs between 1s
    if join_gaps > 0:
        # identify runs of zeros and fill if run length <= join_gaps
        vals = low.to_numpy()
        n = len(vals)
        i = 0
        while i < n:
            if vals[i] == 0:
                j = i
                while j < n and vals[j] == 0:
                    j += 1
                run_len = j - i
                left_is_one = (i - 1 >= 0 and vals[i - 1] == 1)
                right_is_one = (j < n and vals[j] == 1)
                if left_is_one and right_is_one and run_len <= join_gaps:
                    vals[i:j] = 1
                i = j
            else:
                i += 1
        low = pd.Series(vals, index=x.index)

    # find event boundaries in low mask
    starts = (low.diff() == 1).fillna(low.iloc[0] == 1)
    ends = (low.diff() == -1)

    start_times = x.index[starts.to_numpy()]
    end_times = x.index[ends.to_numpy()]

    # if series ends in low event
    if low.iloc[-1] == 1:
        end_times = end_times.append(pd.Index([x.index[-1]]))

    # if series starts in low event but starts mask logic missed, ensure
    if low.iloc[0] == 1 and (len(start_times) == 0 or start_times[0] != x.index[0]):
        start_times = pd.Index([x.index[0]]).append(start_times)

    events = []
    for s, e in zip(start_times, end_times):
        seg = x.loc[(x.index >= s) & (x.index <= e)]
        if seg.empty:
            continue
        # duration in hours (inclusive endpoints assumed hourly index)
        duration_h = int(round((seg.index[-1] - seg.index[0]).total_seconds() / 3600.0)) + 1
        if duration_h < min_hours:
            continue
        deficit = float(np.maximum(0.0, thr - seg.to_numpy()).sum())
        events.append(
            {
                "start": seg.index[0],
                "end": seg.index[-1],
                "duration_h": duration_h,
                "min_value": float(seg.min()),
                "mean_value": float(seg.mean()),
                "deficit": deficit,
            }
        )

    return pd.DataFrame(events)
