"""Step 4a: mark the clean window and flag the documented events.

Run it with:  python -m pemwe.flags
It reads data/processed/ec.parquet (step 1), checkup.parquet (step 2) and split.parquet (step 3), and writes
data/processed/curves.parquet (one row per check-up curve: the split plus flags) and events.parquet.

- clean = available_at < 13,600 h (every cut-off is applied to available_at, never to t).
- Each documented event is matched to the longest gap in the raw data (no rows for more than 0.5 h) that starts
  within 30 h of its documented time. Its interval is that gap; without a gap, the interval seen in the raw data
  (config.EVENT_RAW_INTERVALS_H: the pump error's temperature dip), else [documented time, + duration].
- event_overlap: the curve's span (its first raw row to its available_at) reaches into an event interval.
- first_after_event: the first technique 3 curve and the first technique 5 curve that start after an event ends.
- event: the events behind these flags.
- T_unreliable (step 4b): at least one reading of the curve falls in a cold spell (config.COLD_SPELLS_H), where
  the temperature sensor is wrong. Real temperature dips (loops 141 to 142; technique 5, loop 98) are not flagged.
- low_r2 (step 4d): the Tafel fit's R² is below 0.99 (config.LOW_R2). Flag only; the split is kept.
Event flags mark curves for checking and scoring; they are not model inputs.
"""
import numpy as np
import pandas as pd

from pemwe import checkup, config, split

CURVE = split.CURVE      # tech, loop, cyc
GAP_MIN_H = 0.5          # a stretch with no raw rows longer than this is a gap
MATCH_WITHIN_H = 30.0    # a gap belongs to an event if it starts this close to the documented time


def data_gaps(t) -> pd.DataFrame:
    """Gaps in the raw data: gap_start = the last row before, gap_end = the first row after (h)."""
    t = np.sort(np.asarray(t, dtype=float))
    k = np.flatnonzero(np.diff(t) > GAP_MIN_H)
    return pd.DataFrame({"gap_start": t[k], "gap_end": t[k + 1]})


def match_events(events, gaps: pd.DataFrame, raw_intervals=None) -> pd.DataFrame:
    """One row per documented event, with its matched gap (if any) and the interval used for the flags.

    raw_intervals: {documented time: (start, end)} for events with no gap that show in the raw data.
    interval_from says where the interval comes from: "data gap", "raw data" or "documented".
    """
    raw_intervals = raw_intervals or {}
    rows = []
    for time_h, duration_h, what in events:
        near = gaps[(gaps["gap_start"] - time_h).abs() <= MATCH_WITHIN_H]
        gap_start = gap_end = np.nan
        if len(near):
            g = near.loc[(near["gap_end"] - near["gap_start"]).idxmax()]
            gap_start, gap_end = g["gap_start"], g["gap_end"]
            start, end, source = gap_start, gap_end, "data gap"
        elif time_h in raw_intervals:
            (start, end), source = raw_intervals[time_h], "raw data"
        else:
            start, end, source = float(time_h), float(time_h + (duration_h or 0)), "documented"
        rows.append({
            "label": f"{what} ({time_h:,} h)", "documented_h": time_h, "duration_h": duration_h,
            "gap_start": gap_start, "gap_end": gap_end, "start": float(start), "end": float(end),
            "interval_from": source,
        })
    return pd.DataFrame(rows)


def flag_curves(curves: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add event_overlap, first_after_event and event to a table with tech, t_start and available_at per curve."""
    out = curves.copy()
    out["event_overlap"] = False
    out["first_after_event"] = False
    labels = {i: [] for i in out.index}
    for ev in events.itertuples():
        overlap = (out["t_start"] < ev.end) & (out["available_at"] >= ev.start)
        first_after = []
        for tech in (3, 5):
            later = out[(out["tech"] == tech) & (out["t_start"] >= ev.end)]
            if len(later):
                first_after.append(later["t_start"].idxmin())
        out.loc[overlap, "event_overlap"] = True
        out.loc[first_after, "first_after_event"] = True
        for i in list(out.index[overlap]) + first_after:
            labels[i].append(ev.label)
    out["event"] = pd.Series({i: "; ".join(v) for i, v in labels.items()})
    return out


def in_cold_spell(t) -> np.ndarray:
    """True where a time (h) falls inside one of the cold spells (temperature sensor error), edges included."""
    t = np.asarray(t, dtype=float)
    return np.any([(t >= start) & (t <= end) for start, end in config.COLD_SPELLS_H], axis=0)


def flag_temperature(curves: pd.DataFrame, readings: pd.DataFrame) -> pd.DataFrame:
    """Add T_unreliable: True for a curve with at least one reading inside a cold spell."""
    out = curves.copy()
    bad = pd.MultiIndex.from_frame(readings.loc[in_cold_spell(readings["t"]), CURVE])
    out["T_unreliable"] = pd.MultiIndex.from_frame(out[CURVE]).isin(bad)
    return out


def flag_fit_quality(curves: pd.DataFrame) -> pd.DataFrame:
    """Add low_r2: True where the Tafel fit's R² is below config.LOW_R2 (curves without a split: False)."""
    out = curves.copy()
    out["low_r2"] = out["r2"] < config.LOW_R2
    return out


def window_counts(raw_t: pd.Series, readings: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """Rows per window: raw rows by their own time; readings, curves and splits by available_at."""
    cut = config.T_CLEAN_MAX_H

    def clean_after(is_clean):
        return [int(is_clean.sum()), int((~is_clean).sum())]

    ok = curves["reason"] == "ok"
    table = pd.DataFrame({
        "raw rows": clean_after(raw_t < cut),
        "readings": clean_after(readings["available_at"] < cut),
        "curves": clean_after(curves["available_at"] < cut),
        "splits": clean_after(curves.loc[ok, "available_at"] < cut),
    }, index=["clean", "after"])
    table.loc["total"] = table.sum()
    return table


def build_curves(raw_t, checkup_raw: pd.DataFrame, readings: pd.DataFrame, splits: pd.DataFrame):
    """The curve table (splits plus t_start, clean and all flags) and the event table.

    raw_t: time of every raw row (for the data gaps); checkup_raw: the raw check-up rows (for t_start).
    """
    t_start = checkup_raw.groupby(CURVE)["t"].min().rename("t_start")
    events = match_events(config.EVENTS, data_gaps(raw_t), config.EVENT_RAW_INTERVALS_H)
    curves = splits.join(t_start, on=CURVE)
    curves.insert(curves.columns.get_loc("cyc") + 1, "t_start", curves.pop("t_start"))
    curves.insert(curves.columns.get_loc("available_at") + 1, "clean", curves["available_at"] < config.T_CLEAN_MAX_H)
    curves = flag_curves(curves, events)
    curves = flag_temperature(curves, readings)
    curves = flag_fit_quality(curves)
    return curves, events


def main() -> None:
    print("Reading the outputs of steps 1 to 3 ...")
    raw_t = pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"]
    readings = pd.read_parquet(config.CHECKUP_PARQUET)
    splits = pd.read_parquet(config.SPLIT_PARQUET)
    curves, events = build_curves(raw_t, checkup.load_checkups(), readings, splits)
    curves.to_parquet(config.CURVES_PARQUET, index=False)
    events.to_parquet(config.EVENTS_PARQUET, index=False)

    print("Events (interval = matched data gap, else seen in the raw data, else documented time + duration):")
    for ev in events.itertuples():
        mine = curves["event"].str.contains(ev.label, regex=False)
        span = f"{ev.interval_from:<10} {ev.start:9.2f} to {ev.end:9.2f} h"
        print(f"  {ev.label:<52} {span}  overlap {int((mine & curves['event_overlap']).sum()):>3}"
              f"  first after {int((mine & curves['first_after_event']).sum())}")
    print("Cold spells (temperature sensor error):")
    spell = in_cold_spell(readings["t"])
    for start, end in config.COLD_SPELLS_H:
        r = readings[(readings["t"] >= start) & (readings["t"] <= end)]
        n_curves = r[CURVE].drop_duplicates().shape[0]
        print(f"  {start:9.3f} to {end:9.3f} h: {len(r):>5} readings in {n_curves:>3} curves, T {r['T'].min():.1f} to {r['T'].max():.1f} C")
    odd = readings[~spell & (readings["T"] < 60) & (readings["available_at"] < config.T_CLEAN_MAX_H)]
    print(f"  clean-window readings below 60 C outside the spells: {len(odd)}")
    print(f"  curves flagged T_unreliable: {int(curves['T_unreliable'].sum())} "
          f"({int((curves['T_unreliable'] & curves['clean']).sum())} in the clean window)")
    low = curves["low_r2"]
    print(f"Tafel fits with R2 < {config.LOW_R2}: {int(low.sum())} ({int((low & curves['clean']).sum())} in the clean window)")
    print("Rows per window (clean: before 13,600 h):")
    print(window_counts(raw_t, readings, curves).to_string())
    print(f"Saved: {config.CURVES_PARQUET} and {config.EVENTS_PARQUET.name}")


if __name__ == "__main__":
    main()
