"""Step 4a: mark the clean window and flag the documented events.

Run it with:  python -m pemwe.flags
It reads data/processed/ec.parquet (step 1), checkup.parquet (step 2) and split.parquet (step 3), and writes
data/processed/curves.parquet (one row per check-up curve: the split plus flags) and events.parquet.

- clean = available_at < 13,600 h (every cut-off is applied to available_at, never to t).
- Each documented event is matched to the earliest gap in the raw data (no rows for more than 0.5 h) that starts
  within 30 h of its documented time (step 5b: earliest, not longest, so a later gap can never change the match;
  no event in this dataset has two). Its interval is that gap; without a gap, the interval seen in the raw data
  (config.EVENT_RAW_INTERVALS_H: the pump error's temperature dip), else [documented time, + duration].
- These are the final flags, in hindsight (all data): for description and scoring only. The flags as known at
  each cut-off (flags_at, step 5b) use only raw rows and documented events before it: a gap still open at the
  cut-off stays open (no end yet), and an event with no gap yet is pending (no flags) until 30 h after its
  documented time. The temperature slope fits and the forecast input use these.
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


def data_gaps(t, cutoff_h=None) -> pd.DataFrame:
    """Gaps in the raw data: gap_start = the last row before, gap_end = the first row after (h).

    cutoff_h (step 5b): t holds the rows before the cut-off only. If the cut-off is more than GAP_MIN_H after the
    last row, the data has stopped: an open gap from the last row, with gap_end empty (not known yet).
    """
    t = np.sort(np.asarray(t, dtype=float))
    k = np.flatnonzero(np.diff(t) > GAP_MIN_H)
    gaps = pd.DataFrame({"gap_start": t[k], "gap_end": t[k + 1]})
    if cutoff_h is not None and len(t) and cutoff_h - t[-1] > GAP_MIN_H:
        gaps.loc[len(gaps)] = [t[-1], np.nan]
    return gaps


def match_events(events, gaps: pd.DataFrame, raw_intervals=None, cutoff_h=None) -> pd.DataFrame:
    """One row per documented event, with its matched gap (if any) and the interval used for the flags.

    raw_intervals: {documented time: (start, end)} for events with no gap that show in the raw data.
    interval_from says where the interval comes from: "data gap", "raw data" or "documented"; and, as known at a
    cut-off (cutoff_h, step 5b; gaps from rows before it only): "open data gap" (no end yet, end empty) or
    "pending" (no gap yet, but one may still come: no interval). Events documented after the cut-off are left out.
    """
    raw_intervals = raw_intervals or {}
    rows = []
    for time_h, duration_h, what in events:
        if cutoff_h is not None and time_h >= cutoff_h:
            continue  # not documented yet at the cut-off
        near = gaps[(gaps["gap_start"] - time_h).abs() <= MATCH_WITHIN_H]
        gap_start = gap_end = np.nan
        if len(near):
            g = near.loc[near["gap_start"].idxmin()]  # the earliest: a later gap can never change the match
            gap_start, gap_end = g["gap_start"], g["gap_end"]
            start, end = gap_start, gap_end
            source = "data gap" if np.isfinite(gap_end) else "open data gap"
        elif cutoff_h is not None and cutoff_h <= time_h + MATCH_WITHIN_H:
            start, end, source = np.nan, np.nan, "pending"
        elif time_h in raw_intervals:
            (start, end), source = raw_intervals[time_h], "raw data"
        else:
            start, end, source = float(time_h), float(time_h + (duration_h or 0)), "documented"
        if cutoff_h is not None and end >= cutoff_h:
            end = np.nan  # not over yet at the cut-off
        rows.append({
            "label": f"{what} ({time_h:,} h)", "documented_h": time_h, "duration_h": duration_h,
            "gap_start": gap_start, "gap_end": gap_end, "start": float(start), "end": float(end),
            "interval_from": source,
        })
    columns = ["label", "documented_h", "duration_h", "gap_start", "gap_end", "start", "end", "interval_from"]
    return pd.DataFrame(rows, columns=columns)  # with its columns even when no event is known yet


def flag_curves(curves: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Add event_overlap, first_after_event and event to a table with tech, t_start and available_at per curve."""
    out = curves.copy()
    out["event_overlap"] = False
    out["first_after_event"] = False
    labels = {i: [] for i in out.index}
    for ev in events.itertuples():
        if not np.isfinite(ev.start):
            continue  # pending: no interval yet (step 5b)
        end = ev.end if np.isfinite(ev.end) else np.inf  # open: not over yet, so nothing comes after it
        overlap = (out["t_start"] < end) & (out["available_at"] >= ev.start)
        first_after = []
        for tech in (3, 5):
            later = out[(out["tech"] == tech) & (out["t_start"] >= end)]
            if len(later):
                first_after.append(later["t_start"].idxmin())
        out.loc[overlap, "event_overlap"] = True
        out.loc[first_after, "first_after_event"] = True
        for i in list(out.index[overlap]) + first_after:
            labels[i].append(ev.label)
    out["event"] = pd.Series({i: "; ".join(v) for i, v in labels.items()})
    return out


def flags_at(curves: pd.DataFrame, raw_t, cutoff_h: float) -> pd.DataFrame:
    """The event flags as known at the cut-off (step 5b): only raw rows and documented events before it.

    One row per curve with available_at < cutoff_h: cutoff_h, tech, loop, cyc, event_overlap, first_after_event, event.
    """
    t = np.asarray(raw_t, dtype=float)
    t = t[t < cutoff_h]
    events = match_events(config.EVENTS, data_gaps(t, cutoff_h), config.EVENT_RAW_INTERVALS_H, cutoff_h)
    before = curves.loc[curves["available_at"] < cutoff_h, CURVE + ["t_start", "available_at"]]
    out = flag_curves(before, events)[CURVE + ["event_overlap", "first_after_event", "event"]]
    out.insert(0, "cutoff_h", cutoff_h)
    return out.reset_index(drop=True)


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


def cutoff_list(cutoffs=None) -> list:
    """The cut-offs to build for: by default config.CUTOFFS_H and the clean-window end (read when called); any list
    otherwise (step 9b: the alarm's decision times). Sorted, without repeats, so the order given never matters."""
    cutoffs = config.CUTOFFS_H + [config.T_CLEAN_MAX_H] if cutoffs is None else list(cutoffs)
    return sorted(set(cutoffs))  # values kept as given (the four forecast cut-offs are whole hours)


def build_curves(raw_t, checkup_raw: pd.DataFrame, readings: pd.DataFrame, splits: pd.DataFrame, cutoffs=None):
    """The curve table (splits plus t_start, clean and all flags), the event table, and the event flags as known
    at each cut-off (step 5b): by default config.CUTOFFS_H and the clean-window end, or any list (step 9b).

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
    snapshots = pd.concat([flags_at(curves, raw_t, cut) for cut in cutoff_list(cutoffs)], ignore_index=True)
    return curves, events, snapshots


def main() -> None:
    print("Reading the outputs of steps 1 to 3 ...")
    raw_t = pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"]
    readings = pd.read_parquet(config.CHECKUP_PARQUET)
    splits = pd.read_parquet(config.SPLIT_PARQUET)
    curves, events, snapshots = build_curves(raw_t, checkup.load_checkups(), readings, splits)
    curves.to_parquet(config.CURVES_PARQUET, index=False)
    events.to_parquet(config.EVENTS_PARQUET, index=False)
    snapshots.to_parquet(config.FLAGS_AT_PARQUET, index=False)

    print("Events (interval = matched data gap, else seen in the raw data, else documented time + duration):")
    for ev in events.itertuples():
        mine = curves["event"].str.contains(ev.label, regex=False)
        span = f"{ev.interval_from:<10} {ev.start:9.2f} to {ev.end:9.2f} h"
        print(f"  {ev.label:<52} {span}  overlap {int((mine & curves['event_overlap']).sum()):>3}"
              f"  first after {int((mine & curves['first_after_event']).sum())}")
    print("Event flags as known at each cut-off, against the final flags (hindsight):")
    final = curves.set_index(CURVE)[["event_overlap", "first_after_event"]]
    for cut, snap in snapshots.groupby("cutoff_h"):
        s = snap.set_index(CURVE)[["event_overlap", "first_after_event"]]
        differ = (s != final.loc[s.index]).any(axis=1)
        print(f"  {cut:>8,} h: {len(s):>5} curves, {int(s['event_overlap'].sum())} overlap, "
              f"{int(s['first_after_event'].sum())} first after an event; differ from hindsight: {int(differ.sum())}")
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
