"""Step 2: pick one reading per check-up step: voltage, current, temperature and HFR.

Run it with:  python -m pemwe.checkup
It reads data/processed/ec.parquet (step 1), writes data/processed/checkup.parquet and prints a short summary.

Rules:
- Holds (even steps, f == 0): time, current and voltage = mean of the last 10 rows (10 s); temperature = median.
- EIS (odd steps, f > 0): HFR = first point where -Im(Z) crosses zero from below to zero or above, going from
  high to low frequency, linearly interpolated, x 4 cm². A positive first point (an artefact at 10 kHz) is skipped
  and flagged. The EIS at step s belongs to the hold at step s - 1.
- A physical run is a stretch of rows in file order with the same (tech, loop, cyc) and rising step numbers.
- First run wins (step 5b): each label (tech, loop, cyc, step) is read from the first physical run that holds it.
  A later run with the same label (restarts, relabelled runs) never changes the reading; main() counts them.
  Within that run, a label with several pieces (hold) or sweeps (EIS) uses the longest one; the others are kept
  out of the reading but counted in the flag columns. A piece or sweep never spans two runs, and an HFR crossing
  is only read between two points of the same run.
- An EIS from another run than its hold is not used (eis_other_run); this happens where labels repeat (loop 264).
- available_at (step 5b) = the time of the first raw row, of any technique, after the hold and its EIS in the
  hold's run (and an EIS without a hold of its own that follows them in the run): only then is it seen that they
  have ended. A reading with no such row yet is not final and is left out. Every forecast cut-off is applied to
  available_at, never to t.
- run_over (step 5b): that row is not part of the same physical run, so the run (and with it the curve) has ended
  with this reading. Known at the reading's own available_at, so it never changes later. Step 3 splits a curve
  only once every run it comes from is over.
- wait_s (step 4d) = the wait before the EIS, in s: from the last row of the hold piece used to the first point of
  the sweep used. During it the cell stays at the hold's current. Empty if there is no EIS or it comes from
  another run.
"""
import numpy as np
import pandas as pd

from pemwe import config

CHECKUP_TECHS = [3, 5]                  # technique 3: check-up after stress; 5: check-up after start-stop
KEYS = ["tech", "loop", "cyc", "step"]  # together these name one step of one curve: a "label"
PIECE_GAP_S = 1.5                       # rows of one hold are 1 s apart; a bigger gap starts a new piece


def load_checkups(path=config.EC_PARQUET) -> pd.DataFrame:
    """Read the check-up rows of the step-1 table; measured values as float64 for computing."""
    df = pd.read_parquet(path, filters=[("tech", "in", CHECKUP_TECHS)])
    return df.astype({c: "float64" for c in ["i", "V", "f", "ReZ", "neg_ImZ", "T"]})


def physical_runs(df: pd.DataFrame) -> pd.Series:
    """Number the physical runs in file order: a new run starts where (tech, loop, cyc) changes or the step goes down."""
    label_change = df[["tech", "loop", "cyc"]].diff().abs().sum(axis=1) > 0
    step_down = df["step"].diff() < 0
    return (label_change | step_down).cumsum()


def first_run_only(df: pd.DataFrame) -> pd.DataFrame:
    """Keep, for each label, only its rows in the first physical run that holds it (needs the column run)."""
    return df[df["run"] == df.groupby(KEYS)["run"].transform("min")]


def reading_ends(df: pd.DataFrame, holds: pd.DataFrame, raw_t=None):
    """available_at and run_over of each hold in `holds` (df needs the column run).

    A reading's rows: its hold and the rows after it in the same run up to the next hold (its EIS, and an EIS
    without a hold of its own). available_at = the time of the first raw row after them (NaN while there is none);
    run_over = that row is not part of the same run. raw_t: the times of all raw rows, any technique (default: df).
    """
    d = df.sort_values("t")
    hold_step = d["step"].where(d["step"] % 2 == 0)
    d = d.assign(segment=hold_step.groupby(d["run"]).ffill()).dropna(subset=["segment"])
    last = d.astype({"segment": int}).groupby(["run", "segment"])["t"].max()
    last_t = last.reindex(pd.MultiIndex.from_arrays([holds["run"], holds["step"]])).to_numpy(dtype=float)
    times = np.sort(np.asarray(df["t"] if raw_t is None else raw_t, dtype=float))
    k = np.searchsorted(times, last_t, side="right")
    next_t = np.where(k < len(times), times[np.minimum(k, len(times) - 1)], np.nan)
    run_of_row = pd.Series(df["run"].to_numpy(), index=df["t"].to_numpy())  # raw times are unique
    next_run = run_of_row.reindex(next_t).to_numpy(dtype=float)  # empty where the next row is not a check-up row
    return next_t, next_run != holds["run"].to_numpy(dtype=float)


def pick_longest(df: pd.DataFrame, part: str, size_name: str) -> pd.DataFrame:
    """Keep only the longest piece of each label (the later one on a tie); add its row count as size_name."""
    sizes = df.groupby(KEYS + [part]).size().rename(size_name).reset_index()
    best = sizes.sort_values(KEYS + [size_name, part]).groupby(KEYS).tail(1)
    return df.merge(best, on=KEYS + [part]).sort_values(KEYS + ["t"])


def hold_readings(df: pd.DataFrame, raw_t=None) -> pd.DataFrame:
    """One row per hold: means of the last 10 rows of its longest piece (first run), flag columns, available_at.

    raw_t: the times of all raw rows, any technique, for available_at (default: the rows of df).
    """
    df = df.assign(run=physical_runs(df).to_numpy())  # needs all check-up rows, in file order
    hold = first_run_only(df[df["step"] % 2 == 0]).copy()
    new_run = hold.groupby(KEYS)["run"].diff().fillna(0) != 0
    hold["new_piece"] = (hold.groupby(KEYS)["t"].diff() * 3600 > PIECE_GAP_S) | new_run
    hold["piece"] = hold.groupby(KEYS)["new_piece"].cumsum()
    used = pick_longest(hold, "piece", "n_piece_rows")
    tail = used[used.groupby(KEYS).cumcount(ascending=False) < config.HOLD_TAIL_ROWS]
    out = tail.groupby(KEYS).agg(
        t=("t", "mean"),
        i=("i", "mean"),
        V=("V", "mean"),
        T=("T", "median"),
        run=("run", "first"),
        n_tail=("t", "size"),
        t_first=("t", "min"),
        t_last=("t", "max"),
    )
    out["tail_s"] = (out["t_last"] - out["t_first"]) * 3600
    counts = hold.groupby(KEYS).agg(n_hold_rows=("t", "size"), n_hold_pieces=("piece", "nunique"))
    out = out.join(counts).drop(columns=["t_first"]).rename(columns={"t_last": "hold_last"}).reset_index()
    out["odd_hold"] = out["n_hold_rows"] != config.HOLD_ROWS
    out["available_at"], out["run_over"] = reading_ends(df, out, raw_t)
    return out


def hfr_readings(df: pd.DataFrame) -> pd.DataFrame:
    """One row per EIS: HFR in mOhm·cm² at the first negative-to-positive -Im(Z) crossing of its longest sweep
    (of its first run).

    The step number is moved back by one, so each EIS lines up with the hold it follows.
    """
    df = df.assign(run=physical_runs(df).to_numpy())  # needs all check-up rows, in file order
    eis = first_run_only(df[(df["step"] % 2 == 1) & (df["f"] > 0)]).copy()
    new_run = eis.groupby(KEYS)["run"].diff().fillna(0) != 0
    eis["new_sweep"] = (eis.groupby(KEYS)["f"].diff() > 0) | new_run
    eis["sweep"] = eis.groupby(KEYS)["new_sweep"].cumsum()
    sw = pick_longest(eis, "sweep", "n_eis_points")
    g = sw.groupby(KEYS)
    sw["prev_f"], sw["prev_re"], sw["prev_im"] = g["f"].shift(), g["ReZ"].shift(), g["neg_ImZ"].shift()
    same_run = g["run"].shift() == sw["run"]  # never read a crossing between two runs
    crosses = (sw["prev_im"] < 0) & (sw["neg_ImZ"] >= 0) & same_run  # below zero before, zero or above now
    first = sw[crosses].groupby(KEYS).head(1).set_index(KEYS)
    w = -first["prev_im"] / (first["neg_ImZ"] - first["prev_im"])
    hfr_ohm = first["prev_re"] + w * (first["ReZ"] - first["prev_re"])
    out = sw.groupby(KEYS).agg(n_eis_points=("n_eis_points", "first"))
    out["n_eis_sweeps"] = eis.groupby(KEYS)["sweep"].nunique()
    out["first_point_positive"] = g["neg_ImZ"].first() >= 0
    out["run_eis"] = g["run"].first()
    out["sweep_start"] = g["t"].first()  # first point (f > 0) of the sweep used
    out["HFR"] = hfr_ohm * config.CELL_AREA_CM2 * 1000
    out["f_cross"] = first["prev_f"] + w * (first["f"] - first["prev_f"])
    out = out.reset_index()
    out["step"] = out["step"] - 1
    return out


def join_readings(holds: pd.DataFrame, hfr: pd.DataFrame) -> pd.DataFrame:
    """Put each hold and its EIS on one row; add the set current density i_set (A/cm²).

    Readings with no observed end (available_at empty) are left out: they are not final yet.
    """
    out = holds[holds["available_at"].notna()].merge(hfr, on=KEYS, how="left")
    out.insert(4, "i_set", np.asarray(config.I_SET)[out["step"] // 2])
    out.insert(out.columns.get_loc("t") + 1, "available_at", out.pop("available_at"))
    out["eis_other_run"] = out["run_eis"].notna() & (out["run_eis"] != out["run"])
    out.loc[out["eis_other_run"], ["HFR", "f_cross"]] = np.nan  # an EIS from another run is not this hold's
    out["wait_s"] = ((out["sweep_start"] - out["hold_last"]) * 3600).where(~out["eis_other_run"])
    return out.drop(columns=["hold_last", "sweep_start"]).reset_index(drop=True)


def main() -> None:
    print(f"Reading {config.EC_PARQUET.name} ...")
    df = load_checkups()
    raw_t = pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"]  # all techniques: the row after a reading
    holds, hfr = hold_readings(df, raw_t), hfr_readings(df)
    out = join_readings(holds, hfr)
    out.to_parquet(config.CHECKUP_PARQUET, index=False)

    no_hold = hfr.merge(holds[KEYS], on=KEYS, how="left", indicator=True).query("_merge == 'left_only'")
    no_hfr = out["HFR"].isna()
    clean = out["t"] < config.T_CLEAN_MAX_H  # by t: historical counts only (cut-offs use available_at)
    print(f"Readings: {len(out):,} from {out.groupby(['tech', 'loop', 'cyc']).ngroups:,} curves")
    print(f"Odd-length holds: {int(out['odd_hold'].sum())}")
    runs = df.assign(run=physical_runs(df).to_numpy()).groupby(KEYS)["run"].nunique()
    repeated = runs[runs > 1].reset_index()
    print(f"Labels repeated in a later run (first run used, later runs ignored): {len(repeated)} in "
          f"{len(repeated[['tech', 'loop', 'cyc']].drop_duplicates())} curves")
    print(f"Holds with no observed end (not final, left out): {int(holds['available_at'].isna().sum())}")
    print(
        f"Readings without HFR: {int(no_hfr.sum())} "
        f"({int((no_hfr & clean).sum())} with t before {config.T_CLEAN_MAX_H:,} h, "
        f"{int((no_hfr & (out['i_set'] == 0.01)).sum())} at 0.01 A/cm2, "
        f"{int((no_hfr & clean & (out['i_set'] == 3.0)).sum())} at 3 A/cm2 with t before {config.T_CLEAN_MAX_H:,} h; "
        f"counts by t are historical, cut-offs use available_at)"
    )
    print(f"Sweeps with a positive first point (skipped): {int(out['first_point_positive'].sum())}")
    print(f"EIS from another run than its hold (HFR not used): {int(out['eis_other_run'].sum())}")
    print(f"EIS without a hold: {len(no_hold)}")
    w = out["wait_s"]
    print(f"Wait before the EIS (s): median {w.median():.1f}, 95th percentile {w.quantile(0.95):.0f}, "
          f"max {w.max():.0f}, negative {int((w < 0).sum())}, empty {int(w.isna().sum())}")
    if len(no_hold):
        print(no_hold[KEYS].to_string(index=False))
    early = out[(out["tech"] == 3) & (out["cyc"] == 2) & (out["i_set"] == 3.0) & (out["loop"] <= 1)]
    print("3 A/cm2, technique 3, cycle 2:")
    print(early[["loop", "t", "V", "HFR", "T"]].round(4).to_string(index=False))
    print(f"Saved: {config.CHECKUP_PARQUET}")


if __name__ == "__main__":
    main()
