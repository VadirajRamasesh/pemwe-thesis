"""Step 2: pick one reading per check-up step: voltage, current, temperature and HFR.

Run it with:  python -m pemwe.checkup
It reads data/processed/ec.parquet (step 1), writes data/processed/checkup.parquet and prints a short summary.

Rules:
- Holds (even steps, f == 0): time, current and voltage = mean of the last 10 rows (10 s); temperature = median.
- EIS (odd steps, f > 0): HFR = first point where -Im(Z) crosses zero from below to zero or above, going from
  high to low frequency, linearly interpolated, x 4 cm². A positive first point (an artefact at 10 kHz) is skipped
  and flagged. The EIS at step s belongs to the hold at step s - 1.
- If one label (tech, loop, cyc, step) holds more than one run (restarts, relabelled runs), the longest piece is
  used. The other pieces are kept out of the reading but counted in the flag columns. A piece or sweep never
  spans two physical runs (step 5b), and an HFR crossing is only read between two points of the same run.
- A physical run is a stretch of rows in file order with the same (tech, loop, cyc) and rising step numbers.
  An EIS from another run than its hold is not used (eis_other_run); this happens where labels repeat (loop 264).
- available_at = the time of the last raw row under the hold's label or its EIS's label (all pieces and sweeps):
  only from then on is the reading final. Every forecast cut-off is applied to available_at, never to t.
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


def pick_longest(df: pd.DataFrame, part: str, size_name: str) -> pd.DataFrame:
    """Keep only the longest piece of each label (the later one on a tie); add its row count as size_name."""
    sizes = df.groupby(KEYS + [part]).size().rename(size_name).reset_index()
    best = sizes.sort_values(KEYS + [size_name, part]).groupby(KEYS).tail(1)
    return df.merge(best, on=KEYS + [part]).sort_values(KEYS + ["t"])


def hold_readings(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hold: means of the last 10 rows of its longest piece, plus flag columns."""
    df = df.assign(run=physical_runs(df).to_numpy())  # needs all check-up rows, in file order
    hold = df[df["step"] % 2 == 0].copy()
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
    counts = hold.groupby(KEYS).agg(
        n_hold_rows=("t", "size"), n_hold_pieces=("piece", "nunique"), hold_end=("t", "max")
    )
    out = out.join(counts).drop(columns=["t_first"]).rename(columns={"t_last": "hold_last"}).reset_index()
    out["odd_hold"] = out["n_hold_rows"] != config.HOLD_ROWS
    return out


def hfr_readings(df: pd.DataFrame) -> pd.DataFrame:
    """One row per EIS: HFR in mOhm·cm² at the first negative-to-positive -Im(Z) crossing of its longest sweep.

    The step number is moved back by one, so each EIS lines up with the hold it follows.
    """
    df = df.assign(run=physical_runs(df).to_numpy())  # needs all check-up rows, in file order
    eis = df[(df["step"] % 2 == 1) & (df["f"] > 0)].copy()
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
    out["eis_end"] = df[df["step"] % 2 == 1].groupby(KEYS)["t"].max()  # last row of the label, f = 0 rows included
    out["sweep_start"] = g["t"].first()  # first point (f > 0) of the sweep used
    out["HFR"] = hfr_ohm * config.CELL_AREA_CM2 * 1000
    out["f_cross"] = first["prev_f"] + w * (first["f"] - first["prev_f"])
    out = out.reset_index()
    out["step"] = out["step"] - 1
    return out


def join_readings(holds: pd.DataFrame, hfr: pd.DataFrame) -> pd.DataFrame:
    """Put each hold and its EIS on one row; add the set current density i_set (A/cm²) and available_at (h)."""
    out = holds.merge(hfr, on=KEYS, how="left")
    out.insert(4, "i_set", np.asarray(config.I_SET)[out["step"] // 2])
    out.insert(out.columns.get_loc("t") + 1, "available_at", out[["hold_end", "eis_end"]].max(axis=1))
    out["eis_other_run"] = out["run_eis"].notna() & (out["run_eis"] != out["run"])
    out.loc[out["eis_other_run"], ["HFR", "f_cross"]] = np.nan  # an EIS from another run is not this hold's
    out["wait_s"] = ((out["sweep_start"] - out["hold_last"]) * 3600).where(~out["eis_other_run"])
    return out.drop(columns=["hold_end", "eis_end", "hold_last", "sweep_start"]).reset_index(drop=True)


def main() -> None:
    print(f"Reading {config.EC_PARQUET.name} ...")
    df = load_checkups()
    holds, hfr = hold_readings(df), hfr_readings(df)
    out = join_readings(holds, hfr)
    out.to_parquet(config.CHECKUP_PARQUET, index=False)

    no_hold = hfr.merge(holds[KEYS], on=KEYS, how="left", indicator=True).query("_merge == 'left_only'")
    no_hfr = out["HFR"].isna()
    clean = out["t"] < config.T_CLEAN_MAX_H  # by t: historical counts only (cut-offs use available_at)
    print(f"Readings: {len(out):,} from {out.groupby(['tech', 'loop', 'cyc']).ngroups:,} curves")
    print(f"Odd-length holds: {int(out['odd_hold'].sum())}")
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
