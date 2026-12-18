"""Step 9a: draw the 50 no-peeking cut-offs of TEST_RULES.md, R11, once, with a fixed seed.

Run it once from the project root, after steps 1 to 4 (python -m pemwe.load, ... python -m pemwe.flags):
    python tests/draw_step9_cutoffs.py
It writes tests/no_peeking_cutoffs_step9.csv, committed before any step 9 code, so the sample cannot be tuned.
tests/test_step9_cutoffs.py checks the file, and that drawing again with the same seed gives the same sample.
Not collected by pytest (the file name does not start with test_).

Categories (R11, with Vadi's answers to the step 9 plan, Q1 and Q2); times in h:
- after (25): a check-up's decision time + 1 s, the alarm's normal decision times. Decision time = the latest
  available_at of its three curves (R7); only check-ups with three split curves and a decision time from 1,000 to
  13,600 h.
- before (5): a decision time - 1 s: that check-up must not be used yet.
- inside (10): cycle 0 of a check-up final, cycle 2 not (available_at of cycle 0 < cut-off <= available_at of
  cycle 2). 4 of them inside an EIS sweep (an odd step of cycle 1 or 2, between its first and last raw row), 6
  anywhere in that window.
- special (10):
  - 3 inside the cold spells, one in each (config.COLD_SPELLS_H);
  - 5 during a documented event of the clean window, drawn from the 10: inside its data gap where it has one,
    else within 30 h after its documented time (pending, R7);
  - 2 just after a restart: the first raw row after a data gap (flags.GAP_MIN_H, 0.5 h), + 1 s.
- fast: 5 of the 50 for the normal pytest run, one each of after, before, inside a sweep, cold spell and event;
  all 50 run in the slow test.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from pemwe import config, flags

SEED = 20261218
OUT = Path(__file__).with_name("no_peeking_cutoffs_step9.csv")
ONE_S_H = 1 / 3600
FROM_H, TO_H = 1_000.0, config.T_CLEAN_MAX_H
N_AFTER, N_BEFORE, N_INSIDE, N_SWEEP, N_EVENT, N_RESTART = 25, 5, 10, 4, 5, 2
PENDING_H = 30.0  # R7: an event counts as pending for up to 30 h after its documented time
CHECKUP = ["tech", "loop"]


def checkup_times(curves: pd.DataFrame) -> pd.DataFrame:
    """One row per check-up with three split curves: available_at of cycles 0 and 2, and the decision time."""
    c = curves[curves["resistance"].notna()]
    g = c.pivot_table(index=CHECKUP, columns="cyc", values="available_at")
    g = g.dropna(subset=[0, 1, 2]).reset_index()
    g["decision_h"] = g[[0, 1, 2]].max(axis=1)
    g = g.rename(columns={0: "avail_cyc0", 2: "avail_cyc2"})[CHECKUP + ["avail_cyc0", "avail_cyc2", "decision_h"]]
    g = g[(g["decision_h"] >= FROM_H) & (g["decision_h"] < TO_H)]
    return g.sort_values("decision_h").reset_index(drop=True)


def sweeps(raw: pd.DataFrame, tech: int, loop: int, lo: float, hi: float) -> pd.DataFrame:
    """EIS sweeps (odd steps) of cycles 1 and 2 of one check-up that are one block of rows and lie within (lo, hi]."""
    r = raw[(raw["tech"] == tech) & (raw["loop"] == loop) & raw["cyc"].isin([1, 2]) & (raw["step"] % 2 == 1)]
    g = r.groupby(["cyc", "step"])["t"].agg(["min", "max", "count", lambda t: np.diff(np.sort(t)).max(initial=0)])
    g.columns = ["start", "end", "n", "max_step"]
    g = g[(g["n"] >= 2) & (g["max_step"] < 0.05) & (g["start"] > lo) & (g["end"] <= hi)]
    return g.reset_index()


def draw() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    curves = pd.read_parquet(config.CURVES_PARQUET)
    ck = checkup_times(curves)
    rows = []
    order = rng.permutation(len(ck))
    after, before = order[:N_AFTER], order[N_AFTER:N_AFTER + N_BEFORE]
    inside = order[N_AFTER + N_BEFORE:N_AFTER + N_BEFORE + N_INSIDE]
    name = lambda r: f"technique {int(r['tech'])}, loop {int(r['loop'])}"  # noqa: E731
    for k, i in enumerate(after):
        r = ck.iloc[i]
        rows.append({"cutoff_h": r["decision_h"] + ONE_S_H, "category": "after", "detail": f"{name(r)}: final + 1 s",
                     "fast": k == 0})
    for k, i in enumerate(before):
        r = ck.iloc[i]
        rows.append({"cutoff_h": r["decision_h"] - ONE_S_H, "category": "before",
                     "detail": f"{name(r)}: final - 1 s", "fast": k == 0})

    t_all = pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"].to_numpy()
    sel = ck.iloc[inside]
    raw = pd.read_parquet(config.EC_PARQUET, columns=["t", "tech", "loop", "cyc", "step"],
                          filters=[("tech", "in", sorted(sel["tech"].unique())),
                                   ("loop", "in", sorted(sel["loop"].unique()))])
    n_sweep = 0
    for _, r in sel.iterrows():
        sw = sweeps(raw, int(r["tech"]), int(r["loop"]), r["avail_cyc0"], r["avail_cyc2"]) if n_sweep < N_SWEEP else None
        if sw is not None and len(sw):
            s = sw.iloc[rng.integers(len(sw))]
            rows.append({"cutoff_h": rng.uniform(s["start"], s["end"]), "category": "inside",
                         "detail": f"{name(r)}: inside the sweep of cycle {int(s['cyc'])}, step {int(s['step'])}",
                         "fast": n_sweep == 0})
            n_sweep += 1
        else:
            rows.append({"cutoff_h": rng.uniform(r["avail_cyc0"], r["avail_cyc2"]), "category": "inside",
                         "detail": f"{name(r)}: cycle 0 final, cycle 2 not", "fast": False})
    if n_sweep != N_SWEEP:
        raise ValueError(f"only {n_sweep} of the inside check-ups have a usable sweep")

    cold_fast = rng.integers(len(config.COLD_SPELLS_H))
    for k, (lo, hi) in enumerate(config.COLD_SPELLS_H):
        rows.append({"cutoff_h": rng.uniform(lo, hi), "category": "special", "detail": f"cold spell {k + 1}",
                     "fast": k == cold_fast})
    events = pd.read_parquet(config.PROCESSED_DIR / "events.parquet")
    events = events[events["documented_h"] < TO_H].reset_index(drop=True)
    chosen = np.sort(rng.choice(len(events), size=N_EVENT, replace=False))
    event_fast = rng.integers(N_EVENT)
    for k, i in enumerate(chosen):
        e = events.iloc[i]
        if np.isfinite(e["gap_start"]):
            t, how = rng.uniform(e["gap_start"], e["gap_end"]), "inside its data gap"
        else:
            t, how = rng.uniform(e["documented_h"], e["documented_h"] + PENDING_H), "pending (no gap)"
        rows.append({"cutoff_h": t, "category": "special", "detail": f"event: {e['label']}, {how}",
                     "fast": k == event_fast})
    gaps = flags.data_gaps(t_all)
    gaps = gaps[(gaps["gap_end"] >= FROM_H) & (gaps["gap_end"] < TO_H)].reset_index(drop=True)
    for i in np.sort(rng.choice(len(gaps), size=N_RESTART, replace=False)):
        g = gaps.iloc[i]
        rows.append({"cutoff_h": g["gap_end"] + ONE_S_H, "category": "special",
                     "detail": f"restart after the gap {g['gap_start']:.3f} to {g['gap_end']:.3f} h, + 1 s",
                     "fast": False})
    out = pd.DataFrame(rows).sort_values("cutoff_h").reset_index(drop=True)
    if out["cutoff_h"].duplicated().any():
        raise ValueError("two cut-offs are the same")
    return out


if __name__ == "__main__":
    sample = draw()
    sample.to_csv(OUT, index=False, float_format="%.9f")
    print(sample.groupby("category").size().to_string())
    print(sample.to_string(index=False))
    print(f"Saved: {OUT}")
