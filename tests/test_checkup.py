"""Step 2 tests: small hand-made cases with known answers, then the targets on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import checkup, config

SECOND = 1 / 3600  # one second, written in hours


def rows(t, step, i=3.0, V=0.0, f=0.0, ReZ=0.0, neg_ImZ=0.0, T=80.0, tech=3, loop=0, cyc=2):
    """A small table with the same columns as the real data; single values are repeated for every row."""
    n = len(t)
    df = pd.DataFrame({"t": np.asarray(t, dtype=float)})
    for name, value in {"i": i, "V": V, "f": f, "ReZ": ReZ, "neg_ImZ": neg_ImZ, "T": T}.items():
        df[name] = np.broadcast_to(value, n).astype(float)
    for name, value in {"tech": tech, "loop": loop, "cyc": cyc, "step": step}.items():
        df[name] = value
    return df


def hold(t0, n, step=58, **kw):
    """A hold of n rows, 1 s apart, starting at t0 (h). Voltage 1, 2, ..., n unless V= is given."""
    kw.setdefault("V", np.arange(1, n + 1, dtype=float))
    return rows(t0 + np.arange(n) * SECOND, step, **kw)


def sweep(t0, f, re, im, step=59, **kw):
    """An EIS sweep, points 6 s apart, with an f = 0 row before and after it, as in the real file."""
    f = [0.0] + list(f) + [0.0]
    re = [0.0] + list(re) + [0.0]
    im = [-0.0] + list(im) + [-0.0]
    return rows(t0 + np.arange(len(f)) * 6 * SECOND, step, f=f, ReZ=re, neg_ImZ=im, **kw)


# A sweep whose -Im(Z) goes from -0.001 to +0.001 halfway between 1000 and 500 Hz, where Re(Z) is 0.0315 Ohm.
F = [10_000, 1000, 500, 100]
RE = [0.020, 0.031, 0.032, 0.040]
IM = [-0.010, -0.001, 0.001, 0.005]


# ---------- small hand-made cases ----------

def test_hold_last_10_rows():
    T = np.full(30, 80.0)
    T[25] = 200.0  # one bad temperature reading inside the last 10 rows
    out = checkup.hold_readings(hold(1.0, 30, T=T))
    r = out.iloc[0]
    assert r["V"] == pytest.approx(25.5)  # mean of 21 ... 30
    assert r["T"] == pytest.approx(80.0)  # the median ignores the one bad value
    assert r["n_tail"] == 10
    assert r["tail_s"] == pytest.approx(9.0, abs=1e-6)
    assert not r["odd_hold"]


def test_stray_piece_is_ignored():
    df = pd.concat([hold(1.0, 30), hold(6.0, 3)])  # 3 extra rows with the same label, 5 h later
    r = checkup.hold_readings(df).iloc[0]
    assert r["V"] == pytest.approx(25.5)
    assert r["n_hold_rows"] == 33
    assert r["n_hold_pieces"] == 2
    assert r["odd_hold"]


def test_short_hold():
    r = checkup.hold_readings(hold(1.0, 7)).iloc[0]
    assert r["V"] == pytest.approx(4.0)  # mean of 1 ... 7
    assert r["odd_hold"]


def test_hfr_interpolation():
    out = checkup.hfr_readings(sweep(1.0, F, RE, IM))
    r = out.iloc[0]
    assert len(out) == 1
    assert r["step"] == 58  # the EIS at step 59 belongs to the hold at step 58
    assert r["HFR"] == pytest.approx(0.0315 * 4 * 1000)  # 126.0 mOhm·cm²
    assert r["f_cross"] == pytest.approx(750.0)
    assert r["n_eis_points"] == 4  # the f = 0 rows are dropped


def test_hfr_first_crossing_only():
    f = F + [10, 5, 2, 1]
    re = RE + [0.05, 0.06, 0.07, 0.08]
    im = IM + [0.001, -0.001, 0.002, 0.003]  # a second crossing near 2 Hz, as at 3 A/cm²
    r = checkup.hfr_readings(sweep(1.0, f, re, im)).iloc[0]
    assert r["HFR"] == pytest.approx(126.0)


def test_hfr_no_crossing():
    never_negative = sweep(1.0, F, RE, [0.001, 0.002, 0.003, 0.004], loop=0)
    never_positive = sweep(2.0, F, RE, [-0.004, -0.003, -0.002, -0.001], loop=1)
    out = checkup.hfr_readings(pd.concat([never_negative, never_positive]))
    assert len(out) == 2
    assert np.isnan(out["HFR"]).all()


def test_hfr_positive_first_point_is_skipped():
    # As in 66 real sweeps: one positive point at 10 kHz, then negative, then a crossing at 750 Hz.
    r = checkup.hfr_readings(sweep(1.0, [10_001] + F, [0.030] + RE, [0.002] + IM)).iloc[0]
    assert r["HFR"] == pytest.approx(126.0)
    assert r["f_cross"] == pytest.approx(750.0)
    assert r["first_point_positive"]


def test_hfr_longest_sweep():
    short = sweep(1.0, [1000, 500], [0.051, 0.052], [-0.001, 0.001])  # alone it would give 206.0
    full = sweep(1.1, F, RE, IM)
    r = checkup.hfr_readings(pd.concat([short, full])).iloc[0]
    assert r["HFR"] == pytest.approx(126.0)
    assert r["n_eis_sweeps"] == 2


def test_join():
    holds = checkup.hold_readings(hold(1.0, 30))
    hfr = checkup.hfr_readings(sweep(1.01, F, RE, IM))
    out = checkup.join_readings(holds, hfr)
    assert len(out) == 1
    assert out.loc[0, "i_set"] == 3.0
    assert out.loc[0, "HFR"] == pytest.approx(126.0)
    assert list(out.columns[:5]) == ["tech", "loop", "cyc", "step", "i_set"]
    assert not out.loc[0, "eis_other_run"]


def test_eis_from_another_run_is_not_used():
    # As in loop 264: rows of another cycle come between a hold and the EIS with its label.
    df = pd.concat([hold(1.0, 30, cyc=2), hold(1.01, 30, step=0, cyc=1), sweep(1.02, F, RE, IM, cyc=2)])
    out = checkup.join_readings(checkup.hold_readings(df), checkup.hfr_readings(df))
    r = out[(out["cyc"] == 2) & (out["step"] == 58)].iloc[0]
    assert r["eis_other_run"]
    assert r["run"] != r["run_eis"]
    assert np.isnan(r["HFR"])
    assert np.isnan(r["wait_s"])


def test_available_at():
    t_end_eis = 1.01 + 5 * 6 * SECOND  # sweep(): 4 points and 2 f = 0 rows, 6 s apart; the last row counts
    with_eis = pd.concat([hold(1.0, 30), sweep(1.01, F, RE, IM)])
    no_eis = hold(2.0, 30, loop=1)
    df = pd.concat([with_eis, no_eis])
    out = checkup.join_readings(checkup.hold_readings(df), checkup.hfr_readings(df)).set_index("loop")
    assert out.loc[0, "available_at"] == pytest.approx(t_end_eis)
    assert out.loc[0, "t"] < out.loc[0, "available_at"]  # t is the middle of the voltage tail, earlier
    assert out.loc[1, "available_at"] == pytest.approx(2.0 + 29 * SECOND)  # no EIS: the hold's last row


def test_wait_s():
    df = pd.concat([hold(1.0, 30), sweep(1.01, F, RE, IM), hold(2.0, 30, loop=1)])
    out = checkup.join_readings(checkup.hold_readings(df), checkup.hfr_readings(df)).set_index("loop")
    # hold's last row at 1.0 h + 29 s; first EIS point (f > 0) at 1.01 h + 6 s (0.01 h = 36 s)
    assert out.loc[0, "wait_s"] == pytest.approx(36 + 6 - 29)
    assert np.isnan(out.loc[1, "wait_s"])  # no EIS


# ---------- full data (skipped until `python -m pemwe.checkup` has been run) ----------

def test_crossing_never_spans_runs():
    """Review of steps 3b to 5, failure 1 (more5.py): a descending sweep interrupted by another label must not
    join points of two physical runs into one HFR crossing (it gave HFR 140.0 and no flag)."""
    df = pd.DataFrame({"tech": [3, 3, 5, 3], "loop": 0, "cyc": 0, "step": [0, 1, 0, 1], "i": 1.0, "V": 2.0,
                       "T": 80.0, "t": [1.0, 1.01, 2.0, 3.0], "f": [0, 2000, 0, 1000], "ReZ": [0, 0.03, 0, 0.04],
                       "neg_ImZ": [0, -0.001, 0, 0.001]})
    assert checkup.physical_runs(df).tolist() == [0, 0, 1, 2]
    r = checkup.join_readings(checkup.hold_readings(df), checkup.hfr_readings(df))
    r = r[r["tech"] == 3].iloc[0]
    assert np.isnan(r["HFR"]) and r["n_eis_sweeps"] == 2  # one sweep per run, neither crosses zero on its own


def test_hold_piece_never_spans_runs():
    """Two runs of one hold label less than 1.5 s apart (another label in between) are two pieces, not one."""
    df = pd.concat([rows([0, SECOND], 0, V=1.0), rows([1.5 * SECOND], 0, tech=5, V=9.0),
                    rows([2 * SECOND, 3 * SECOND], 0, V=2.0)], ignore_index=True)
    assert checkup.physical_runs(df).tolist() == [0, 0, 1, 2, 2]
    h = checkup.hold_readings(df)
    h3 = h[h["tech"] == 3].iloc[0]
    assert h3["n_hold_pieces"] == 2 and h3["n_tail"] == 2


needs_full = pytest.mark.skipif(
    not config.CHECKUP_PARQUET.exists(), reason="run `python -m pemwe.checkup` first"
)


@pytest.fixture(scope="module")
def full():
    return pd.read_parquet(config.CHECKUP_PARQUET)


@needs_full
@pytest.mark.parametrize("loop, V, HFR", [(0, 1.9243, 122.7), (1, 1.9194, 120.3)])
def test_full_early_values(full, loop, V, HFR):
    """Hand-checked values in CLAUDE.md: 3 A/cm², technique 3, cycle 2."""
    r = full[(full["tech"] == 3) & (full["cyc"] == 2) & (full["loop"] == loop) & (full["i_set"] == 3.0)]
    assert len(r) == 1
    assert r["V"].iloc[0] == pytest.approx(V, abs=0.00005)
    assert r["HFR"].iloc[0] == pytest.approx(HFR, abs=0.05)


@needs_full
def test_full_curve_counts(full):
    """Complete technique 3, cycle 2 curves (all 30 steps) that are available before each cut-off."""
    c2 = full[(full["tech"] == 3) & (full["cyc"] == 2)]
    per_loop = c2.groupby("loop").agg(n_steps=("step", "nunique"), t_end=("available_at", "max"))
    complete = per_loop[per_loop["n_steps"] == 30]
    counts = [int((complete["t_end"] < cut).sum()) for cut in (1000, 2000, 5000, config.T_CLEAN_MAX_H)]
    assert counts == [19, 39, 96, 261]


@needs_full
def test_full_ten_rows_are_ten_seconds(full):
    normal = full[~full["odd_hold"]]
    assert (normal["n_tail"] == config.HOLD_TAIL_ROWS).all()
    assert np.allclose(normal["tail_s"], 9.0, atol=0.01)


@needs_full
def test_full_odd_hold_count(full):
    assert int(full["odd_hold"].sum()) == 36


@needs_full
def test_full_reading_count(full):
    assert len(full) == 71_959


@needs_full
def test_full_missing_hfr_count(full):
    # 3 holds with no EIS, 1 sweep that never reaches zero, 1 EIS from another run (loop 264).
    # (70 before step 3b fixed the crossing rule.)
    assert int(full["HFR"].isna().sum()) == 5
    assert int(full["eis_other_run"].sum()) == 1
