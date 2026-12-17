"""Step 3 tests: small made-up curves with known answers, then the targets on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, split

I_SET = np.asarray(config.I_SET)
LOW = I_SET <= config.TAFEL_I_SET_MAX + 1e-9


def curve(a=0.30, b=0.05, hfr=None, rest=0.020, noise=None, drop_steps=(), tech=3, loop=0, cyc=2):
    """A made-up check-up curve in the step-2 format: 30 readings, measured i = set i.

    Low steps follow V = E_rev + i x HFR + a + b x log10(i) exactly (plus noise, if given). The 3 A/cm² step
    has `rest` added on top. The steps in between get V = 1.5 V; the split must not use them.
    """
    hfr = np.where(LOW, 100.0, 120.0) if hfr is None else np.asarray(hfr, dtype=float)
    V = config.E_REV_V + I_SET * hfr / 1000 + a + b * np.log10(I_SET)
    V[~LOW] = 1.5
    V[-1] = config.E_REV_V + 3.0 * hfr[-1] / 1000 + a + b * np.log10(3.0) + rest
    if noise is not None:
        V[LOW] += noise
    df = pd.DataFrame({
        "tech": tech, "loop": loop, "cyc": cyc, "step": np.arange(0, 60, 2), "i_set": I_SET,
        "t": 100.0 + np.arange(30) / 60, "i": I_SET, "V": V, "T": 80.0, "HFR": hfr,
    })
    df["available_at"] = df["t"] + 2 / 60  # each EIS ends about 2 min after its voltage reading
    df["run"] = 0  # one physical run
    df = df[~df["step"].isin(drop_steps)].copy()
    df["run_over"] = df["step"] == df["step"].max()  # the run ends after the curve's last reading
    return df


# ---------- small made-up curves ----------

def test_exact_line_gives_exact_parts():
    r = split.split_curves(curve()).iloc[0]
    assert r["reason"] == "ok"
    assert r["fixed"] == pytest.approx(1.18)
    assert r["resistance"] == pytest.approx(3.0 * 0.120)  # 0.36 V
    assert r["catalyst"] == pytest.approx(0.30 + 0.05 * np.log10(3.0))
    assert r["rest"] == pytest.approx(0.020)
    assert r["tafel_mV_dec"] == pytest.approx(50.0)
    assert r["r2"] == pytest.approx(1.0)
    assert r["n_low"] == 10
    assert r["T"] == 80.0
    assert r["available_at"] == pytest.approx(100.0 + 29 / 60 + 2 / 60)  # the curve's last reading


def test_fit_matches_numpy_polyfit():
    noise = np.random.default_rng(0).normal(0, 0.002, 10)
    r = split.split_curves(curve(noise=noise)).iloc[0]
    y = 0.30 + 0.05 * np.log10(I_SET[LOW]) + noise
    b, a = np.polyfit(np.log10(I_SET[LOW]), y, 1)  # numpy's own straight-line fit
    assert r["b"] == pytest.approx(b)
    assert r["a"] == pytest.approx(a)
    assert r["r2"] == pytest.approx(np.corrcoef(np.log10(I_SET[LOW]), y)[0, 1] ** 2)


def test_missing_low_hfr_uses_nearest_step():
    df = curve(hfr=100.0 + np.arange(0, 60, 2))  # HFR 100 at step 0, 102 at step 2, 104 at step 4, ...
    df.loc[df["step"].isin([0, 4]), "HFR"] = np.nan  # the voltages stay; only these HFRs are missing
    # step 0: nearest known low step is step 2
    # step 4: steps 2 and 6 are equally near; the higher current (step 6) is used
    low = split.fill_low_hfr(df[LOW])
    used = dict(zip(low["step"], low["HFR_used"]))
    assert used[0] == 102.0
    assert used[4] == 106.0
    assert used[2] == 102.0  # a known value stays as it is
    assert int(low["hfr_filled"].sum()) == 2
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "ok"
    assert r["n_hfr_filled"] == 2
    assert r["n_low"] == 10


def test_missing_top_step_gives_no_split():
    r = split.split_curves(curve(drop_steps=[58])).iloc[0]
    assert r["reason"] == "missing 3 A/cm2 hold"
    assert np.isnan(r["catalyst"]) and np.isnan(r["rest"])


def test_missing_top_hfr_gives_no_split():
    df = curve()
    df.loc[df["step"] == 58, "HFR"] = np.nan  # the voltage stays; only its HFR is missing
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "missing 3 A/cm2 HFR"
    assert np.isnan(r["resistance"])


def test_missing_low_hold_gives_no_split():
    r = split.split_curves(curve(drop_steps=[0])).iloc[0]
    assert r["reason"] == "missing low-step hold"
    assert r["n_low"] == 9
    assert np.isnan(r["tafel_mV_dec"])


def test_mixed_runs_gives_no_split():
    df = curve()
    df.loc[df["step"] == 58, "run"] = 1  # the 3 A/cm² reading comes from another physical run
    df.loc[df["step"] == 56, "run_over"] = True  # the first run ends after step 56
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "mixed runs"
    assert r["n_runs"] == 2
    assert np.isnan(r["catalyst"])


def test_zero_current_gives_no_split():
    df = curve()
    df.loc[df["step"] == 0, "i"] = 0.0  # log10(0) would be minus infinity
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "non-positive current"
    assert np.isnan(r["catalyst"])


def test_empty_low_voltage_gives_no_split():
    df = curve()
    df.loc[df["step"] == 4, "V"] = np.nan
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "missing low-step hold"
    assert r["n_low"] == 9  # only usable steps are fitted


def test_non_finite_result_gives_no_split():
    df = curve()
    df.loc[df["i_set"] <= 0.1, "i"] = 0.05  # all low steps at one current: no line can be fitted
    r = split.split_curves(df).iloc[0]
    assert r["reason"] == "non-finite result"
    assert np.isnan(r["rest"])


def test_curve_waits_for_its_run_to_end():
    """Step 5b: while its run goes on (a cut-off inside the curve), a curve is left out, not reported unsplit."""
    df = curve(drop_steps=range(30, 60, 2))  # the readings so far: steps 0 to 28
    df["run_over"] = False
    assert len(split.split_curves(df)) == 0
    df.loc[df["step"] == 28, "run_over"] = True  # the run did end there (e.g. cut by a data gap)
    assert split.split_curves(df).iloc[0]["reason"] == "missing 3 A/cm2 hold"


def test_missing_e_rev_gives_no_split():
    """Review of steps 3b to 5, failure 2: a missing E_rev at a fitted step or at the 3 A/cm² step stops the split."""
    assert split.split_curves(curve().assign(e=config.E_REV_V), "e").iloc[0]["reason"] == "ok"
    for step in (0, 18, 58):  # first and last fitted low step, the 3 A/cm² step
        df = curve().assign(e=config.E_REV_V)
        df.loc[df["step"] == step, "e"] = np.nan
        r = split.split_curves(df, "e").iloc[0]
        assert r["reason"] == "missing E_rev" and np.isnan(r["catalyst"])


def check_up(noise=(None, None, None), drop_cycle=None):
    """Three made-up curves (cycles 0 to 2) of one check-up; cycle k starts k hours later."""
    parts = []
    for cyc in range(3):
        if cyc == drop_cycle:
            continue
        df = curve(noise=noise[cyc], cyc=cyc)
        df["t"] += cyc
        df["available_at"] += cyc
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def test_three_cycle_split_averages_the_cycles():
    n = np.random.default_rng(2).normal(0, 0.003, 10)
    r = check_up(noise=(n, -n, None))  # the noise cancels in the mean of the three cycles
    s = split.split_curves(r)
    s3 = split.three_cycle_split(r, s).set_index("cyc")
    exact = 0.30 + 0.05 * np.log10(3.0)
    assert s3["catalyst_3c"].tolist() == pytest.approx([exact] * 3)
    assert s3["tafel_mV_dec_3c"].tolist() == pytest.approx([50.0] * 3)
    per_curve = s.set_index("cyc")
    assert abs(per_curve.loc[0, "catalyst"] - exact) > 1e-4  # the single noisy curves miss it
    both = per_curve.join(s3[["catalyst_3c", "rest_3c"]])
    assert np.allclose(both["catalyst_3c"] + both["rest_3c"], both["catalyst"] + both["rest"])
    assert (s3["available_at"] == per_curve["available_at"].max()).all()  # final only once cycle 2 is


def test_three_cycle_split_needs_all_three_cycles():
    r = check_up(drop_cycle=2)
    assert len(split.three_cycle_split(r, split.split_curves(r))) == 0


# ---------- full data (skipped until `python -m pemwe.split` has been run) ----------

needs_full = pytest.mark.skipif(not config.SPLIT_PARQUET.exists(), reason="run `python -m pemwe.split` first")


@pytest.fixture(scope="module")
def full():
    return pd.read_parquet(config.SPLIT_PARQUET)


@needs_full
@pytest.mark.parametrize(
    "loop, V, resistance, catalyst, rest, tafel",
    [(1, 1.919, 0.361, 0.361, 0.018, 49.2), (260, 2.000, 0.391, 0.414, 0.015, 59.4)],
)
def test_full_reference_splits(full, loop, V, resistance, catalyst, rest, tafel):
    """Targets from CLAUDE.md and the handover (technique 3, cycle 2), each to half its last digit."""
    r = full[(full["tech"] == 3) & (full["cyc"] == 2) & (full["loop"] == loop)].iloc[0]
    assert r["fixed"] == pytest.approx(1.180)
    assert r["V"] == pytest.approx(V, abs=0.0005)
    assert r["resistance"] == pytest.approx(resistance, abs=0.0005)
    assert r["catalyst"] == pytest.approx(catalyst, abs=0.0005)
    assert r["rest"] == pytest.approx(rest, abs=0.0005)
    assert r["tafel_mV_dec"] == pytest.approx(tafel, abs=0.05)


@needs_full
def test_full_missing_e_rev_review_case():
    """Review failure 2 (a), audit5.py: technique 3, loop 1, cycle 2 with E_rev = 1.18 V as a column and NaN at
    step 0 gave reason ok, n_low 10, catalyst 0.317578 V and R² 0.475 instead of 0.360884 V."""
    rd = pd.read_parquet(config.CHECKUP_PARQUET)
    a = rd[(rd["tech"] == 3) & (rd["loop"] == 1) & (rd["cyc"] == 2)].assign(e=config.E_REV_V)
    assert split.split_curves(a, "e").iloc[0]["catalyst"] == pytest.approx(0.360884, abs=1e-6)
    a.loc[a["step"] == 0, "e"] = np.nan
    r = split.split_curves(a, "e").iloc[0]
    assert r["reason"] == "missing E_rev" and np.isnan(r["catalyst"])


@needs_full
def test_full_parts_add_up(full):
    ok = full[full["reason"] == "ok"]
    total = ok[["fixed", "resistance", "catalyst", "rest"]].sum(axis=1)
    assert np.allclose(total, ok["V"], rtol=0, atol=1e-9)


@needs_full
def test_full_counts(full):
    """Locks in the counts found in the first full run, so a later change can't alter them unnoticed."""
    assert len(full) == 2402
    assert int((full["reason"] == "ok").sum()) == 2397
    assert full.loc[full["reason"] != "ok", "reason"].value_counts().to_dict() == {
        "missing 3 A/cm2 hold": 4, "missing low-step hold": 1,
    }
    # Before step 5b, 2 curves mixed runs (technique 5, loop 264, cycles 0 and 1, after 13,600 h). With the first
    # run of each label, cycle 0 is whole and split (2,396 -> 2,397); cycle 1 still misses its 3 A/cm² hold.
    assert int((full["n_runs"] > 1).sum()) == 0


@needs_full
def test_full_temperature_stored(full):
    ok = full[full["reason"] == "ok"]
    assert ok["T"].notna().all()


@needs_full
def test_full_three_cycle_split():
    s3 = pd.read_parquet(config.SPLIT_3C_PARQUET)
    s = pd.read_parquet(config.SPLIT_PARQUET).merge(s3, on=split.CURVE, suffixes=("", "_3c"))
    assert len(s3) == 2_391 and s3.groupby(["tech", "loop"]).ngroups == 797  # of 2,396 split curves
    assert np.allclose(s["catalyst_3c"] + s["rest_3c"], s["catalyst"] + s["rest"])
    assert (s["available_at_3c"] >= s["available_at"]).all()
