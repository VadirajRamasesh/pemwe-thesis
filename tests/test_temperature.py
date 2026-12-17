"""Step 4c tests: small made-up cases with known answers, then the temperature results on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, temperature

I_SET = np.asarray(config.I_SET)
LOW = I_SET <= config.TAFEL_I_SET_MAX + 1e-9


def curve(T, a=0.30, b=0.05, rest=0.020):
    """A made-up check-up curve (as in test_split.py): low steps follow V = 1.18 + i x HFR + a + b x log10(i)
    exactly, the 3 A/cm² step has `rest` on top. T: the temperature of each of the 30 readings (or one value)."""
    hfr = np.where(LOW, 100.0, 120.0)
    V = config.E_REV_V + I_SET * hfr / 1000 + a + b * np.log10(I_SET)
    V[~LOW] = 1.5
    V[-1] = config.E_REV_V + 3.0 * hfr[-1] / 1000 + a + b * np.log10(3.0) + rest
    df = pd.DataFrame({
        "tech": 3, "loop": 0, "cyc": 2, "step": np.arange(0, 60, 2), "i_set": I_SET,
        "t": 100.0 + np.arange(30) / 60, "i": I_SET, "V": V, "T": T, "HFR": hfr,
    })
    df["available_at"] = df["t"] + 2 / 60
    df["run"] = 0
    df["run_over"] = df["step"] == 58
    return df


# ---------- small made-up cases ----------


def test_e_rev():
    assert temperature.e_rev(80.0) == pytest.approx(1.18)
    assert temperature.e_rev(70.0) == pytest.approx(1.18 + 0.0085)  # cooler: higher reversible voltage


def test_temperature_used_takes_earlier_loops_only(monkeypatch):
    monkeypatch.setattr(config, "COLD_SPELLS_H", [(100.0, 200.0)])
    # Step 0 of tech 3, cycle 2 in 8 loops: 6 before the spell, 1 inside, 1 after. Loop 5 is read before the
    # spell but only final (available_at) after it starts, so it must not be used.
    t = [10.0, 20.0, 30.0, 40.0, 50.0, 99.95, 150.0, 250.0]
    r = pd.DataFrame({
        "tech": 3, "loop": range(8), "cyc": 2, "step": 0, "t": t, "available_at": np.add(t, 0.1),
        "T": [70.0, 71.0, 72.0, 73.0, 74.0, 75.0, 25.0, 99.0],
    })
    other_step = r.assign(step=2, T=[60.0] * 6 + [26.0, 60.0])  # step 2 must only use step 2 readings
    out = temperature.temperature_used(pd.concat([r, other_step], ignore_index=True))
    assert out["T_substituted"].tolist() == ([False] * 6 + [True, False]) * 2
    # inside the spell: median of the last 5 usable loops (70 to 74 °C) = 72 °C; all others as measured
    assert out["T_used"].tolist() == [70, 71, 72, 73, 74, 75, 72, 99] + [60] * 6 + [60, 60]


def test_split_t_uniform_temperature():
    s80 = temperature.split_t(curve(80.0)).iloc[0]
    assert s80["fixed_T"] == pytest.approx(1.18)
    assert s80["catalyst_T"] == pytest.approx(0.30 + 0.05 * np.log10(3.0))
    assert s80["rest_T"] == pytest.approx(0.020)
    s70 = temperature.split_t(curve(70.0)).iloc[0]
    # 10 K cooler everywhere: E_rev is 8.5 mV higher at every step, so 8.5 mV moves from catalyst to fixed
    assert s70["fixed_T"] == pytest.approx(1.18 + 0.0085)
    assert s70["catalyst_T"] == pytest.approx(s80["catalyst_T"] - 0.0085)
    assert s70["rest_T"] == pytest.approx(0.020)
    assert s70["tafel_mV_dec_T"] == pytest.approx(50.0)
    assert s70["T_used"] == 70.0


def test_split_t_cooling_over_the_low_steps_tilts_the_tafel_line():
    # the low steps cool by 3 K per decade of current (as in the data): T = 80 - 3 x log10(i / 0.01)
    T = np.where(LOW, 80.0 - 3.0 * np.log10(I_SET / 0.01), 80.0)
    s = temperature.split_t(curve(T)).iloc[0]
    # E_rev rises by 0.85 mV/K x 3 K = 2.55 mV per decade, so the Tafel slope falls by 2.55 mV/dec
    assert s["tafel_mV_dec_T"] == pytest.approx(50.0 - 2.55)
    assert s["fixed_T"] + 3.0 * 0.120 + s["catalyst_T"] + s["rest_T"] == pytest.approx(curve(80.0)["V"].iloc[-1])


def test_fit_slope_exact_line():
    x = np.arange(10.0)
    f = temperature.fit_slope(x, 2 + 3 * x, cluster=np.arange(10))
    assert f["slope"] == pytest.approx(3.0)
    assert f["se"] == pytest.approx(0.0, abs=1e-12)
    assert f["loo_rms_with"] == pytest.approx(0.0, abs=1e-9) and f["loo_rms_without"] > 1


def test_fit_slope_matches_polyfit_clusters_and_leave_one_out():
    rng = np.random.default_rng(1)
    x = rng.normal(0, 1, 40)
    y = 1 + 0.5 * x + rng.normal(0, 0.3, 40)
    cl = np.arange(40) // 2  # 20 clusters of 2 pairs
    f = temperature.fit_slope(x, y, cl)
    assert f["slope"] == pytest.approx(np.polyfit(x, y, 1)[0])
    assert (f["n_pairs"], f["n_loops"]) == (40, 20)
    # every pair twice inside its own cluster adds no information: the clustered standard error must not change
    f2 = temperature.fit_slope(np.r_[x, x], np.r_[y, y], np.r_[cl, cl])
    assert f2["slope"] == pytest.approx(f["slope"]) and f2["se"] == pytest.approx(f["se"])
    # leave one cluster out, by hand with numpy
    e_with, e_without = [], []
    for g in range(20):
        keep = cl != g
        b, a = np.polyfit(x[keep], y[keep], 1)
        e_with += list(y[~keep] - a - b * x[~keep])
        e_without += list(y[~keep] - y[keep].mean())
    assert f["loo_rms_with"] == pytest.approx(np.sqrt(np.mean(np.square(e_with))))
    assert f["loo_rms_without"] == pytest.approx(np.sqrt(np.mean(np.square(e_without))))


def test_fit_slope_blocked_leaves_out_the_neighbouring_loops():
    """Step 5b: predicting loop k, the fit also leaves out loops k - 1 and k + 1 (by loop number: loop 10 and 11 are
    missing here, so loop 9's neighbours are loop 8 alone, and loop 12's are loop 13 alone)."""
    rng = np.random.default_rng(2)
    x = rng.normal(0, 1, 40)
    y = 1 + 0.5 * x + rng.normal(0, 0.3, 40)
    loops = np.r_[np.arange(10), np.arange(12, 22)].repeat(2)  # 20 loops of 2 pairs, with a hole
    f = temperature.fit_slope(x, y, loops, block=1)
    assert f["slope"] == pytest.approx(np.polyfit(x, y, 1)[0])  # the slope itself is not changed by the block
    e_with, e_without = [], []
    for k in np.unique(loops):
        out, keep = loops == k, np.abs(loops - k) > 1
        b, a = np.polyfit(x[keep], y[keep], 1)
        e_with += list(y[out] - a - b * x[out])
        e_without += list(y[out] - y[keep].mean())
    assert f["loo_rms_with"] == pytest.approx(np.sqrt(np.mean(np.square(e_with))))
    assert f["loo_rms_without"] == pytest.approx(np.sqrt(np.mean(np.square(e_without))))
    assert temperature.fit_slope(x, y, loops, block=0)["loo_rms_with"] != pytest.approx(f["loo_rms_with"])


def made_up_curves():
    c = pd.DataFrame({
        "tech": [3, 3, 3, 3, 5], "loop": [1, 2, 4, 5, 2], "cyc": 2, "reason": "ok", "reason_T": "ok",
        "T_unreliable": False, "event_overlap": False, "first_after_event": False,
        "available_at": [50.0, 100.0, 200.0, 250.0, 110.0], "t": [49.0, 99.0, 199.0, 249.0, 109.0],
        "T_used": [80.0, 79.0, 78.0, 80.0, 75.0],
    })
    for i, part in enumerate(temperature.PARTS):
        c[part] = 1.0 + i + 0.001 * c["loop"] ** 2
    return c


def test_loop_pairs():
    c = made_up_curves()
    d = temperature.loop_pairs(c, cutoff_h=1000)
    # only consecutive loops of the same curve type: 1 -> 2 and 4 -> 5 (2 -> 4 skips a loop; tech 5 is alone)
    assert d[["tech", "loop"]].values.tolist() == [[3, 2], [3, 5]]
    assert d["T_used"].tolist() == [-1.0, 2.0]
    assert d["V"].tolist() == pytest.approx([0.003, 0.009])
    assert len(temperature.loop_pairs(c, cutoff_h=240)) == 1  # loop 5 is only available at 250 h
    c.loc[0, "T_unreliable"] = True
    assert temperature.loop_pairs(c, cutoff_h=1000)["loop"].tolist() == [5]
    c.loc[3, "first_after_event"] = True
    assert len(temperature.loop_pairs(c, cutoff_h=1000)) == 0


def test_to_80():
    c = made_up_curves()
    slopes = pd.concat([pd.DataFrame({"cutoff_h": cut, "part": temperature.PARTS, "slope": -0.0003,
                                      "used": [p == "resistance" for p in temperature.PARTS]}) for cut in (240, 1000)])
    out = temperature.to_80(c, slopes, cutoff_h=240).set_index(["tech", "loop"])
    assert out.index.tolist() == [(3, 1), (3, 2), (3, 4), (5, 2)]  # only curves available before 240 h
    r = out.loc[(5, 2)]
    src = c.iloc[4]
    assert r["resistance_80"] == pytest.approx(src["resistance"] - (-0.0003) * (75.0 - 80.0))  # corrected
    assert r["catalyst_80"] == src["catalyst"] and r["rest_T_80"] == src["rest_T"]           # not used: as is
    assert r["V_80"] == pytest.approx(1.18 + r["resistance_80"] + r["catalyst_80"] + r["rest_80"])
    assert r["V_T_80"] == pytest.approx(1.18 + r["resistance_80"] + r["catalyst_T_80"] + r["rest_T_80"])
    assert temperature.to_80(c, slopes, cutoff_h=1000)["cutoff_h"].eq(1000).all()


# ---------- full data (skipped until `python -m pemwe.temperature` has been run) ----------

needs_full = pytest.mark.skipif(not config.CURVES_80_PARQUET.exists(), reason="run `python -m pemwe.temperature` first")


@pytest.fixture(scope="module")
def full():
    return {
        "readings": pd.read_parquet(config.CHECKUP_PARQUET),
        "curves_t": pd.read_parquet(config.CURVES_T_PARQUET),
        "slopes": pd.read_parquet(config.SLOPES_PARQUET),
        "curves_80": pd.read_parquet(config.CURVES_80_PARQUET),
    }


@needs_full
def test_full_missing_temperature_review_case(full):
    """Review failure 2 (b): technique 3, loop 1, cycle 2 with T = NaN at step 0 gave catalyst_T 0.310881 V
    instead of 0.351311 V."""
    rd = full["readings"]
    b = rd[(rd["tech"] == 3) & (rd["loop"] == 1) & (rd["cyc"] == 2)].copy()
    assert temperature.split_t(b).iloc[0]["catalyst_T"] == pytest.approx(0.351311, abs=1e-6)
    b.loc[b["step"] == 0, "T"] = np.nan
    r = temperature.split_t(b).iloc[0]
    assert r["reason_T"] == "missing E_rev" and np.isnan(r["catalyst_T"])


@needs_full
def test_full_substituted_temperatures(full):
    r = temperature.temperature_used(full["readings"])
    sub = r[r["T_substituted"]]
    assert len(sub) == 1_530 + 3 + 743  # the readings in the three cold spells (step 4b)
    assert sub["T_used"].between(70, 81).all() and r["T_used"].notna().all()
    assert (r.loc[~r["T_substituted"], "T_used"] == r.loc[~r["T_substituted"], "T"]).all()


@needs_full
def test_full_t_split_adds_up(full):
    c = full["curves_t"]
    ok = c["reason"] == "ok"
    t_cols = ["fixed_T", "catalyst_T", "rest_T", "tafel_mV_dec_T", "r2_T"]
    assert np.isfinite(c.loc[ok, t_cols]).all().all() and c.loc[~ok, t_cols].isna().all().all()
    total = c["fixed_T"] + c["resistance"] + c["catalyst_T"] + c["rest_T"]
    assert np.allclose(total[ok], c.loc[ok, "V"], atol=1e-9)
    assert len(c) == 2_402 and c["fixed"].dropna().eq(config.E_REV_V).all()  # the constant columns stay


@needs_full
def test_full_size_of_the_difference(full):
    c = full["curves_t"]
    ok = c[(c["reason"] == "ok") & c["clean"]]
    # locked in from the first run (medians over the 1,561 clean splits)
    assert 1000 * (ok["catalyst_T"] - ok["catalyst"]).median() == pytest.approx(-10.75, abs=0.01)
    assert 1000 * (ok["rest_T"] - ok["rest"]).median() == pytest.approx(9.54, abs=0.01)
    assert (ok["tafel_mV_dec_T"] - ok["tafel_mV_dec"]).median() == pytest.approx(-2.68, abs=0.01)


@needs_full
def test_full_slopes(full):
    s = full["slopes"].set_index(["cutoff_h", "part"])
    used = full["slopes"][full["slopes"]["used"]].groupby("cutoff_h")["part"].apply(sorted).to_dict()
    # locked in from the first run
    assert used == {
        1_000: ["catalyst_T", "rest_T"],
        2_000: ["catalyst_T", "rest", "rest_T"],
        5_000: ["catalyst_T", "resistance", "rest_T"],
        13_600: ["catalyst_T", "resistance"],
    }
    assert 1000 * s.loc[(13_600, "V"), "slope"] == pytest.approx(-0.505, abs=0.001)
    assert 1000 * s.loc[(13_600, "resistance"), "slope"] == pytest.approx(-0.285, abs=0.001)
    assert s.loc[(13_600, "HFR"), "slope"] == pytest.approx(-0.095, abs=0.001)
    assert s["n_loops"].tolist()[::len(temperature.PARTS)] == [18, 38, 96, 248]


@needs_full
def test_full_curves_80(full):
    c, c80 = full["curves_t"], full["curves_80"]
    for cut, n in c80.groupby("cutoff_h").size().items():
        assert n == int(((c["reason"] == "ok") & (c["available_at"] < cut)).sum())
        assert (c80.loc[c80["cutoff_h"] == cut, "available_at"] < cut).all()
    assert int((c80["cutoff_h"] == config.T_CLEAN_MAX_H).sum()) == 1_561
