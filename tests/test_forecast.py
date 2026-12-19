"""Step 7b tests: the four models and the band, on small made-up cases with known answers, then on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, forecast, score, temperature


def made_up(n_loops=20, value=lambda t: 1.9 + 0.0 * t, noise=0.0, seed=1):
    """forecast_input-like rows of the 1,000 h block: techniques 3 and 5, cycles 0 to 2, one loop every 50 h.
    V = value(t) + noise; resistance and catalyst_rest add up to V - 1.18."""
    rng = np.random.default_rng(seed)
    rows = []
    for loop in range(n_loops):
        for tech in (3, 5):
            for cyc in (0, 1, 2):
                t = 10.0 + 50 * loop + 25 * (tech == 5) + cyc
                v = value(t) + noise * rng.standard_normal()
                r = 0.36 + 0.5 * noise * rng.standard_normal()
                rows.append({"cutoff_h": 1000, "tech": tech, "loop": loop, "cyc": cyc, "t": t,
                             "available_at": t + 0.5, "available_at_3c": t + 0.5, "V": v,
                             "resistance": r, "catalyst_rest": v - 1.18 - r, "catalyst_3c": 0.35,
                             "event_overlap": False, "first_after_event": False})
    return pd.DataFrame(rows)


def test_fit_rows_use_only_their_block_and_no_event_flags():
    d = made_up(n_loops=4)
    d.loc[0, "event_overlap"] = True
    d.loc[1, "first_after_event"] = True
    d.loc[2, "V"] = np.nan
    other = d.assign(cutoff_h=2000)
    rows = forecast.fit_rows(pd.concat([d, other]), 1000, "V")
    assert len(rows) == len(d) - 3 and set(rows["cutoff_h"]) == {1000}


@pytest.mark.parametrize("part", ["V", "resistance", "catalyst_rest", "catalyst_3c"])
@pytest.mark.parametrize("late", [1000.0, 1500.0, np.nan])
def test_fit_rows_refuse_a_row_final_at_or_after_the_cut_off(part, late):
    """Codex fix 1: a row in the block that became final at or after the cut-off (or is not dated) is an error,
    even with an event flag or no value, whatever the block label says."""
    d = made_up(n_loops=4)
    assert len(forecast.fit_rows(d, 1000, part)) == len(d)  # the honest block passes
    d.loc[5, ["available_at", "event_overlap", part]] = [late, True, np.nan]
    with pytest.raises(ValueError, match="became final at or after the cut-off"):
        forecast.fit_rows(d, 1000, part)


@pytest.mark.parametrize("late", [1000.0, 1500.0, np.nan])
def test_fit_rows_refuse_a_late_three_cycle_value(late):
    """Codex fix 1: for catalyst_3c, a value whose three-cycle fit became final at or after the cut-off (or is not
    dated) is an error; the other parts do not read available_at_3c, and a row with no catalyst_3c value is fine."""
    d = made_up(n_loops=4)
    d.loc[5, "available_at_3c"] = late
    for part in ["V", "resistance", "catalyst_rest"]:
        assert len(forecast.fit_rows(d, 1000, part)) == len(d)
    with pytest.raises(ValueError, match="catalyst_3c values"):
        forecast.fit_rows(d, 1000, "catalyst_3c")
    d.loc[5, "catalyst_3c"] = np.nan  # no three-cycle value: nothing to date
    assert len(forecast.fit_rows(d, 1000, "catalyst_3c")) == len(d) - 1


def test_models_recover_known_shapes():
    straight = forecast.fit_model(made_up(value=lambda t: 1.9 + 2e-5 * t), "V", "straight", 1000)
    assert straight["a"] == pytest.approx(1.9) and straight["b"] == pytest.approx(2e-5)
    log = forecast.fit_model(made_up(value=lambda t: 1.9 + 0.003 * np.log(t)), "V", "log", 1000)
    assert log["a"] == pytest.approx(1.9) and log["b"] == pytest.approx(0.003)
    # a kink at 500 h: the later-half line sees only the second line
    kink = made_up(value=lambda t: np.where(t < 500, 2.0 - 1e-4 * t, 1.9 + 1e-5 * t))
    later = forecast.fit_model(kink, "V", "later_half", 1000)
    assert later["a"] == pytest.approx(1.9) and later["b"] == pytest.approx(1e-5)
    assert later["t_first"] >= 500 and later["n_rows"] == int((kink["t"] >= 500).sum())
    flat = forecast.fit_model(kink, "V", "flat", 1000)
    assert flat["a"] == pytest.approx(kink.loc[kink["t"] >= 500, "V"].mean()) and flat["b"] == 0.0


def test_clustered_slope_error_matches_step_4c():
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    fit = forecast.fit_model(d, "V", "straight", 1000)
    same = temperature.fit_slope(d["t"], d["V"], d["loop"])
    assert fit["b"] == pytest.approx(same["slope"]) and np.sqrt(fit["var_b"]) == pytest.approx(same["se"])


def test_flat_variance_by_hand():
    d = made_up(noise=0.002)
    fit = forecast.fit_model(d, "V", "flat", 1000)
    rows = d[d["t"] >= 500]
    e = rows["V"] - rows["V"].mean()
    g = rows["loop"].nunique()
    assert fit["var_a"] == pytest.approx(g / (g - 1) * (e.groupby(rows["loop"]).sum() ** 2).sum() / len(rows) ** 2)


def test_s_divides_by_n_minus_p():
    """Vadi, step 7 Q2: s = sqrt(sum of squared check-up residuals / (n - p)), p = 2 (lines) or 1 (flat)."""
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    for model, rows in [("straight", d), ("log", d), ("later_half", d[d["t"] >= 500]), ("flat", d[d["t"] >= 500])]:
        fit = forecast.fit_model(d, "V", model, 1000)
        x = 0.0 if model == "flat" else forecast.x_of(rows["t"], model)
        r = (rows["V"] - fit["a"] - fit["b"] * x).groupby([rows["tech"], rows["loop"]]).mean()
        n, p = len(r), forecast.MODELS[model]
        assert fit["n_checkups"] == n and p == (1 if model == "flat" else 2)
        assert fit["s"] == pytest.approx(np.sqrt(np.sum(r ** 2) / (n - p)))
        assert fit["s"] > np.sqrt(np.sum(r ** 2) / n)  # wider than dividing by n


def test_band_by_hand():
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    fit = forecast.fit_model(d, "V", "straight", 1000)
    got = forecast.predict(fit, [2000.0, 13000.0])
    for t, row in zip([2000.0, 13000.0], got.itertuples()):
        se = np.sqrt(fit["var_a"] + 2 * t * fit["cov_ab"] + t * t * fit["var_b"])
        half = 1.645 * np.sqrt(se ** 2 + fit["s"] ** 2)
        assert row.forecast == pytest.approx(fit["a"] + fit["b"] * t) and row.se == pytest.approx(se)
        assert row.low == pytest.approx(row.forecast - half) and row.high == pytest.approx(row.forecast + half)
    flat = forecast.predict(forecast.fit_model(d, "V", "flat", 1000), [2000.0, 13000.0])
    assert flat["forecast"].nunique() == 1 and flat["se"].nunique() == 1  # the flat band does not widen


def test_at_least_five_loops():
    assert np.isnan(forecast.fit_model(made_up(n_loops=4), "V", "straight", 1000)["a"])
    assert np.isfinite(forecast.fit_model(made_up(n_loops=5), "V", "straight", 1000)["a"])
    # later_half and flat count only their own loops: with 15 loops (to 737 h) exactly 5 lie at or after 500 h;
    # with 14, only 4, so the flat line (last 500 h) gives no forecast
    short = made_up(n_loops=15)
    assert forecast.fit_model(short, "V", "later_half", 1000)["n_loops"] == 5
    assert np.isnan(forecast.fit_model(made_up(n_loops=14), "V", "flat", 1000)["a"])


def test_log_needs_positive_t():
    with pytest.raises(ValueError, match="t > 0"):
        forecast.x_of([0.0, 10.0], "log")


def test_sum_of_part_fits_is_the_fit_of_v():
    """Least squares is linear in the data: for each model, V from the parts equals the model fitted to V
    (TEST_RULES.md, R6, change of 18 Dec)."""
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    for model in forecast.MODELS:
        v, r, c = (forecast.fit_model(d, part, model, 1000) for part in ["V", "resistance", "catalyst_rest"])
        assert v["a"] == pytest.approx(1.18 + r["a"] + c["a"]) and v["b"] == pytest.approx(r["b"] + c["b"])


def test_forecasts_only_at_truth_check_ups_after_the_cut_off():
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    truth = pd.DataFrame({"tech": 5, "loop": [18, 19, 20, 30], "t": [937.0, 987.0, 1037.0, 1537.0],
                          "available_at_first": [935.5, 999.0, 1035.5, 1535.5]})
    fits, got = forecast.forecasts_table(d, truth, ["V"], [1000])
    assert len(fits) == 4 and len(got) == 4 * 2  # four models, check-ups of loops 20 and 30 only
    assert set(got["loop"]) == {20, 30}
    for model in forecast.MODELS:
        mine = got[got["model"] == model].reset_index(drop=True)
        expected = forecast.predict(forecast.fit_model(d, "V", model, 1000), [1037.0, 1537.0])
        pd.testing.assert_frame_equal(mine[expected.columns], expected)


def made_up_forecasts():
    """Forecast rows of three check-ups at two cut-offs: the split's two models, plus models it must not use."""
    rows = []
    for cutoff_h, loops in [(1000, [20, 21, 22]), (2000, [40, 41, 42])]:
        for k, loop in enumerate(loops):
            t = 25.0 + 50 * loop
            for part, model, value in [("resistance", "later_half", 0.37 + 0.001 * k),
                                       ("resistance", "straight", 9.0),
                                       ("catalyst_rest", "log", 0.38 + 0.002 * k),
                                       ("catalyst_rest", "later_half", 9.0),
                                       ("V", "log", 9.0)]:
                rows.append({"cutoff_h": cutoff_h, "part": part, "model": model, "tech": 5, "loop": loop, "t": t,
                             "forecast": value, "se": 0.001, "low": value - 0.002, "high": value + 0.002})
    return pd.DataFrame(rows)


def test_split_forecast_is_the_sum_by_hand():
    got = forecast.split_forecast(made_up_forecasts()).set_index(["cutoff_h", "loop"])
    assert len(got) == 6 and (got["part"] == "V").all() and (got["model"] == "split").all()
    for cutoff_h, first in [(1000, 20), (2000, 40)]:
        for k in range(3):
            row = got.loc[(cutoff_h, first + k)]
            assert row["forecast"] == pytest.approx(1.18 + (0.37 + 0.001 * k) + (0.38 + 0.002 * k), abs=1e-15)
            assert row["t"] == 25.0 + 50 * (first + k) and row["tech"] == 5
    assert got[["se", "low", "high"]].isna().all().all()  # no band (R6: MAE and end miss only)


def test_split_forecast_needs_both_models():
    f = made_up_forecasts()
    mask = (f["part"] == "catalyst_rest") & (f["model"] == "log") & (f["cutoff_h"] == 1000)
    f.loc[mask, ["forecast", "se", "low", "high"]] = np.nan  # as when the ln(t) curve has fewer than 5 loops
    got = forecast.split_forecast(f)
    assert got.loc[got["cutoff_h"] == 1000, "forecast"].isna().all()
    assert got.loc[got["cutoff_h"] == 2000, "forecast"].notna().all()


def test_split_forecast_refuses_mismatched_check_ups():
    f = made_up_forecasts()
    with pytest.raises(ValueError, match="same check-ups"):
        forecast.split_forecast(f.drop(index=f.index[(f["part"] == "resistance") & (f["loop"] == 21)]))
    shifted = f["t"].where(~((f["part"] == "catalyst_rest") & (f["loop"] == 41)), f["t"] + 1)
    with pytest.raises(ValueError, match="same time"):
        forecast.split_forecast(f.assign(t=shifted))
    with pytest.raises(ValueError, match="no log forecasts of catalyst_rest"):
        forecast.split_forecast(f[f["part"] != "catalyst_rest"])


def test_split_forecast_from_the_fits():
    """The split from forecasts_table equals 1.18 V + predict() of its two fits."""
    d = made_up(value=lambda t: 1.9 + 2e-5 * t, noise=0.002)
    truth = pd.DataFrame({"tech": 5, "loop": [20, 30], "t": [1037.0, 1537.0], "available_at_first": [1035.5, 1535.5]})
    _, f = forecast.forecasts_table(d, truth, ["resistance", "catalyst_rest"], [1000])
    got = forecast.split_forecast(f)
    r = forecast.predict(forecast.fit_model(d, "resistance", "later_half", 1000), truth["t"])
    c = forecast.predict(forecast.fit_model(d, "catalyst_rest", "log", 1000), truth["t"])
    assert got["forecast"].to_numpy() == pytest.approx(1.18 + r["forecast"].to_numpy() + c["forecast"].to_numpy(),
                                                       abs=1e-15)


# ---------- full data ----------

needs_full = pytest.mark.skipif(not config.FORECAST_INPUT_PARQUET.exists(), reason="run `python -m pemwe.recovery` first")


@pytest.fixture(scope="module")
def full_fits():
    fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    return forecast.fits_table(fin, ["V", "resistance", "catalyst_rest"], config.CUTOFFS_H)


@needs_full
def test_full_every_model_fits_v(full_fits):
    v = full_fits[full_fits["part"] == "V"].set_index(["cutoff_h", "model"])
    assert v["a"].notna().all() and (v["n_loops"] >= forecast.MIN_LOOPS).all()
    assert v.loc[(1000, "straight"), "n_loops"] == 19 and v.loc[(1000, "later_half"), "n_loops"] == 10
    assert (v.xs("later_half", level="model")["t_first"] >= np.array(config.CUTOFFS_H) / 2).all()


@needs_full
def test_full_sum_of_part_fits_is_the_fit_of_v(full_fits):
    f = full_fits.set_index(["cutoff_h", "model", "part"])
    for cutoff_h in config.CUTOFFS_H:
        for model in forecast.MODELS:
            v, r, c = (f.loc[(cutoff_h, model, p)] for p in ["V", "resistance", "catalyst_rest"])
            assert v["a"] == pytest.approx(1.18 + r["a"] + c["a"], abs=1e-12)
            assert v["b"] == pytest.approx(r["b"] + c["b"], abs=1e-12)



@needs_full
def test_full_forecasts_of_v():
    fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    truth = pd.read_parquet(config.TRUTH_PARQUET) if config.TRUTH_PARQUET.exists() else None
    if truth is None:
        pytest.skip("run `python -m pemwe.score` first")
    fits, got = forecast.forecasts_table(fin, truth, ["V"], config.CUTOFFS_H)
    for cutoff_h in config.CUTOFFS_H:
        n = int((truth["available_at_first"] >= cutoff_h).sum())
        assert (got["cutoff_h"] == cutoff_h).sum() == 4 * n
    assert got[["forecast", "se", "low", "high"]].notna().all().all()
    assert ((got["low"] < got["forecast"]) & (got["forecast"] < got["high"])).all()


@needs_full
def test_full_forecasts_of_the_parts():
    """Step 8a: every part at every cut-off; catalyst_3c only from check-ups complete before the cut-off."""
    if not config.TRUTH_PARQUET.exists():
        pytest.skip("run `python -m pemwe.score` first")
    fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    fits, got = forecast.forecasts_table(fin, truth, score.PARTS, config.CUTOFFS_H)
    assert fits["a"].notna().all() and len(fits) == 4 * 4 * 3  # parts x models x cut-offs
    for cutoff_h in config.CUTOFFS_H:
        n = int((truth["available_at_first"] >= cutoff_h).sum())
        assert (got[got["cutoff_h"] == cutoff_h].groupby("part").size() == 4 * n).all()
        rows = forecast.fit_rows(fin, cutoff_h, "catalyst_3c")
        assert (rows["available_at_3c"] < cutoff_h).all()
        assert len(rows) <= len(forecast.fit_rows(fin, cutoff_h, "V"))


@needs_full
def test_full_split_forecast():
    """Step 8b: a split forecast of V at every truth check-up after every cut-off (both models fit everywhere)."""
    if not config.TRUTH_PARQUET.exists():
        pytest.skip("run `python -m pemwe.score` first")
    fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    _, f = forecast.forecasts_table(fin, truth, ["resistance", "catalyst_rest"], config.CUTOFFS_H)
    got = forecast.split_forecast(f)
    for cutoff_h in config.CUTOFFS_H:
        assert (got["cutoff_h"] == cutoff_h).sum() == int((truth["available_at_first"] >= cutoff_h).sum())
    assert got["forecast"].notna().all() and got[["se", "low", "high"]].isna().all().all()
    keys = ["cutoff_h", "tech", "loop"]
    r = f[(f["part"] == "resistance") & (f["model"] == "later_half")].set_index(keys)["forecast"]
    c = f[(f["part"] == "catalyst_rest") & (f["model"] == "log")].set_index(keys)["forecast"]
    by_hand = (1.18 + r + c).loc[got.set_index(keys).index]
    assert got["forecast"].to_numpy() == pytest.approx(by_hand.to_numpy(), abs=1e-15)
