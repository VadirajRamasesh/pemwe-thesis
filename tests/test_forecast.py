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
                rows.append({"cutoff_h": 1000, "tech": tech, "loop": loop, "cyc": cyc, "t": t, "V": v,
                             "resistance": r, "catalyst_rest": v - 1.18 - r,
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
