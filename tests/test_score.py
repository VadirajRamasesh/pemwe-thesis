"""Step 7a tests: the truth for scoring and the noise floor, on small made-up cases and on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, score


def made_up():
    """forecast_input-like rows (blocks 1,000 and 13,600 h; techniques 3 and 5; loops 1 to 3; cycles 0 to 2) and
    the matching curves table. In the 13,600 h block, technique 5, loop 3 lacks cycle 2, and the curve of loop 2,
    cycle 1 has T_unreliable. Loop 1, cycle 0 has low R² (must not matter)."""
    rows, curves = [], []
    for block in (1000, 13600):
        for tech in (3, 5):
            for loop in (1, 2, 3):
                for cyc in (0, 1, 2):
                    if block == 13600 and tech == 5 and loop == 3 and cyc == 2:
                        continue
                    v = 1.90 + 0.001 * loop + 0.0001 * cyc + (0.5 if block == 1000 else 0.0) + (0.2 if tech == 3 else 0.0)
                    rows.append({"cutoff_h": block, "tech": tech, "loop": loop, "cyc": cyc,
                                 "t": 50.0 * loop + 25 * (tech == 5) + cyc, "available_at": 50.0 * loop + 25 * (tech == 5) + cyc + 0.5,
                                 "V": v, "resistance": 0.36, "catalyst_rest": v - 1.18 - 0.36, "catalyst_3c": 0.35})
                    if block == 13600:
                        curves.append({"tech": tech, "loop": loop, "cyc": cyc, "event_overlap": False,
                                       "first_after_event": False, "T_unreliable": tech == 5 and loop == 2 and cyc == 1,
                                       "low_r2": loop == 1 and cyc == 0})
    return pd.DataFrame(rows), pd.DataFrame(curves)


def test_truth_table_means_three_cycles_of_technique_5():
    fin, curves = made_up()
    truth = score.truth_table(fin, curves).set_index("loop")
    assert list(truth.index) == [1, 2, 3] and set(truth["tech"]) == {5}  # technique 3 and the 1,000 h block not used
    assert truth.loc[1, "V"] == pytest.approx(1.901 + 0.0001)  # mean over cycles 0, 1, 2 of the 13,600 h block
    assert truth.loc[1, "t"] == pytest.approx(76.0)
    assert truth.loc[1, "available_at_first"] == pytest.approx(75.5) and truth.loc[1, "available_at"] == pytest.approx(77.5)
    assert truth["use"].to_dict() == {1: True, 2: False, 3: False}  # loop 2: T_unreliable; loop 3: only two curves
    assert bool(truth.loc[2, "T_unreliable"]) and truth.loc[3, "n_curves"] == 2
    assert (truth["catalyst_3c_note"] == score.CATALYST_3C_WARNING).all()  # Codex fix 7


def test_truth_table_refuses_a_curve_missing_from_curves():
    fin, curves = made_up()
    t5_first = (curves["tech"] == 5) & (curves["loop"] == 1) & (curves["cyc"] == 0)  # technique 3 is never merged
    with pytest.raises(ValueError, match="missing"):
        score.truth_table(fin, curves[~t5_first])


def test_noise_floor():
    truth = pd.DataFrame({
        "loop": [1, 2, 3, 4, 5, 7, 8],
        "V": [0.0, 0.001, 0.0, 0.001, 0.0, 0.5, 0.9],  # loops 5 and 7 are not neighbours; loop 8 is not used
        "use": [True, True, True, True, True, True, False],
        "available_at_first": [50.0, 100, 150, 200, 250, 350, 400],
        "available_at": [52.0, 102, 152, 202, 252, 352, 402],
    })
    # differences +1, -1, +1, -1 mV: standard deviation sqrt(4/3) mV, divided by sqrt(2)
    assert score.noise_floor(truth, "V") == pytest.approx(0.001 * np.sqrt(4 / 3) / np.sqrt(2))
    # from 100 h on (loops 2 to 5): differences -1, +1, -1 mV
    d = np.array([-1.0, 1.0, -1.0])
    assert score.noise_floor(truth, "V", from_h=100) == pytest.approx(0.001 * d.std(ddof=1) / np.sqrt(2))
    assert np.isnan(score.noise_floor(truth, "V", from_h=250))  # no pair left


def made_up_scoring():
    """Used truth check-ups of loops 1 to 8 (loop 3 not used) and one model's forecasts at them."""
    t = [1100.0, 1900.0, 2500.0, 3100.0, 12_000.0, 12_700.0, 13_000.0, 13_500.0]
    truth = pd.DataFrame({"tech": 5, "loop": range(1, 9), "t": t, "available_at_first": [x + 1 for x in t],
                          "available_at": [x + 3 for x in t], "use": [True, True, False, True, True, True, True, True],
                          "V": [1.900, 1.901, 1.902, 1.903, 1.950, 1.960, 1.970, 1.980]})
    fc = np.array([1.901, 1.899, 1.902, 1.903, 1.940, 1.940, 1.940, 1.940])  # errors +1, -2, (0), 0, -10, -20, -30, -40 mV
    forecasts = pd.DataFrame({"cutoff_h": 1000, "part": "V", "model": "straight", "tech": 5, "loop": range(1, 9),
                              "t": t, "forecast": fc, "se": 0.001, "low": fc - 0.005, "high": fc + 0.005})
    return truth, forecasts


def test_errors_use_only_used_check_ups():
    truth, forecasts = made_up_scoring()
    err = score.errors(forecasts, truth, "V").set_index("loop")
    assert list(err.index) == [1, 2, 4, 5, 6, 7, 8]
    assert 1000 * err.loc[1, "error"] == pytest.approx(1.0) and 1000 * err.loc[8, "error"] == pytest.approx(-40.0)
    assert err["outside"].tolist() == [False, False, False, True, True, True, True]  # band +-5 mV
    with pytest.raises(ValueError, match="time"):
        score.errors(forecasts.assign(t=forecasts["t"] + 1), truth, "V")


@pytest.mark.parametrize("late", [13_600.0, 13_700.0, np.nan])
def test_the_scorer_refuses_truth_available_at_or_after_13600_h(late):
    """Codex fix 2: a used truth check-up that became available at or after 13,600 h (or is not dated) is an error
    in the scores and in the noise floor; one that is not used is fine."""
    truth, forecasts = made_up_scoring()
    bad = truth.copy()
    bad.loc[7, "available_at"] = late  # loop 8, used
    with pytest.raises(ValueError, match="13,600 h"):
        score.errors(forecasts, bad, "V")
    with pytest.raises(ValueError, match="13,600 h"):
        score.noise_floor(bad, "V")
    bad.loc[7, "use"] = False
    assert len(score.errors(forecasts, bad, "V")) == 6


def test_useful_until():
    g = pd.DataFrame({"t": [1.0, 2, 3, 4, 5, 6, 7, 8], "outside": [False, True, True, False, True, True, True, False]})
    assert score.useful_until(g.sample(frac=1, random_state=0)) == 5.0  # sorted by t first
    assert np.isnan(score.useful_until(g.assign(outside=[True, True, False] * 2 + [True, True])))


def test_score_tables_by_hand():
    truth, forecasts = made_up_scoring()
    scores, by_h, diagnostics = score.score_tables(score.errors(forecasts, truth, "V"), truth)
    assert diagnostics.empty  # no split forecast here
    row = scores.iloc[0]
    e = np.array([1.0, -2, 0, -10, -20, -30, -40])
    assert row["n"] == 7 and row["bias_mV"] == pytest.approx(e.mean()) and row["mae_mV"] == pytest.approx(np.abs(e).mean())
    assert row["rmse_mV"] == pytest.approx(np.sqrt(np.mean(e ** 2)))
    assert row["end_miss_mV"] == pytest.approx(-30.0) and row["n_end"] == 3  # t from 12,600 h on: -20, -30, -40
    assert row["coverage"] == pytest.approx(3 / 7) and row["band_width_mV"] == pytest.approx(10.0)
    assert row["useful_until_h"] == 12_000.0
    assert row["noise_floor_mV"] == pytest.approx(1000 * score.noise_floor(truth, "V", 1000))
    by = by_h.set_index("from_h")
    assert list(by.index) == [0.0, 2000.0, 11_000.0, 12_000.0]  # hours after the cut-off; 1,000- holds only loop 3 (not used)
    assert by.loc[0.0, "n"] == 2 and by.loc[0.0, "bias_mV"] == pytest.approx(-0.5)  # 1,100 and 1,900 h
    assert by.loc[11_000.0, "n"] == 2 and by.loc[11_000.0, "mae_mV"] == pytest.approx(15.0)  # 12,000 and 12,700 h


def test_forecasts_without_a_band_score_mae_and_end_miss_only():
    """Step 8b: the split forecast has no band, so the band scores are NaN. R6 scores it by MAE and end miss only
    (Codex fix 5): its bias, RMSE and per-1,000 h rows are diagnostics, not scores."""
    truth, forecasts = made_up_scoring()
    split = forecasts.assign(model="split", se=np.nan, low=np.nan, high=np.nan)
    scores, by_h, diagnostics = score.score_tables(score.errors(split, truth, "V"), truth)
    row = scores.iloc[0]
    assert row["model"] == "split" and row["n"] == 7 and row["mae_mV"] == pytest.approx(103 / 7)
    assert row["end_miss_mV"] == pytest.approx(-30.0) and row["note"] == score.SPLIT_NOTE
    assert row[["bias_mV", "rmse_mV", "coverage", "band_width_mV", "useful_until_h"]].isna().all()
    assert by_h.empty  # its per-1,000 h rows are diagnostics
    d = diagnostics.set_index("kind")
    e = np.array([1.0, -2, 0, -10, -20, -30, -40])
    assert d.loc["overall", "n"] == 7 and d.loc["overall", "bias_mV"] == pytest.approx(e.mean())
    assert d.loc["overall", "rmse_mV"] == pytest.approx(np.sqrt(np.mean(e ** 2)))
    assert d.loc["per_1000_h", "n"].sum() == 7 and (diagnostics["note"] == score.DIAGNOSTIC_NOTE).all()
    # the same numbers as when the split forecast was scored like a model (before fix 5)
    named, named_h, _ = score.score_tables(score.errors(split.assign(model="straight"), truth, "V"), truth)
    assert d.loc["overall", ["n", "bias_mV", "rmse_mV"]].tolist() == named.loc[0, ["n", "bias_mV", "rmse_mV"]].tolist()
    cols = ["from_h", "to_h", "n", "bias_mV", "mae_mV", "rmse_mV"]
    assert d.loc["per_1000_h", cols].to_numpy().tolist() == named_h[cols].to_numpy().tolist()
    mixed = forecasts.copy()
    mixed.loc[0, "low"] = np.nan
    with pytest.raises(ValueError, match="band"):
        score.score_tables(score.errors(mixed, truth, "V"), truth)


def test_catalyst_3c_scores_carry_the_noise_warning():
    truth, forecasts = made_up_scoring()
    truth["catalyst_3c"] = truth["V"]
    both = pd.concat([forecasts, forecasts.assign(part="catalyst_3c")], ignore_index=True)
    err = pd.concat([score.errors(both, truth, p) for p in ["V", "catalyst_3c"]], ignore_index=True)
    scores, by_h, _ = score.score_tables(err, truth)
    notes = scores.set_index("part")["note"]
    assert notes["V"] == "" and notes["catalyst_3c"] == score.CATALYST_3C_WARNING
    by_part = by_h.groupby("part")["note"].agg(set)  # Codex fix 7: the horizon rows carry it too
    assert by_part["V"] == {""} and by_part["catalyst_3c"] == {score.CATALYST_3C_WARNING}
    assert score.catalyst_3c_note(["V", "catalyst_3c", "resistance"]) == ["", score.CATALYST_3C_WARNING, ""]
    assert "4,640 h" in score.CATALYST_3C_WARNING and "6.8 to 9.6 mV" in score.CATALYST_3C_WARNING


# ---------- full data ----------

needs_full = pytest.mark.skipif(not config.FORECAST_INPUT_PARQUET.exists(), reason="run `python -m pemwe.recovery` first")


@pytest.fixture(scope="module")
def full_truth():
    fin = pd.read_parquet(config.FORECAST_INPUT_PARQUET)
    curves = pd.read_parquet(config.CURVES_PARQUET)
    return fin, curves, score.truth_table(fin, curves)


@needs_full
def test_full_truth(full_truth):
    fin, curves, truth = full_truth
    assert len(truth) == 259 and (truth["n_curves"] == 3).all()
    t5 = fin[(fin["cutoff_h"] == config.T_CLEAN_MAX_H) & (fin["tech"] == 5)]
    assert not t5["shifted"].any()  # technique 5 is on the recovered level as measured
    assert (truth["available_at"] < config.T_CLEAN_MAX_H).all()
    # left out exactly the check-ups with a curve that has a final event or temperature flag
    flagged = curves[(curves["tech"] == 5) & curves["clean"] & curves[score.FLAGS].any(axis=1)]
    assert set(truth.loc[~truth["use"], "loop"]) == set(flagged["loop"])
    assert int(truth["use"].sum()) == 236
    assert [int(truth[f].sum()) for f in score.FLAGS] == [0, 10, 13]  # event overlap, first after event, cold spell


@needs_full
def test_full_noise_floor(full_truth):
    truth = full_truth[2]
    got = [1000 * score.noise_floor(truth, "V", c) for c in config.CUTOFFS_H]
    assert got == pytest.approx([1.4656, 1.5075, 1.6982], abs=1e-3)  # mV, from 1,000, 2,000 and 5,000 h on


@needs_full
def test_full_scores_of_v(full_truth):
    if not config.FORECASTS_PARQUET.exists():
        pytest.skip("run `python -m pemwe.forecast` first")
    truth = full_truth[2]
    forecasts = pd.read_parquet(config.FORECASTS_PARQUET)
    scores, by_h, diagnostics = score.score_tables(score.errors(forecasts, truth, "V"), truth)
    s = scores.set_index(["cutoff_h", "model"])
    for cutoff_h, n in [(1000, 217), (2000, 198), (5000, 141)]:  # the used check-ups after each cut-off
        assert (s.xs(cutoff_h, level="cutoff_h")["n"] == n).all()
    assert (s["n_end"] == 19).all()
    # first scores, seen on 18 Dec 2026 (step 7d); a change here means the forecasts or the truth changed
    straight = s.xs("straight", level="model")
    assert straight["mae_mV"].tolist() == pytest.approx([57.28, 39.24, 3.84], abs=0.01)
    assert straight["end_miss_mV"].tolist() == pytest.approx([115.44, 74.46, 0.09], abs=0.01)
    assert s.loc[(2000, "later_half"), "coverage"] == 1.0 and np.isnan(s.loc[(2000, "later_half"), "useful_until_h"])
    assert by_h.groupby(["cutoff_h", "model"])["n"].sum().tolist() == [217] * 4 + [198] * 4 + [141] * 4
    per_h = diagnostics[diagnostics["kind"] == "per_1000_h"]  # the split forecast's (Codex fix 5)
    assert per_h.groupby("cutoff_h")["n"].sum().tolist() == [217, 198, 141]
    # step 8b: the split forecast, first seen on 18 Dec 2026; no band, so no coverage
    split = s.xs("split", level="model")
    assert split["mae_mV"].tolist() == pytest.approx([59.70, 32.66, 16.90], abs=0.01)
    assert split["end_miss_mV"].tolist() == pytest.approx([-118.98, -66.27, -25.06], abs=0.01)
    assert split[["bias_mV", "rmse_mV", "coverage", "band_width_mV", "useful_until_h"]].isna().all().all()


@needs_full
def test_full_scores_of_the_parts(full_truth):
    """Step 8a: first scores of the parts, seen on 18 Dec 2026."""
    if not config.FORECASTS_PARQUET.exists():
        pytest.skip("run `python -m pemwe.forecast` first")
    truth = full_truth[2]
    forecasts = pd.read_parquet(config.FORECASTS_PARQUET)
    err = pd.concat([score.errors(forecasts, truth, p) for p in score.PARTS], ignore_index=True)
    scores, _, diagnostics = score.score_tables(err, truth)
    s = scores.set_index(["part", "model"])
    d = diagnostics[diagnostics["kind"] == "overall"].set_index(["part", "model"])
    assert s.loc[("resistance", "straight"), "mae_mV"].tolist() == pytest.approx([103.89, 49.55, 28.25], abs=0.01)
    assert s.loc[("catalyst_rest", "log"), "mae_mV"].tolist() == pytest.approx([4.49, 1.94, 1.97], abs=0.01)
    assert s.loc[("catalyst_3c", "log"), "mae_mV"].tolist() == pytest.approx([26.20, 20.67, 7.87], abs=0.01)
    assert (s.loc["catalyst_3c", "note"] == score.CATALYST_3C_WARNING).all()
    assert (s.loc[("V", "split"), "note"] == score.SPLIT_NOTE).all()
    assert (s.drop(index="catalyst_3c").drop(index=("V", "split"))["note"] == "").all()
    # bias and end miss add up: V = 1.18 V + resistance + catalyst_rest on the same check-ups (one model at a time)
    for col in ["bias_mV", "end_miss_mV"]:
        added = s.loc["resistance", col] + s.loc["catalyst_rest", col]
        assert s.loc["V", col].drop(index="split").to_numpy() == pytest.approx(added.to_numpy(), abs=1e-9)
        # step 8b: the split forecast = 1.18 V + later-half resistance + ln(t) catalyst_rest, so its misses add up too
        # (its bias is a diagnostic, Codex fix 5)
        added = s.loc[("resistance", "later_half"), col].to_numpy() + s.loc[("catalyst_rest", "log"), col].to_numpy()
        got = (d if col == "bias_mV" else s).loc[("V", "split"), col].to_numpy()
        assert got == pytest.approx(added, abs=1e-9)


def test_full_outputs_carry_the_catalyst_3c_warning():
    """Codex fix 7: every written step 7 and 8 output that shows catalyst_3c carries its noise warning (R3)."""
    files = [config.TRUTH_PARQUET, config.FORECAST_FITS_PARQUET, config.FORECASTS_PARQUET, config.SCORES_PARQUET,
             config.SCORES_BY_HORIZON_PARQUET]
    if not all(f.exists() for f in files):
        pytest.skip("run the pipeline up to `python -m pemwe.score --forecasts` first")
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    assert "catalyst_3c" in truth and (truth["catalyst_3c_note"] == score.CATALYST_3C_WARNING).all()
    for f in files[1:]:
        d = pd.read_parquet(f)
        is_3c = d["part"] == "catalyst_3c"
        assert is_3c.any() and (d.loc[is_3c, "note"] == score.CATALYST_3C_WARNING).all(), f.name
        assert not d.loc[~is_3c, "note"].str.contains("catalyst part on its own").any(), f.name
