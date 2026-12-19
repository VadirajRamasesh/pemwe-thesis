"""Step 8c tests: the main comparison and which part carries the miss, on made-up scores, then on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import compare, config, score

# made-up misses (mV) of the parts for each model; V = resistance + catalyst_rest for bias and end miss
RES = {"straight": (-10.0, -20.0), "flat": (-2.0, -4.0), "log": (-4.0, -8.0), "later_half": (-6.0, -12.0)}
CAT = {"straight": (20.0, 40.0), "flat": (-1.0, -2.0), "log": (-0.5, -1.0), "later_half": (12.0, 24.0)}
MAE_V = {"straight": 12.0, "flat": 5.0, "log": 4.6, "later_half": 7.0, "split": 6.2}


def made_up_scores():
    """Scores at 1,000 h (with the split forecast) and at 2,000 h (without it, as when a model has < 5 loops)."""
    rows = []
    for cutoff_h in [1000, 2000]:
        for model in RES:
            for part, (bias, end) in [("resistance", RES[model]), ("catalyst_rest", CAT[model]),
                                      ("V", (RES[model][0] + CAT[model][0], RES[model][1] + CAT[model][1]))]:
                rows.append({"cutoff_h": cutoff_h, "part": part, "model": model, "n": 30, "n_end": 5,
                             "bias_mV": bias, "mae_mV": MAE_V[model] if part == "V" else abs(bias),
                             "end_miss_mV": end})
    rows.append({"cutoff_h": 1000, "part": "V", "model": "split", "n": 30, "n_end": 5,
                 "bias_mV": RES["later_half"][0] + CAT["log"][0], "mae_mV": MAE_V["split"],
                 "end_miss_mV": RES["later_half"][1] + CAT["log"][1]})  # -6.5 and -13 mV
    return pd.DataFrame(rows)


T_CHECKUPS = [1_100.0 + 450 * k for k in range(25)] + [12_700.0, 12_900.0, 13_100.0, 13_300.0, 13_500.0]


def made_up_errors(scores):
    """Errors at each check-up for every scored forecast: technique 5, loops 1 to 30, the last 5 in the end window
    (t from 12,600 h), matching n = 30 and n_end = 5. Only the check-ups matter to the checks, not the errors."""
    rows = [{"cutoff_h": r.cutoff_h, "part": r.part, "model": r.model, "tech": 5, "loop": k + 1, "t": t, "error": 0.0}
            for r in scores.itertuples() for k, t in enumerate(T_CHECKUPS)]
    return pd.DataFrame(rows)


def made_up():
    """Scores as score.score_tables writes them (the split forecast's bias moved to its diagnostics, R6), the errors
    at each check-up and the diagnostics."""
    s = made_up_scores()
    is_split = s["model"] == "split"
    diagnostics = s.loc[is_split, ["cutoff_h", "part", "model", "n", "bias_mV"]].assign(kind="overall")
    err = made_up_errors(s)
    s.loc[is_split, "bias_mV"] = np.nan
    return s, err, diagnostics


def test_comparison_by_hand():
    comp = compare.comparison_table(*made_up()[:2]).set_index(["cutoff_h", "model"])
    assert len(comp) == 8
    straight = comp.loc[(1000, "straight")]
    assert straight["split_mae_mV"] == 6.2 and straight["split_end_miss_mV"] == -13.0
    assert straight["mae_split_minus_model_mV"] == pytest.approx(6.2 - 12.0)
    assert straight["abs_end_split_minus_model_mV"] == pytest.approx(13.0 - 20.0)  # V straight end miss -20 + 40
    assert comp.loc[(1000, "log"), "abs_end_split_minus_model_mV"] == pytest.approx(13.0 - 9.0)  # -8 - 1
    assert comp.loc[2000, ["split_mae_mV", "mae_split_minus_model_mV"]].isna().all().all()  # no split at 2,000 h


def test_miss_by_part_by_hand():
    miss = compare.miss_by_part(*made_up()).set_index(["cutoff_h", "model"])
    assert len(miss) == 5 + 4  # four models and the split at 1,000 h; four models at 2,000 h
    split = miss.loc[(1000, "split")]
    assert split["resistance_model"] == "later_half" and split["catalyst_rest_model"] == "log"
    assert (split["bias_V_mV"], split["bias_resistance_mV"], split["bias_catalyst_rest_mV"]) == (-6.5, -6.0, -0.5)
    assert (split["end_miss_V_mV"], split["end_miss_resistance_mV"], split["end_miss_catalyst_rest_mV"]) == (-13, -12, -1)
    straight = miss.loc[(2000, "straight")]
    assert straight["resistance_model"] == "straight" and straight["end_miss_V_mV"] == 20.0
    assert (straight["end_miss_resistance_mV"], straight["end_miss_catalyst_rest_mV"]) == (-20.0, 40.0)


def test_parts_must_add_up_to_v():
    s, err, diagnostics = made_up()
    s.loc[(s["cutoff_h"] == 1000) & (s["part"] == "V") & (s["model"] == "straight"), "end_miss_mV"] += 0.01
    with pytest.raises(ValueError, match="end_miss does not add up"):
        compare.miss_by_part(s, err, diagnostics)


def test_the_split_bias_comes_from_its_diagnostics():
    """Codex fix 5: the split forecast's bias is a diagnostic; without it the miss by part is refused."""
    s, err, diagnostics = made_up()
    with pytest.raises(ValueError, match="diagnostics do not match"):
        compare.miss_by_part(s, err, diagnostics.iloc[0:0])
    diagnostics.loc[:, "bias_mV"] += 0.01  # a wrong bias no longer adds up
    with pytest.raises(ValueError, match="bias does not add up"):
        compare.miss_by_part(s, err, diagnostics)


def one(d, cutoff_h, part, model):
    return (d["cutoff_h"] == cutoff_h) & (d["part"] == part) & (d["model"] == model)


def test_same_check_ups_are_required():
    """A forecast scored on fewer check-ups (one left out) is refused."""
    s, err, _ = made_up()
    s.loc[one(s, 1000, "V", "split"), "n"] = 29
    err = err[~(one(err, 1000, "V", "split") & (err["loop"] == 3))]
    with pytest.raises(ValueError, match="same check-ups"):
        compare.comparison_table(s, err)
    s, err, diagnostics = made_up()
    s.loc[one(s, 2000, "resistance", "later_half"), "n"] = 29
    err = err[~(one(err, 2000, "resistance", "later_half") & (err["loop"] == 3))]
    with pytest.raises(ValueError, match="same check-ups"):
        compare.miss_by_part(s, err, diagnostics)


@pytest.mark.parametrize("loop", [3, 28])  # one before the end window, one in it
def test_same_check_ups_not_only_the_same_number(loop):
    """Codex fix 4: the same number of check-ups, but one different, is refused (in the comparison and in the
    miss by part)."""
    s, err, diagnostics = made_up()
    err.loc[one(err, 1000, "V", "split") & (err["loop"] == loop), "loop"] = 31
    with pytest.raises(ValueError, match="same check-ups"):
        compare.comparison_table(s, err)
    with pytest.raises(ValueError, match="same check-ups"):
        compare.miss_by_part(s, err, diagnostics)
    s, err, diagnostics = made_up()
    err.loc[one(err, 2000, "catalyst_rest", "flat") & (err["loop"] == loop), "loop"] = 31
    compare.comparison_table(s, err)  # the comparison reads only V
    with pytest.raises(ValueError, match="same check-ups"):
        compare.miss_by_part(s, err, diagnostics)


def test_errors_must_match_the_scores():
    s, err, _ = made_up()
    err = err[~(one(err, 1000, "V", "log") & (err["loop"] == 30))]  # n_end in the scores is still 5
    with pytest.raises(ValueError, match="do not match the scores"):
        compare.comparison_table(s, err)


# ---------- full data ----------

@pytest.fixture(scope="module")
def full_scores():
    if not (config.TRUTH_PARQUET.exists() and config.FORECASTS_PARQUET.exists()):
        pytest.skip("run `python -m pemwe.score` and `python -m pemwe.forecast` first")
    truth = pd.read_parquet(config.TRUTH_PARQUET)
    forecasts = pd.read_parquet(config.FORECASTS_PARQUET)
    err = compare.errors_at_checkups(forecasts, truth)
    scores, _, diagnostics = score.score_tables(err, truth)
    return scores, err, diagnostics


def test_full_comparison(full_scores):
    """First seen on 18 Dec 2026 (step 8c); development evidence (R1)."""
    comp = compare.comparison_table(*full_scores[:2]).set_index(["cutoff_h", "model"])
    assert len(comp) == 12 and comp["split_mae_mV"].notna().all()
    assert comp["mae_split_minus_model_mV"].tolist() == pytest.approx(
        [2.42, 20.67, 27.55, 18.20, -6.58, 0.21, 8.31, 26.99, 13.06, -16.07, -10.62, -1.58], abs=0.01)
    assert comp["abs_end_split_minus_model_mV"].tolist() == pytest.approx(
        [3.54, 49.43, 59.43, 34.34, -8.19, 6.21, 18.75, 59.01, 24.97, -25.28, -16.66, -0.40], abs=0.01)


def test_full_miss_by_part(full_scores):
    miss = compare.miss_by_part(*full_scores).set_index(["cutoff_h", "model"])
    assert len(miss) == 15
    split = miss.xs("split", level="model")
    assert split["end_miss_resistance_mV"].tolist() == pytest.approx([-114.65, -68.49, -26.32], abs=0.01)
    assert split["end_miss_catalyst_rest_mV"].tolist() == pytest.approx([-4.34, 2.22, 1.27], abs=0.01)
    # the main model's small V miss at 5,000 h is two part misses of opposite sign
    assert miss.loc[(5000, "straight"), ["end_miss_resistance_mV", "end_miss_catalyst_rest_mV"]].tolist() == \
        pytest.approx([-44.23, 44.33], abs=0.01)
