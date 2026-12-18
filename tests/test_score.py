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
    })
    # differences +1, -1, +1, -1 mV: standard deviation sqrt(4/3) mV, divided by sqrt(2)
    assert score.noise_floor(truth, "V") == pytest.approx(0.001 * np.sqrt(4 / 3) / np.sqrt(2))
    # from 100 h on (loops 2 to 5): differences -1, +1, -1 mV
    d = np.array([-1.0, 1.0, -1.0])
    assert score.noise_floor(truth, "V", from_h=100) == pytest.approx(0.001 * d.std(ddof=1) / np.sqrt(2))
    assert np.isnan(score.noise_floor(truth, "V", from_h=250))  # no pair left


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
