"""Step 9b tests: steps 4b to 5 at any list of cut-offs (the alarm's decision times, TEST_RULES.md, R7).

flags.build_curves and temperature.build take a list of cut-offs (recovery.build follows the cut-offs it is given).
With the four forecast cut-offs in any order, mixed with other cut-offs and repeats, step 5's outputs for the four
must be exactly the saved ones, and each other cut-off's rows must be the same as when it is built on its own.
"""
import pathlib

import pandas as pd
import pytest

from pemwe import checkup, config, flags, recovery, temperature

DEFAULT = config.CUTOFFS_H + [config.T_CLEAN_MAX_H]
STEP9_CUTOFFS = pathlib.Path(__file__).with_name("no_peeking_cutoffs_step9.csv")
PER_CUTOFF = ["flags_at", "t_slopes", "curves_80", "recovery", "forecast_input"]
SAVED = {"curves": config.CURVES_PARQUET, "events": config.EVENTS_PARQUET, "flags_at": config.FLAGS_AT_PARQUET,
         "curves_t": config.CURVES_T_PARQUET, "t_slopes": config.SLOPES_PARQUET, "curves_80": config.CURVES_80_PARQUET,
         "recovery": config.RECOVERY_PARQUET, "forecast_input": config.FORECAST_INPUT_PARQUET}


def test_cutoff_list_is_sorted_without_repeats():
    assert flags.cutoff_list() == DEFAULT
    assert flags.cutoff_list([5000, 1000, 5000, 2000.5]) == [1000, 2000.5, 5000]


def test_build_refuses_a_cut_off_without_its_event_flags():
    """Without its flags snapshot a cut-off's curves would count as unflagged; the build stops before any work."""
    snap = pd.DataFrame({"cutoff_h": [1000, 2000]})
    with pytest.raises(ValueError, match=r"no event flags as known at the cut-offs \[3000\]"):
        temperature.build(None, None, snap, [1000, 2000, 3000])


# ---------- full data ----------

@pytest.fixture(scope="module")
def step3_outputs():
    if not all(f.exists() for f in [config.EC_PARQUET, *SAVED.values(), config.SPLIT_3C_PARQUET]):
        pytest.skip("run the pipeline up to `python -m pemwe.recovery` first")
    return (pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"], checkup.load_checkups(),
            pd.read_parquet(config.CHECKUP_PARQUET), pd.read_parquet(config.SPLIT_PARQUET),
            pd.read_parquet(config.SPLIT_3C_PARQUET))


def steps_4_to_5(step3_outputs, cutoffs):
    raw_t, raw, readings, splits, split_3c = step3_outputs
    curves, events, flags_at = flags.build_curves(raw_t, raw, readings, splits, cutoffs)
    curves_t, slopes, curves_80 = temperature.build(readings, curves, flags_at, cutoffs)
    r_hat, forecast_input = recovery.build(curves_t, curves_80, split_3c)
    return {"curves": curves, "events": events, "flags_at": flags_at, "curves_t": curves_t, "t_slopes": slopes,
            "curves_80": curves_80, "recovery": r_hat, "forecast_input": forecast_input}


def block(table, cutoffs):
    return table[table["cutoff_h"].isin(cutoffs)].reset_index(drop=True)


def test_step5_outputs_are_identical_with_any_list_of_cut_offs(step3_outputs):
    extra = pd.read_csv(STEP9_CUTOFFS).query("fast")["cutoff_h"].tolist()  # the 5 fast step 9 cut-offs (9a)
    mixed = list(reversed(DEFAULT)) + extra + [DEFAULT[0], extra[0]]  # out of order, with repeats
    got = steps_4_to_5(step3_outputs, mixed)
    for name, path in SAVED.items():  # the four forecast cut-offs: exactly the saved outputs
        mine = block(got[name], DEFAULT) if name in PER_CUTOFF else got[name]
        pd.testing.assert_frame_equal(mine, pd.read_parquet(path), check_exact=True,
                                      check_dtype=name not in PER_CUTOFF)  # cutoff_h is float with the extra ones
    for name in PER_CUTOFF:
        assert sorted(got[name]["cutoff_h"].unique()) == sorted(DEFAULT + extra)
    for cut in extra:  # each other cut-off: the same rows as when built on its own
        alone = steps_4_to_5(step3_outputs, [cut])
        for name in PER_CUTOFF:
            assert len(alone[name]) > 0
            pd.testing.assert_frame_equal(block(got[name], [cut]), alone[name], check_exact=True)
