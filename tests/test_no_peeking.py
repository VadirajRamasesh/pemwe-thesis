"""No-peeking test (steps 3b and 4c): nothing may depend on data after its available_at or its cut-off.

For each cut-off c, the raw check-up rows are cut at t < c BEFORE processing, and steps 2 and 3 are run on what
is left. Every full-data reading, split and three-cycle split with available_at < c must come out exactly the same. This must hold
for every cut-off the forecasts use, and also for a cut-off in the middle of an EIS sweep (76.25 h: loop 1's
3 A/cm² sweep runs from about 76.24 to 76.32 h).

Steps 4c and 5: at each forecast cut-off (and 13,600 h), all raw rows are cut at t < c and steps 2 to 5 are run on
what is left: every curve with available_at < c (flags, substituted temperature, E_rev(T) split), the temperature
slopes of that cut-off, its parts corrected to 80 °C, its recovery r_hat and its forecast input (recovered level)
must come out exactly the same as from the full data.
"""
import pandas as pd
import pytest

from pemwe import checkup, config, flags, recovery, split, temperature

CUTS = [76.25, 1000, 2000, 5000, config.T_CLEAN_MAX_H]

needs_full = pytest.mark.skipif(not config.EC_PARQUET.exists(), reason="run `python -m pemwe.load` first")


def steps_2_and_3(raw):
    readings = checkup.join_readings(checkup.hold_readings(raw), checkup.hfr_readings(raw))
    splits = split.split_curves(readings)
    return readings, splits, split.three_cycle_split(readings, splits)


@pytest.fixture(scope="module")
def raw():
    return checkup.load_checkups()


@pytest.fixture(scope="module")
def full(raw):
    return steps_2_and_3(raw)


@needs_full
@pytest.mark.parametrize("cut", CUTS)
def test_no_peeking(raw, full, cut):
    cut_readings, cut_splits, cut_3c = steps_2_and_3(raw[raw["t"] < cut])
    for full_table, cut_table, keys in [(full[0], cut_readings, checkup.KEYS), (full[1], cut_splits, split.CURVE),
                                        (full[2], cut_3c, split.CURVE)]:
        expected = full_table[full_table["available_at"] < cut].set_index(keys).sort_index()
        got = cut_table.set_index(keys).reindex(expected.index)
        assert len(expected) > 0
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@pytest.fixture(scope="module")
def raw_t():
    return pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"]


def steps_4_to_5(raw, raw_t, readings, splits, three_cycle):
    curves, _ = flags.build_curves(raw_t, raw, readings, splits)
    curves_t, slopes, curves_80 = temperature.build(readings, curves)
    return (curves_t, slopes, curves_80) + recovery.build(curves_t, curves_80, three_cycle)


@pytest.fixture(scope="module")
def full_4c(raw, raw_t, full):
    return steps_4_to_5(raw, raw_t, *full)


@needs_full
@pytest.mark.parametrize("cut", config.CUTOFFS_H + [config.T_CLEAN_MAX_H])
def test_no_peeking_temperature_and_recovery(raw, raw_t, full_4c, cut):
    cut_raw = raw[raw["t"] < cut]
    curves_t, slopes, curves_80, r_hat, forecast_input = steps_4_to_5(cut_raw, raw_t[raw_t < cut], *steps_2_and_3(cut_raw))
    full_curves_t, full_slopes, full_curves_80, full_r_hat, full_forecast_input = full_4c
    expected = full_curves_t[full_curves_t["available_at"] < cut].set_index(split.CURVE).sort_index()
    got = curves_t.set_index(split.CURVE).reindex(expected.index)
    assert len(expected) > 0
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)
    for got_table, full_table in [(slopes, full_slopes), (curves_80, full_curves_80), (r_hat, full_r_hat),
                                  (forecast_input, full_forecast_input)]:
        mine = full_table[full_table["cutoff_h"] == cut].reset_index(drop=True)
        assert len(mine) > 0
        pd.testing.assert_frame_equal(got_table[got_table["cutoff_h"] == cut].reset_index(drop=True), mine,
                                      check_dtype=False)


@needs_full
def test_loop1_split_waits_for_its_eis(full):
    """The leak the review found: loop 1's 3 A/cm² voltage is read before 76.25 h, but its EIS ends after it."""
    s = full[1]
    r = s[(s["tech"] == 3) & (s["cyc"] == 2) & (s["loop"] == 1)].iloc[0]
    assert r["t"] < 76.25 <= r["available_at"]
