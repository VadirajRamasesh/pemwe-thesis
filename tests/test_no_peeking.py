"""No-peeking test (step 3b): nothing in steps 2 and 3 may depend on data after its available_at.

For each cut-off c, the raw check-up rows are cut at t < c BEFORE processing, and steps 2 and 3 are run on what
is left. Every full-data reading and split with available_at < c must come out exactly the same. This must hold
for every cut-off the forecasts use, and also for a cut-off in the middle of an EIS sweep (76.25 h: loop 1's
3 A/cm² sweep runs from about 76.24 to 76.32 h).
"""
import pandas as pd
import pytest

from pemwe import checkup, config, split

CUTS = [76.25, 1000, 2000, 5000, config.T_CLEAN_MAX_H]

needs_full = pytest.mark.skipif(not config.EC_PARQUET.exists(), reason="run `python -m pemwe.load` first")


def steps_2_and_3(raw):
    readings = checkup.join_readings(checkup.hold_readings(raw), checkup.hfr_readings(raw))
    return readings, split.split_curves(readings)


@pytest.fixture(scope="module")
def raw():
    return checkup.load_checkups()


@pytest.fixture(scope="module")
def full(raw):
    return steps_2_and_3(raw)


@needs_full
@pytest.mark.parametrize("cut", CUTS)
def test_no_peeking(raw, full, cut):
    cut_readings, cut_splits = steps_2_and_3(raw[raw["t"] < cut])
    for full_table, cut_table, keys in [(full[0], cut_readings, checkup.KEYS), (full[1], cut_splits, split.CURVE)]:
        expected = full_table[full_table["available_at"] < cut].set_index(keys).sort_index()
        got = cut_table.set_index(keys).reindex(expected.index)
        assert len(expected) > 0
        pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@needs_full
def test_loop1_split_waits_for_its_eis(full):
    """The leak the review found: loop 1's 3 A/cm² voltage is read before 76.25 h, but its EIS ends after it."""
    s = full[1]
    r = s[(s["tech"] == 3) & (s["cyc"] == 2) & (s["loop"] == 1)].iloc[0]
    assert r["t"] < 76.25 <= r["available_at"]
