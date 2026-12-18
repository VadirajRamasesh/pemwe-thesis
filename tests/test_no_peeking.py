"""No-peeking test (steps 3b and 4c): nothing may depend on data after its available_at or its cut-off.

For each cut-off c, the raw check-up rows are cut at t < c BEFORE processing, and steps 2 and 3 are run on what
is left. Every full-data reading, split and three-cycle split with available_at < c must come out exactly the same. This must hold
for every cut-off the forecasts use, and also for a cut-off in the middle of an EIS sweep (76.25 h: loop 1's
3 A/cm² sweep runs from about 76.24 to 76.32 h).

Steps 4c and 5: at each forecast cut-off (and 13,600 h), all raw rows are cut at t < c and steps 2 to 5 are run on
what is left: every curve with available_at < c (flags, substituted temperature, E_rev(T) split), the temperature
slopes of that cut-off, its parts corrected to 80 °C, its recovery r_hat and its forecast input (recovered level)
must come out exactly the same as from the full data.

No check-up spans a forecast cut-off, so the three-cycle rule (a value is final only once cycle 2 is) is also
tested at an extra cut-off inside a check-up: 3,024 h, in cycle 2 of technique 5, loop 57 (3,023.21 to
3,024.75 h, its 3 A/cm² hold at 3,024.67 h), when cycles 0 and 1 are final (step 3 and steps 4c to 5).

Step 5b: every comparison runs both ways (the cut run may hold no row that the full data does not have before
the cut-off, and none may be missing), and four stress cut-offs from the Codex review are regression cases, for
steps 2 to 3 and 4c to 5: 76.28 h (loop 1's 3 A/cm² sweep still running), 2,345 h (inside the 2,344 h power
maintenance gap: an open gap), 5,050 h (before the 5,057 h extraction is documented; loop 97 cycle 0 later has a
restart stub) and 5,058 h (5,057 h documented, its gap not yet 0.5 h long: pending). The event flags in curves_t
are hindsight and are not compared; the flags as known at the cut-off are, in curves_80 and forecast_input.

Step 7e: wherever the forecast input is compared (1,000, 2,000, 3,024, 5,000 and 13,600 h and the stress cut-offs
from 76.28 h on), a forecast of V made at that cut-off must use the same rows both ways and give the same fits of
the four models and the same forecasts and bands.

Step 8d: the same for every part (V, resistance, catalyst_rest and catalyst_3c): the same fit rows both ways, the
same fits of the four models, the same forecasts and bands at FORECAST_TIMES, and the same split forecast of V
(R6: 1.18 V + later-half resistance + ln(t) catalyst_rest).
"""
import numpy as np
import pandas as pd
import pytest

from pemwe import checkup, config, flags, forecast, recovery, score, split, temperature

INSIDE_CHECKUP_H = 3_024.0  # cycle 2 of technique 5, loop 57 (see the module docstring)
STRESS_CUTS = [76.28, 2_345, 5_050, 5_058]  # step 5b: the Codex review's regression cases
CUTS = [76.25, 1000, 2000, INSIDE_CHECKUP_H, 5000, config.T_CLEAN_MAX_H] + STRESS_CUTS
HINDSIGHT = ["event_overlap", "first_after_event", "event"]  # curves_t: final flags, not as known at the cut-off
FORECAST_TIMES = [100.0, 6_000.0, 13_000.0]  # steps 7e and 8d: forecasts and bands are compared at these times

needs_full = pytest.mark.skipif(not config.EC_PARQUET.exists(), reason="run `python -m pemwe.load` first")


def steps_2_and_3(raw, raw_t):
    readings = checkup.join_readings(checkup.hold_readings(raw, raw_t), checkup.hfr_readings(raw))
    splits = split.split_curves(readings)
    return readings, splits, split.three_cycle_split(readings, splits)


@pytest.fixture(scope="module")
def raw():
    return checkup.load_checkups()


@pytest.fixture(scope="module")
def full(raw, raw_t):
    return steps_2_and_3(raw, raw_t)


@needs_full
@pytest.mark.parametrize("cut", CUTS)
def test_no_peeking(raw, raw_t, full, cut):
    cut_readings, cut_splits, cut_3c = steps_2_and_3(raw[raw["t"] < cut], raw_t[raw_t < cut])
    for full_table, cut_table, keys in [(full[0], cut_readings, checkup.KEYS), (full[1], cut_splits, split.CURVE),
                                        (full[2], cut_3c, split.CURVE)]:
        same_both_ways(cut_table, full_table[full_table["available_at"] < cut], keys)


def same_both_ways(got: pd.DataFrame, expected: pd.DataFrame, keys) -> None:
    """The same rows (keys) both ways, and the same values."""
    got, expected = got.set_index(keys).sort_index(), expected.set_index(keys).sort_index()
    assert len(expected) > 0
    assert got.index.equals(expected.index), (
        f"only in the cut run: {list(got.index.difference(expected.index))[:5]}; "
        f"only in the full data: {list(expected.index.difference(got.index))[:5]}")
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@pytest.fixture(scope="module")
def raw_t():
    return pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"]


def steps_4_to_5(raw, raw_t, readings, splits, three_cycle):
    curves, _, flags_at = flags.build_curves(raw_t, raw, readings, splits)
    curves_t, slopes, curves_80 = temperature.build(readings, curves, flags_at)
    return (curves_t, slopes, curves_80) + recovery.build(curves_t, curves_80, three_cycle)


@pytest.fixture(scope="module")
def full_4c(raw, raw_t, full):
    return steps_4_to_5(raw, raw_t, *full)


@needs_full
@pytest.mark.parametrize("cut", config.CUTOFFS_H + [config.T_CLEAN_MAX_H])
def test_no_peeking_temperature_and_recovery(raw, raw_t, full_4c, cut):
    cut_raw = raw[raw["t"] < cut]
    compare_4_to_5(steps_4_to_5(cut_raw, raw_t[raw_t < cut], *steps_2_and_3(cut_raw, raw_t[raw_t < cut])), full_4c, cut)


def compare_4_to_5(got_tables, full_tables, cut):
    curves_t, slopes, curves_80, r_hat, forecast_input = got_tables
    full_curves_t, full_slopes, full_curves_80, full_r_hat, full_forecast_input = full_tables
    same_both_ways(curves_t.drop(columns=HINDSIGHT),
                   full_curves_t[full_curves_t["available_at"] < cut].drop(columns=HINDSIGHT), split.CURVE)
    for got_table, full_table in [(slopes, full_slopes), (curves_80, full_curves_80), (r_hat, full_r_hat),
                                  (forecast_input, full_forecast_input)]:
        mine = full_table[full_table["cutoff_h"] == cut].reset_index(drop=True)
        assert len(mine) > 0
        pd.testing.assert_frame_equal(got_table[got_table["cutoff_h"] == cut].reset_index(drop=True), mine,
                                      check_dtype=False)
    compare_forecasts(forecast_input, full_forecast_input, cut)


def compare_forecasts(got_fin, full_fin, cut):
    """Steps 7e and 8d: a forecast of V or of a part at the cut-off uses the same rows both ways and gives the same
    fits, forecasts and bands; the split forecast of V is the same both ways."""
    for part in score.PARTS:
        got_rows, mine_rows = (forecast.fit_rows(f, cut, part) for f in (got_fin, full_fin))
        if part == "V" or len(mine_rows):
            same_both_ways(got_rows, mine_rows, split.CURVE)
        else:
            assert got_rows.empty  # no row to use either way (catalyst_3c: no check-up complete yet)
    # forecasts_table at made-up check-ups at FORECAST_TIMES (it reads only their times)
    at = pd.DataFrame({"tech": 5, "loop": range(len(FORECAST_TIMES)), "t": FORECAST_TIMES, "available_at_first": cut})
    (got_fits, got), (mine_fits, mine) = (forecast.forecasts_table(f, at, score.PARTS, [cut]) for f in (got_fin, full_fin))
    assert len(mine_fits) == len(score.PARTS) * len(forecast.MODELS)
    pd.testing.assert_frame_equal(got_fits, mine_fits, check_dtype=False)
    pd.testing.assert_frame_equal(got, mine, check_dtype=False)
    pd.testing.assert_frame_equal(forecast.split_forecast(got), forecast.split_forecast(mine), check_dtype=False)


@needs_full
def test_no_peeking_inside_a_check_up(raw, raw_t, full, monkeypatch):
    cut = INSIDE_CHECKUP_H
    splits, three_cycle = full[1], full[2]
    # the cut-off really lies inside the check-up: cycles 0 and 1 final, cycle 2 not, nor its three-cycle values
    s = splits[(splits["tech"] == 5) & (splits["loop"] == 57)].set_index("cyc")
    cycle_2_start = raw.loc[(raw["tech"] == 5) & (raw["loop"] == 57) & (raw["cyc"] == 2), "t"].min()
    assert (s.loc[[0, 1], "available_at"] < cut).all() and cycle_2_start < cut < s.loc[2, "t"]
    t3c = three_cycle[(three_cycle["tech"] == 5) & (three_cycle["loop"] == 57)]
    assert len(t3c) == 3 and (t3c["available_at"] > cut).all()

    monkeypatch.setattr(config, "CUTOFFS_H", [cut])  # steps 4c and 5 then run at this cut-off (and 13,600 h)
    full_tables = steps_4_to_5(raw, raw_t, *full)
    cut_raw = raw[raw["t"] < cut]
    compare_4_to_5(steps_4_to_5(cut_raw, raw_t[raw_t < cut], *steps_2_and_3(cut_raw, raw_t[raw_t < cut])), full_tables, cut)
    # and the rule is exercised: cycles 0 and 1 are in the forecast input, without three-cycle values
    fin = full_tables[4]
    f = fin[(fin["cutoff_h"] == cut) & (fin["tech"] == 5) & (fin["loop"] == 57)]
    assert sorted(f["cyc"]) == [0, 1] and f[["catalyst_3c", "rest_3c", "available_at_3c"]].isna().all().all()


def events_at(raw_t, cut):
    t = raw_t[raw_t < cut]
    return flags.match_events(config.EVENTS, flags.data_gaps(t, cut), config.EVENT_RAW_INTERVALS_H, cut)


@needs_full
@pytest.mark.parametrize("cut", STRESS_CUTS)
def test_no_peeking_stress_cut_offs(raw, raw_t, full, monkeypatch, cut):
    """Step 5b: the review's stress cut-offs, steps 4c to 5 (steps 2 and 3 are in test_no_peeking)."""
    cut_raw, cut_t = raw[raw["t"] < cut], raw_t[raw_t < cut]
    cut_23 = steps_2_and_3(cut_raw, cut_t)
    # each cut-off exercises what it is there for
    ev = events_at(raw_t, cut).set_index("documented_h")
    if cut == 76.28:
        r = cut_23[0]
        assert r[(r["tech"] == 3) & (r["loop"] == 1) & (r["cyc"] == 2) & (r["step"] == 58)].empty  # sweep running
    elif cut == 2_345:
        assert ev.loc[2_344, "interval_from"] == "open data gap" and np.isnan(ev.loc[2_344, "end"])
    elif cut == 5_050:
        assert 5_057 not in ev.index  # not documented yet
        r = cut_23[0]
        assert len(r[(r["tech"] == 3) & (r["loop"] == 97) & (r["cyc"] == 0)]) == 30  # final, despite the later stub
    elif cut == 5_058:
        assert ev.loc[5_057, "interval_from"] == "pending"
    monkeypatch.setattr(config, "CUTOFFS_H", [cut])  # steps 4c and 5 then run at this cut-off (and 13,600 h)
    compare_4_to_5(steps_4_to_5(cut_raw, cut_t, *cut_23), steps_4_to_5(raw, raw_t, *full), cut)


@needs_full
def test_loop1_split_waits_for_its_eis(full):
    """The leak the review found: loop 1's 3 A/cm² voltage is read before 76.25 h, but its EIS ends after it."""
    s = full[1]
    r = s[(s["tech"] == 3) & (s["cyc"] == 2) & (s["loop"] == 1)].iloc[0]
    assert r["t"] < 76.25 <= r["available_at"]
