"""Step 4a tests: small made-up cases, then the windows and events on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, flags

# ---------- small made-up cases ----------


def test_data_gaps():
    g = flags.data_gaps([0.0, 0.1, 0.2, 1.0, 1.1, 3.0])
    assert g.values.tolist() == [[0.2, 1.0], [1.1, 3.0]]


def test_match_events():
    gaps = pd.DataFrame({"gap_start": [100.2, 150.0, 151.0], "gap_end": [101.0, 150.6, 160.0]})
    ev = flags.match_events([(101, None, "a"), (170, 20, "b"), (300, 5, "c")], gaps).set_index("documented_h")
    assert (ev.loc[101, "start"], ev.loc[101, "end"]) == (100.2, 101.0)  # nearest gap
    assert (ev.loc[170, "start"], ev.loc[170, "end"]) == (150.0, 150.6)  # the earliest of two gaps within 30 h (5b)
    assert (ev.loc[300, "start"], ev.loc[300, "end"]) == (300.0, 305.0)  # no gap: documented time + duration
    assert np.isnan(ev.loc[300, "gap_start"])
    assert ev.loc[101, "label"] == "a (101 h)"
    assert ev["interval_from"].tolist() == ["data gap", "data gap", "documented"]
    # an interval seen in the raw data is used when there is no gap
    ev = flags.match_events([(300, 5, "c")], gaps, {300: (300.3, 301.6)}).iloc[0]
    assert (ev["start"], ev["end"], ev["interval_from"]) == (300.3, 301.6, "raw data")


def test_data_gaps_open_at_the_cut_off():
    g = flags.data_gaps([0.0, 0.1, 0.2], cutoff_h=1.0)  # the rows stop at 0.2 h and are still missing at 1.0 h
    assert g["gap_start"].tolist() == [0.2] and np.isnan(g["gap_end"].iloc[0])
    assert len(flags.data_gaps([0.0, 0.1, 0.2], cutoff_h=0.6)) == 0  # 0.4 h without rows is not a gap yet


def rows_until(end_h):
    return np.arange(0.0, end_h, 0.1)  # one raw row every 0.1 h


def test_match_events_at_a_cut_off():
    """Step 5b: as known at a cut-off, from rows before it only."""
    ev = [(100, None, "a")]
    # documented after the cut-off: not known yet
    none_yet = flags.match_events(ev, flags.data_gaps(rows_until(99.0), 99.5), cutoff_h=99.5)
    assert len(none_yet) == 0 and "documented_h" in none_yet.columns
    # no gap yet, within 30 h after the documented time: pending, no interval
    e = flags.match_events(ev, flags.data_gaps(rows_until(110.0), 110.0), cutoff_h=110.0).iloc[0]
    assert e["interval_from"] == "pending" and np.isnan(e["start"]) and np.isnan(e["end"])
    # more than 30 h after the documented time and still no gap: the documented interval, as in hindsight
    e = flags.match_events(ev, flags.data_gaps(rows_until(131.0), 131.0), cutoff_h=131.0).iloc[0]
    assert (e["interval_from"], e["start"], e["end"]) == ("documented", 100.0, 100.0)
    # the data stopped at 100.2 h and is still missing at the cut-off: an open gap with no end
    t = rows_until(100.25)
    e = flags.match_events(ev, flags.data_gaps(t, 101.0), cutoff_h=101.0).iloc[0]
    assert e["interval_from"] == "open data gap" and e["start"] == pytest.approx(t[-1]) and np.isnan(e["end"])


def test_flags_at(monkeypatch):
    """Step 5b: no flags from a gap that is still open; once it has ended, the same flags as in hindsight."""
    monkeypatch.setattr(config, "EVENTS", [(100, None, "a")])
    monkeypatch.setattr(config, "EVENT_RAW_INTERVALS_H", {})
    raw_t = np.r_[np.arange(90.0, 100.25, 0.1), np.arange(103.0, 200.0, 0.1)]  # no rows from 100.2 to 103.0 h
    curves = pd.DataFrame({"tech": [3, 3, 5], "loop": [1, 2, 1], "cyc": 2, "t_start": [99.5, 103.5, 98.0],
                           "available_at": [103.0, 104.0, 99.0]})  # loop 1, tech 3: cut by the gap, final at 103 h
    early = flags.flags_at(curves, raw_t, 101.0)
    assert early[["tech", "loop"]].values.tolist() == [[5, 1]]  # the only curve final before 101 h
    assert not early["event_overlap"].any() and not early["first_after_event"].any()
    late = flags.flags_at(curves, raw_t, 105.0).set_index(["tech", "loop"])
    assert late["event_overlap"].tolist() == [True, False, False]
    assert late["first_after_event"].tolist() == [False, True, False]
    hindsight = flags.flag_curves(curves, flags.match_events(config.EVENTS, flags.data_gaps(raw_t)))
    assert late["event_overlap"].tolist() == hindsight["event_overlap"].tolist()
    assert late["first_after_event"].tolist() == hindsight["first_after_event"].tolist()


def test_flag_curves():
    curves = pd.DataFrame({
        "tech": [3, 3, 3, 5, 5],
        "t_start": [90.0, 101.0, 120.0, 95.0, 130.0],
        "available_at": [100.2, 101.5, 121.0, 96.0, 131.0],
    })
    events = pd.DataFrame({"label": ["gap (100 h)"], "start": [100.2], "end": [101.0]})
    out = flags.flag_curves(curves, events)
    assert out["event_overlap"].tolist() == [True, False, False, False, False]  # cut by the gap
    assert out["first_after_event"].tolist() == [False, True, False, False, True]  # first tech 3 and tech 5 after
    assert out["event"].tolist() == ["gap (100 h)", "gap (100 h)", "", "", "gap (100 h)"]


def test_in_cold_spell_edges():
    t = [8_039.205, 8_039.206, 8_474.9, 8_474.91, 8_786.2, 9_761.4, 9_761.41, 7_400.0]
    assert flags.in_cold_spell(t).tolist() == [False, True, True, False, True, True, False, False]


def test_flag_temperature():
    curves = pd.DataFrame({"tech": [3, 3, 5], "loop": [1, 2, 2], "cyc": [2, 2, 0]})
    readings = pd.DataFrame({
        "tech": [3, 3, 3, 5], "loop": [1, 2, 2, 2], "cyc": [2, 2, 2, 0],
        "t": [7_400.0, 8_474.8, 8_480.0, 8_480.0],  # the second curve has one reading inside spell 1
    })
    out = flags.flag_temperature(curves, readings)
    assert out["T_unreliable"].tolist() == [False, True, False]


def test_flag_fit_quality():
    out = flags.flag_fit_quality(pd.DataFrame({"r2": [0.9989, 0.99, 0.9899, np.nan]}))
    assert out["low_r2"].tolist() == [False, False, True, False]  # no split (NaN): not flagged


# ---------- full data (skipped until `python -m pemwe.flags` has been run) ----------

needs_full = pytest.mark.skipif(not config.CURVES_PARQUET.exists(), reason="run `python -m pemwe.flags` first")


@pytest.fixture(scope="module")
def full():
    return {
        "raw_t": pd.read_parquet(config.EC_PARQUET, columns=["t"])["t"],
        "readings": pd.read_parquet(config.CHECKUP_PARQUET),
        "curves": pd.read_parquet(config.CURVES_PARQUET),
        "events": pd.read_parquet(config.EVENTS_PARQUET),
    }


@needs_full
def test_full_window_counts(full):
    table = flags.window_counts(full["raw_t"], full["readings"], full["curves"])
    # Totals must equal the sizes found in steps 1 to 3; the clean-window counts are locked in from the first run.
    # Step 5b (first run wins): technique 5, loop 264, cycle 0 (after 13,600 h) no longer mixes runs: 2,396 -> 2,397.
    assert table.loc["total"].tolist() == [10_152_317, 71_959, 2_402, 2_397]
    assert table.loc["clean"].tolist() == [6_584_038, 46_840, 1_563, 1_561]


@needs_full
def test_full_clean_window_targets(full):
    r = full["readings"]
    c2 = r[(r["tech"] == 3) & (r["cyc"] == 2) & (r["available_at"] < config.T_CLEAN_MAX_H)]
    assert int((c2.groupby("loop")["step"].nunique() == 30).sum()) == 261  # CLAUDE.md: 261 curves before 13,600 h
    c = full["curves"]
    assert int((c["clean"] & (c["reason"] == "ok")).sum()) == 1561
    assert (c["clean"] == (c["available_at"] < config.T_CLEAN_MAX_H)).all()


@needs_full
def test_full_flags_at_the_forecast_cut_offs_equal_hindsight(full):
    """Step 5b: at 1,000, 2,000, 5,000 and 13,600 h no event is pending or open, so the flags as known then
    equal the final flags for every curve final before the cut-off."""
    snap = pd.read_parquet(config.FLAGS_AT_PARQUET)
    assert sorted(snap["cutoff_h"].unique()) == config.CUTOFFS_H + [config.T_CLEAN_MAX_H]
    final = full["curves"].set_index(["tech", "loop", "cyc"])
    for cut, s in snap.groupby("cutoff_h"):
        s = s.set_index(["tech", "loop", "cyc"])
        assert set(s.index) == set(final.index[final["available_at"] < cut])
        for col in ["event_overlap", "first_after_event", "event"]:
            assert s[col].tolist() == final.loc[s.index, col].tolist()


@needs_full
def test_full_every_gap_is_an_event(full):
    gaps = flags.data_gaps(full["raw_t"])
    clean_gaps = gaps[gaps["gap_start"] < config.T_CLEAN_MAX_H]
    assert len(clean_gaps) > 0
    assert clean_gaps["gap_start"].isin(full["events"]["gap_start"]).all()


@needs_full
def test_full_every_event_flags_its_first_curves(full):
    c = full["curves"]
    for label in full["events"]["label"]:
        mine = c[c["first_after_event"] & c["event"].str.contains(label, regex=False)]
        assert sorted(mine["tech"].unique().tolist()) == [3, 5], label


@needs_full
def test_full_spell_1_starts_at_the_raw_drop(full):
    raw = pd.read_parquet(config.EC_PARQUET, columns=["t", "T"])
    start = config.COLD_SPELLS_H[0][0]
    before = raw[raw["t"] < start].iloc[-1]
    inside = raw[raw["t"] >= start].head(60)  # the first minutes of the spell
    assert before["T"] > 80 and before["t"] > start - 0.002  # the last normal row is seconds before
    assert (inside["T"] < 70).all()


@needs_full
def test_full_spells_1_and_3_end_at_the_raw_recovery(full):
    raw = pd.read_parquet(config.EC_PARQUET, columns=["t", "T"])
    for _, end in (config.COLD_SPELLS_H[0], config.COLD_SPELLS_H[2]):
        last_cold = raw.loc[(raw["t"] <= end) & (raw["T"] < 50), "t"].max()
        after = raw[(raw["t"] > end) & (raw["t"] <= end + 3)]
        assert end - 0.1 < last_cold <= end  # the end is the last raw row below 50 °C, rounded outward
        assert (after["T"] >= 50).all() and len(after) > 100


@needs_full
def test_full_pump_error_dip_is_its_event(full):
    raw = pd.read_parquet(config.EC_PARQUET, columns=["t", "T"])
    ev = full["events"].set_index("documented_h").loc[5_609]
    assert ev["interval_from"] == "raw data"
    near = raw[(raw["t"] > 5_600) & (raw["t"] < 5_620)]
    cold = near[near["T"] < 79]
    inside = (cold["t"] >= ev["start"]) & (cold["t"] <= ev["end"])
    assert inside.sum() > 400 and cold.loc[inside, "T"].min() < 35  # the dip, down to about 31 °C
    # Outside it the block only dips to about 70 °C, as elsewhere in normal running.
    assert cold.loc[~inside, "T"].min() > 69


@needs_full
def test_full_cold_readings_are_in_spells(full):
    r = full["readings"]
    odd = r[~flags.in_cold_spell(r["t"]) & (r["T"] < 60) & (r["available_at"] < config.T_CLEAN_MAX_H)]
    # The only one: a real, short disturbance (technique 5, loop 98, 0.1 A/cm², 5,131.6 h; its HFR rises too).
    assert odd[["tech", "loop", "cyc", "step"]].values.tolist() == [[5, 98, 0, 18]]


@needs_full
def test_full_temperature_flags(full):
    c = full["curves"]
    assert int(c["T_unreliable"].sum()) == 77  # locked in from the first run; all in the clean window
    assert int((c["T_unreliable"] & ~c["clean"]).sum()) == 0
    real_dips = c[((c["loop"].isin([141, 142])) | ((c["tech"] == 5) & (c["loop"] == 98)))]
    # loops 141 and 142 (both techniques, 3 cycles: 12 curves) and technique 5, loop 98 (3 cycles): 15 curves
    assert len(real_dips) == 15 and not real_dips["T_unreliable"].any()  # real dips keep their temperature


@needs_full
def test_full_low_r2(full):
    c = full["curves"]
    assert int((c["low_r2"] & c["clean"]).sum()) == 17  # 17 of the 1,561 clean splits (step 4 plan)
    worst = c.loc[c["r2"].idxmin()]
    assert (worst["tech"], worst["loop"], worst["cyc"]) == (5, 98, 0) and worst["low_r2"]  # R² 0.872
    assert not c.loc[c["reason"] != "ok", "low_r2"].any()
