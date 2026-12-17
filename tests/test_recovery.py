"""Step 5 tests: small made-up cases with known answers, then the recovery check and outputs on the full data."""
import numpy as np
import pandas as pd
import pytest

from pemwe import config, recovery

# ---------- small made-up cases ----------


def made_up_parts(loops=(1, 2, 3), missing_tech5_loop=3):
    """Parts of tech 3 and tech 5 curves, cycles 0 and 1. Tech 5 is lower: resistance 0.8 mV, catalyst + rest
    2.0 mV (cycle 0) or 1.5 mV (cycle 1), three-cycle catalyst 2.5 mV."""
    rows = []
    for loop in loops:
        for cyc in (0, 1):
            for tech in (3, 5):
                if tech == 5 and loop == missing_tech5_loop:
                    continue
                lower = tech == 5
                r = 0.360 - 0.0008 * lower
                cr = 0.380 - (0.0020 if cyc == 0 else 0.0015) * lower
                cat3 = 0.400 - 0.0025 * lower
                rows.append({"cutoff_h": 1000, "tech": tech, "loop": loop, "cyc": cyc, "t": 50.0 * loop + tech,
                             "available_at": 50.0 * loop + tech + 0.5, "available_at_3c": 50.0 * loop + tech + 1,
                             "T_used": 80.0, "V": 1.18 + r + cr, "resistance": r, "catalyst_rest": cr,
                             "catalyst_3c": cat3, "rest_3c": cr - cat3})
    return pd.DataFrame(rows)


def test_recovery_pairs_and_table():
    parts = made_up_parts()
    p = recovery.recovery_pairs(parts)
    assert sorted(map(tuple, p[["loop", "cyc"]].values.tolist())) == [(1, 0), (1, 1), (2, 0), (2, 1)]  # loop 3: no tech 5
    t = recovery.recovery_table(parts, 1000).set_index(["cyc", "part"])
    assert t.loc[(0, "resistance"), "r_hat"] == pytest.approx(-0.0008)
    assert t.loc[(0, "catalyst_rest"), "r_hat"] == pytest.approx(-0.0020)
    assert t.loc[(1, "catalyst_rest"), "r_hat"] == pytest.approx(-0.0015)
    assert t.loc[(0, "V"), "shift"] == pytest.approx(-0.0028)
    assert t.loc[(1, "rest_3c"), "shift"] == pytest.approx(-0.0015 + 0.0025)
    assert t.loc[(2, "V"), "n_pairs"] == 0 and np.isnan(t.loc[(2, "V"), "r_hat"])  # no cycle 2 in the data


def test_shifts_add_up_when_medians_do_not():
    parts = made_up_parts(loops=(1, 2, 3), missing_tech5_loop=None)
    t5 = (parts["tech"] == 5) & (parts["cyc"] == 0)
    # per pair: d resistance = 0, 0, 3 mV and d (catalyst + rest) = 3, 0, 0 mV, so d V = 3, 0, 3 mV
    parts.loc[t5, "resistance"] = 0.360 + np.array([0.0, 0.0, 0.003])
    parts.loc[t5, "catalyst_rest"] = 0.380 + np.array([0.003, 0.0, 0.0])
    parts.loc[t5, "V"] = 1.18 + parts.loc[t5, "resistance"] + parts.loc[t5, "catalyst_rest"]
    t = recovery.recovery_table(parts, 1000).set_index(["cyc", "part"])
    assert t.loc[(0, "V"), "r_hat"] == pytest.approx(0.003)  # its own median
    assert t.loc[(0, "V"), "shift"] == pytest.approx(0.0)    # = median resistance (0) + median catalyst + rest (0)


def test_missing_three_cycle_value_drops_only_that_pair():
    parts = made_up_parts()
    parts.loc[(parts["tech"] == 5) & (parts["loop"] == 1) & (parts["cyc"] == 0), "catalyst_3c"] = np.nan
    t = recovery.recovery_table(parts, 1000).set_index(["cyc", "part"])
    assert t.loc[(0, "catalyst_3c"), "n_pairs"] == 1 and t.loc[(0, "resistance"), "n_pairs"] == 2


def test_recovery_table_refuses_wrong_blocks_and_duplicates():
    parts = made_up_parts()
    with pytest.raises(ValueError, match="block"):
        recovery.recovery_table(parts, 2000)  # the block of another cut-off
    with pytest.raises(ValueError, match="block"):
        recovery.recovery_table(pd.concat([parts, parts.assign(cutoff_h=2000)]), 1000)  # two blocks mixed
    with pytest.raises(ValueError, match="more than once"):
        recovery.recovery_table(pd.concat([parts, parts.iloc[:1]]), 1000)  # a curve twice


def test_pair_available_at_3c_waits_for_both_check_ups():
    parts = made_up_parts()
    p = recovery.recovery_pairs(parts).set_index(["loop", "cyc"])
    assert p.loc[(1, 0), "available_at_3c"] == 56.0  # technique 3's check-up at 54 h, technique 5's at 56 h
    parts.loc[(parts["tech"] == 3) & (parts["loop"] == 2), "available_at_3c"] = np.nan
    assert np.isnan(recovery.recovery_pairs(parts).set_index(["loop", "cyc"]).loc[(2, 0), "available_at_3c"])


def test_recovered_shifts_technique_3_only():
    parts = made_up_parts()
    out = recovery.recovered(parts, recovery.recovery_table(parts, 1000))
    t5 = out[out["tech"] == 5].set_index(["loop", "cyc"])
    t3 = out[out["tech"] == 3].set_index(["loop", "cyc"])
    for part in recovery.PARTS:
        assert np.allclose(t3.loc[t5.index, part], t5[part])  # technique 3 lands on the technique 5 level
    assert (out.loc[out["tech"] == 5, recovery.PARTS].values == parts.loc[parts["tech"] == 5, recovery.PARTS].values).all()
    assert out.loc[(out["tech"] == 3) & (out["loop"] == 3) & (out["cyc"] == 1), "catalyst_rest"].iloc[0] == pytest.approx(0.380 - 0.0015)
    assert out["shifted"].tolist() == (out["tech"] == 3).tolist()


def test_parts_at():
    key = {"tech": [3, 3], "loop": [1, 2], "cyc": [2, 2]}
    curves_t = pd.DataFrame({**key, "catalyst": [0.40, 0.41], "rest": [0.02, 0.03]})
    curves_80 = pd.DataFrame({**key, "cutoff_h": 100, "t": [10.0, 60.0], "available_at": [11.0, 61.0], "T_used": 79.0,
                              "V_80": [1.9, 1.91], "resistance_80": [0.36, 0.36], "catalyst_80": [0.399, 0.41],
                              "rest_80": [0.02, 0.03], "event_overlap": False, "first_after_event": False, "event": ""})
    split_3c = pd.DataFrame({**key, "available_at": [90.0, 120.0], "catalyst_3c": [0.395, 0.405], "rest_3c": [0.025, 0.035]})
    p = recovery.parts_at(curves_t, curves_80, split_3c, 100).set_index("loop")
    assert p.loc[1, "catalyst_rest"] == pytest.approx(0.399 + 0.02)
    assert p.loc[1, "catalyst_3c"] == pytest.approx(0.395 - (0.40 - 0.399))  # the catalyst's own 80 °C correction
    assert np.isnan(p.loc[2, "catalyst_3c"]) and np.isnan(p.loc[2, "available_at_3c"])  # check-up final only at 120 h


# ---------- full data (skipped until `python -m pemwe.recovery` has been run) ----------

needs_full = pytest.mark.skipif(not config.FORECAST_INPUT_PARQUET.exists(), reason="run `python -m pemwe.recovery` first")


@pytest.fixture(scope="module")
def full():
    return {
        "curves_t": pd.read_parquet(config.CURVES_T_PARQUET),
        "curves_80": pd.read_parquet(config.CURVES_80_PARQUET),
        "split_3c": pd.read_parquet(config.SPLIT_3C_PARQUET),
        "r_hat": pd.read_parquet(config.RECOVERY_PARQUET),
        "fin": pd.read_parquet(config.FORECAST_INPUT_PARQUET),
    }


@needs_full
def test_full_reproduces_the_15_dec_check(full):
    """CLAUDE.md: median -2.9 mV, lower in 247 of 258 loops, resistance part about -0.8 mV, temperature 0.04 K.
    Vadi (step 5): -2.83 mV and the near-zero temperature difference reproduce it."""
    k = recovery.check_15dec(full["curves_t"])
    assert (k["n_pairs"], k["n_loops"]) == (772, 258)
    assert k["median_dV_mV"] == pytest.approx(-2.9, abs=0.1)
    assert k["loops_lower"] == 247
    assert k["median_dres_mV"] == pytest.approx(-0.8, abs=0.05)
    assert abs(k["median_dT_K"]) < 0.1


@needs_full
def test_full_r_hat(full):
    t = full["r_hat"].set_index(["cutoff_h", "cyc", "part"])
    # locked in from the first run (mV): recovery of the total voltage per cycle, all clean pairs
    assert [1000 * t.loc[(13_600, c, "V"), "r_hat"] for c in range(3)] == pytest.approx([-3.15, -2.81, -2.55], abs=0.01)
    assert [t.loc[(13_600, c, "V"), "n_pairs"] for c in range(3)] == [257, 258, 257]
    assert [t.loc[(1_000, c, "V"), "n_pairs"] for c in range(3)] == [19, 19, 19]
    assert (full["r_hat"]["r_hat"] < 0).groupby(full["r_hat"]["part"]).all().drop("rest_3c").all()  # every part recovers


@needs_full
def test_full_forecast_input(full):
    fin, c80 = full["fin"], full["curves_80"]
    assert fin.groupby("cutoff_h").size().to_dict() == c80.groupby("cutoff_h").size().to_dict()
    assert np.allclose(fin["V"], config.E_REV_V + fin["resistance"] + fin["catalyst_rest"], atol=1e-12)
    h = fin.dropna(subset=["catalyst_3c"])
    assert np.allclose(h["catalyst_3c"] + h["rest_3c"], h["catalyst_rest"], atol=1e-12)
    for cut in fin["cutoff_h"].unique():
        f = fin[fin["cutoff_h"] == cut]
        assert (f["available_at"] < cut).all() and (f["available_at_3c"].dropna() < cut).all()
        # after the shift, technique 3 and technique 5 line up: median difference 0 per cycle
        p = recovery.recovery_pairs(f)
        for part in ["resistance", "catalyst_rest", "catalyst_3c"]:
            assert p.groupby("cyc")[part].median().abs().max() < 1e-12
