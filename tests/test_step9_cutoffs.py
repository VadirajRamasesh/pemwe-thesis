"""Step 9a: the 50 no-peeking cut-offs of TEST_RULES.md, R11 (tests/no_peeking_cutoffs_step9.csv).

The file is drawn once by tests/draw_step9_cutoffs.py with a fixed seed and committed before any step 9 code.
These tests check its make-up, that each cut-off is what its category says, and that drawing again with the same
seed gives exactly the same file (so the sample was not tuned).
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pemwe import config

HERE = Path(__file__).parent
SAMPLE = pd.read_csv(HERE / "no_peeking_cutoffs_step9.csv")
ONE_S_H = 1 / 3600


def load_drawer():
    spec = importlib.util.spec_from_file_location("draw_step9_cutoffs", HERE / "draw_step9_cutoffs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sample_make_up():
    assert len(SAMPLE) == 50 and SAMPLE["cutoff_h"].is_unique and SAMPLE["cutoff_h"].is_monotonic_increasing
    assert SAMPLE.groupby("category").size().to_dict() == {"after": 25, "before": 5, "inside": 10, "special": 10}
    assert ((SAMPLE["cutoff_h"] >= 1_000) & (SAMPLE["cutoff_h"] < config.T_CLEAN_MAX_H)).all()
    special = SAMPLE.loc[SAMPLE["category"] == "special", "detail"]
    assert special.str.startswith("cold spell").sum() == 3 and special.str.startswith("event:").sum() == 5
    assert special.str.startswith("restart").sum() == 2
    assert SAMPLE["detail"].str.contains("inside the sweep").sum() == 4
    fast = SAMPLE[SAMPLE["fast"]]
    assert len(fast) == 5 and sorted(fast["category"]) == ["after", "before", "inside", "special", "special"]
    assert fast["detail"].str.contains("inside the sweep").any()
    assert fast["detail"].str.startswith("cold spell").any() and fast["detail"].str.startswith("event:").any()


needs_data = pytest.mark.skipif(not (config.CURVES_PARQUET.exists() and config.EC_PARQUET.exists()),
                                reason="run steps 1 to 4 first (up to `python -m pemwe.flags`)")


@needs_data
def test_each_cut_off_is_what_its_category_says():
    ck = load_drawer().checkup_times(pd.read_parquet(config.CURVES_PARQUET)).set_index(["tech", "loop"])
    for row in SAMPLE.itertuples():
        c = row.cutoff_h
        if row.category in ("after", "before", "inside"):
            words = row.detail.split(":")[0].replace(",", "").split()  # "technique 5 loop 22"
            r = ck.loc[(int(words[1]), int(words[3]))]
            if row.category == "after":
                assert c == pytest.approx(r["decision_h"] + ONE_S_H, abs=1e-8)
            elif row.category == "before":
                assert c == pytest.approx(r["decision_h"] - ONE_S_H, abs=1e-8)
            else:
                assert r["avail_cyc0"] < c <= r["avail_cyc2"]  # cycle 0 final, cycle 2 not
        elif row.detail.startswith("cold spell"):
            lo, hi = config.COLD_SPELLS_H[int(row.detail.split()[-1]) - 1]
            assert lo < c < hi


@needs_data
def test_drawing_again_gives_the_same_sample():
    again = load_drawer().draw()
    pd.testing.assert_frame_equal(again[["category", "detail", "fast"]], SAMPLE[["category", "detail", "fast"]])
    assert np.allclose(again["cutoff_h"], SAMPLE["cutoff_h"], rtol=0, atol=1e-8)
