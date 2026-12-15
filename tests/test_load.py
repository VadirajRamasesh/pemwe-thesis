"""Step 1 checks: the loader reads the file correctly, refuses a wrong file, and the full table has the known size."""
import gzip

import pandas as pd
import pytest

from pemwe import config
from pemwe.load import COLUMNS, find_raw_file, load_raw

# The real header and the first two data lines of the raw file, copied exactly.
SAMPLE = (
    "time/h,i/(A/cm2),voltage/V,freq/Hz,Re(Z)/Ohm,-Im(Z)/Ohm,temperature/C,"
    "Technique no.,Technique Loops,Cycle no. within technique,Step no. within cycle\n"
    "0.0027777779097222224,0.200074035,1.4315534,0.0,0.0,0.0,72.00643,1,0,0,0\n"
    "0.005555555819444445,0.200270575,1.4901948,0.0,0.0,0.0,72.204285,1,0,0,0\n"
)


def write_gz(path, text):
    with gzip.open(path, "wt") as fh:
        fh.write(text)
    return path


def test_load_small_sample(tmp_path):
    df = load_raw(write_gz(tmp_path / "sample.csv.gz", SAMPLE))
    assert list(df.columns) == list(COLUMNS.values())
    assert len(df) == 2
    assert df["t"].dtype == "float64" and df["V"].dtype == "float32" and df["tech"].dtype == "int8"
    assert df["V"].iloc[0] == pytest.approx(1.4315534, abs=1e-6)
    assert df["T"].iloc[1] == pytest.approx(72.204285, abs=1e-4)


def test_wrong_header_is_refused(tmp_path):
    bad = SAMPLE.replace("voltage/V", "volts")
    with pytest.raises(ValueError, match="Unexpected columns"):
        load_raw(write_gz(tmp_path / "bad.csv.gz", bad))


def test_find_raw_file_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_raw_file(tmp_path)


def test_find_raw_file_two(tmp_path):
    write_gz(tmp_path / "a.csv.gz", SAMPLE)
    write_gz(tmp_path / "b.csv.gz", SAMPLE)
    with pytest.raises(ValueError, match="Expected one"):
        find_raw_file(tmp_path)


# --- Checks on the full data set (skipped until `python -m pemwe.load` has been run) ---
needs_full = pytest.mark.skipif(not config.EC_PARQUET.exists(), reason="run `python -m pemwe.load` first")


@pytest.fixture(scope="module")
def full():
    return pd.read_parquet(config.EC_PARQUET, columns=["t", "loop", "tech"])


@needs_full
def test_full_row_count(full):
    assert len(full) == 10_152_317


@needs_full
def test_full_loops(full):
    assert full["loop"].min() == 0 and full["loop"].max() == 409


@needs_full
def test_full_time_range(full):
    assert full["t"].min() >= 0
    assert 21_689 <= full["t"].max() < 21_690


@needs_full
def test_full_techniques(full):
    assert sorted(full["tech"].unique().tolist()) == [1, 2, 3, 4, 5]
