"""Step 1: read the raw electrochemical data file into a table with short column names and fixed types.

Run it with:  python -m pemwe.load
It writes data/processed/ec.parquet and prints a short summary.
"""
from pathlib import Path

import pandas as pd

from pemwe import config

# Column headers exactly as written in the raw file -> short names used in the code.
# Units from the dataset documentation (Table 2).
COLUMNS = {
    "time/h": "t",                              # overall measurement time, h
    "i/(A/cm2)": "i",                           # current density, A/cm²
    "voltage/V": "V",                           # cell voltage, V
    "freq/Hz": "f",                             # EIS frequency, Hz (0 when no EIS)
    "Re(Z)/Ohm": "ReZ",                         # real part of cell impedance, Ω (whole 4 cm² cell)
    "-Im(Z)/Ohm": "neg_ImZ",                    # minus the imaginary part of the impedance, Ω
    "temperature/C": "T",                       # cell block temperature, °C
    "Technique no.": "tech",                    # 1 conditioning, 2 stress, 3 check-up, 4 start-stop, 5 check-up
    "Technique Loops": "loop",                  # ~50 h loop number
    "Cycle no. within technique": "cyc",        # e.g. polarization curve 0, 1, 2
    "Step no. within cycle": "step",            # step inside the cycle
}

# Storage type for each column. Time needs float64 (many digits); the measured values fit in float32
# (about 7 significant digits, far finer than 1 mV or 0.01 mOhm); the protocol counters are small whole numbers.
DTYPES = {
    "time/h": "float64",
    "i/(A/cm2)": "float32",
    "voltage/V": "float32",
    "freq/Hz": "float32",
    "Re(Z)/Ohm": "float32",
    "-Im(Z)/Ohm": "float32",
    "temperature/C": "float32",
    "Technique no.": "int8",
    "Technique Loops": "int16",
    "Cycle no. within technique": "int16",
    "Step no. within cycle": "int16",
}


def find_raw_file(raw_dir: Path = config.RAW_DIR) -> Path:
    """Return the one gzip-compressed data file in data/raw; stop with a clear message otherwise."""
    files = sorted(raw_dir.glob("*.gz"))
    if not files:
        raise FileNotFoundError(f"No .gz data file found in {raw_dir}. Copy the electrochemical data file there.")
    if len(files) > 1:
        raise ValueError(f"Expected one .gz data file in {raw_dir}, found {len(files)}: {[f.name for f in files]}")
    return files[0]


def load_raw(path: Path) -> pd.DataFrame:
    """Read the raw CSV (compressed or not), check its header, and return it with short names and fixed types."""
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if header != list(COLUMNS):
        raise ValueError(f"Unexpected columns in {path.name}:\n  found    {header}\n  expected {list(COLUMNS)}")
    df = pd.read_csv(path, dtype=DTYPES, engine="c")
    return df.rename(columns=COLUMNS)


def main() -> None:
    path = find_raw_file()
    print(f"Reading {path.name} ...")
    df = load_raw(path)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(config.EC_PARQUET, index=False)
    print(f"Rows: {len(df):,}")
    print(f"Loops: {df['loop'].min()} to {df['loop'].max()}")
    print(f"Time: {df['t'].min():.3f} to {df['t'].max():.3f} h")
    print(f"Techniques: {sorted(df['tech'].unique().tolist())}")
    print(f"Saved: {config.EC_PARQUET}")


if __name__ == "__main__":
    main()
