"""Rebuild the raw data file from the pieces stored in git.

GitHub refuses files over 100 MB, so the 207 MB raw file is kept in data/raw_parts/ as five pieces.
Run once after cloning:  python -m pemwe.get_data
It joins the pieces into data/raw/Electrochemical_data.csv.gz and checks the SHA-256 fingerprint.
"""
import hashlib
from pathlib import Path

from pemwe import config

PARTS_DIR = config.ROOT / "data" / "raw_parts"
NAME = "Electrochemical_data.csv.gz"


def join_parts(parts_dir: Path = PARTS_DIR, out_dir: Path = config.RAW_DIR) -> Path:
    """Join the pieces in name order, check the fingerprint, and return the path of the rebuilt file."""
    parts = sorted(parts_dir.glob(NAME + ".part*"))
    if not parts:
        raise FileNotFoundError(f"No pieces found in {parts_dir}")
    expected = (parts_dir / (NAME + ".sha256")).read_text().split()[0]
    out = out_dir / NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(out, "wb") as fh:
        for part in parts:
            data = part.read_bytes()
            digest.update(data)
            fh.write(data)
    if digest.hexdigest() != expected:
        out.unlink()
        raise ValueError("Rebuilt file does not match the stored fingerprint; it was deleted.")
    return out


def main() -> None:
    out = join_parts()
    print(f"Rebuilt {out} ({out.stat().st_size:,} bytes), fingerprint OK")


if __name__ == "__main__":
    main()
