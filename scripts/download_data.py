"""Download the Olist Brazilian E-Commerce dataset from Kaggle into data/raw.

Needs Kaggle credentials (~/.kaggle/kaggle.json, KAGGLE_USERNAME + KAGGLE_KEY,
KAGGLE_API_TOKEN, or a `kaggle auth login` session). The data is licensed
CC BY-NC-SA 4.0 and is not redistributed with this repository.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DATASET = "olistbr/brazilian-ecommerce"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if (RAW / "olist_orders_dataset.csv").exists() and not (RAW / "SYNTHETIC").exists():
        print(f"Olist data already present in {RAW}")
        return
    (RAW / "SYNTHETIC").unlink(missing_ok=True)
    cmd = [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET, "-p", str(RAW), "--unzip"]
    try:
        subprocess.run(cmd, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        sys.exit(f"Kaggle download failed ({exc}). Configure Kaggle credentials, or run "
                 "`python scripts/make_synthetic_olist.py` for demo mode.")
    print(f"Downloaded {DATASET} to {RAW}")


if __name__ == "__main__":
    main()
