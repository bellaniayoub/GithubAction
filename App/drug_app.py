"""Simple entry point for the drug data exploration app.

This module demonstrates how to load datasets stored under the shared
`Data` directory so the analytics pipeline can be kept in sync with the
UI metadata documented in `App/README.md`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd

APP_ROOT: Final[Path] = Path(__file__).resolve().parent
DATA_DIR: Final[Path] = APP_ROOT.parent / "Data"
DATASETS: Final[dict[str, Path]] = {
    "invistico_airline": DATA_DIR / "Invistico_Airline.csv",
}


def load_dataset(name: str = "invistico_airline") -> pd.DataFrame:
    """Return a dataframe for the requested dataset name."""
    dataset_path = DATASETS.get(name)
    if dataset_path is None:
        raise KeyError(f"Unknown dataset: {name}")
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)
    return pd.read_csv(dataset_path)


def summarize(name: str = "invistico_airline") -> None:
    """Print a lightweight preview so CLI runs can verify wiring."""
    df = load_dataset(name)
    print(f"Loaded {len(df):,} rows from '{name}'.")
    print(df.head(3))


if __name__ == "__main__":
    summarize()

