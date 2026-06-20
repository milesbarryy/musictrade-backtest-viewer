"""Load the ~28k Last.fm CSVs into a tidy, cached matrix.

Output artifacts (Parquet, in CACHE_DIR):
  - listeners_raw.parquet : artists (MBID) × dates matrix of daily listeners.
                            Internal gaps forward-filled; leading/trailing left NaN.
  - names.parquet         : MBID -> display name lookup.

Reruns load the cache instantly. Use `build_matrix(force=True)` to rebuild.

Data hygiene (per the brief):
  * drop_duplicates on (MBID, Date) — every file lists its range twice.
  * derive the global date window from the data (do not hardcode).
  * align all artists to one daily date index.
  * forward-fill *internal* gaps only; leave leading/trailing as NaN.
  * (listener flooring happens later, in the engine, right before logs.)
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

import config

RAW_MATRIX_PATH = os.path.join(config.CACHE_DIR, "listeners_raw.parquet")
NAMES_PATH = os.path.join(config.CACHE_DIR, "names.parquet")

_USECOLS = ["Artist", "MBID", "Date", "Listeners"]


def _read_one(path: Path) -> pd.DataFrame | None:
    """Read a single artist CSV, deduped. Returns None if unreadable/empty."""
    try:
        df = pd.read_csv(
            path,
            usecols=_USECOLS,
            dtype={"Artist": "string", "MBID": "string", "Date": "string"},
        )
    except Exception:
        return None
    if df.empty:
        return None

    # Listeners -> numeric (coerce junk to NaN, drop those rows).
    df["Listeners"] = pd.to_numeric(df["Listeners"], errors="coerce")
    df = df.dropna(subset=["MBID", "Date", "Listeners"])
    if df.empty:
        return None

    # The documented duplication: each (MBID, Date) appears twice. Keep one.
    df = df.drop_duplicates(subset=["MBID", "Date"])
    return df


def _ffill_internal_only(matrix: pd.DataFrame) -> pd.DataFrame:
    """Forward-fill internal gaps along the date axis; keep leading/trailing NaN.

    matrix is artists (rows) × dates (cols), already sorted by date.
    """
    notna = matrix.notna()
    # True from the first valid value rightward, and up to the last valid value.
    seen_from_left = notna.cummax(axis=1)
    seen_from_right = notna.iloc[:, ::-1].cummax(axis=1).iloc[:, ::-1]
    within = seen_from_left & seen_from_right  # the [first_valid, last_valid] span
    return matrix.ffill(axis=1).where(within)


def build_matrix(force: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return (listeners_matrix, names). Builds + caches on first run."""
    if (
        not force
        and os.path.exists(RAW_MATRIX_PATH)
        and os.path.exists(NAMES_PATH)
    ):
        matrix = pd.read_parquet(RAW_MATRIX_PATH)
        names = pd.read_parquet(NAMES_PATH)["name"]
        return matrix, names

    data_dir = Path(config.DATA_DIR)
    files = sorted(data_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {config.DATA_DIR}")

    frames: list[pd.DataFrame] = []
    names: dict[str, str] = {}
    skipped = 0
    for i, path in enumerate(files, 1):
        df = _read_one(path)
        if df is None:
            skipped += 1
            continue
        # Display name: first non-null Artist for this MBID.
        mbid = df["MBID"].iloc[0]
        if mbid not in names:
            names[mbid] = str(df["Artist"].dropna().iloc[0]) if df["Artist"].notna().any() else mbid
        frames.append(df[["MBID", "Date", "Listeners"]])
        if i % 2000 == 0:
            print(f"  read {i}/{len(files)} files ...", flush=True)

    print(f"  read {len(files)} files ({skipped} skipped). Pivoting ...", flush=True)
    tidy = pd.concat(frames, ignore_index=True)
    # Defensive: dedupe again across files (a MBID could appear in two files).
    tidy = tidy.drop_duplicates(subset=["MBID", "Date"])

    # Pivot: rows = MBID, cols = Date.
    matrix = tidy.pivot(index="MBID", columns="Date", values="Listeners")

    # Build the full daily date index from global min/max (derived, not hardcoded).
    cols = pd.to_datetime(matrix.columns)
    full_index = pd.date_range(cols.min(), cols.max(), freq="D").strftime("%Y-%m-%d")
    matrix = matrix.reindex(columns=full_index)
    matrix.columns.name = "Date"

    matrix = _ffill_internal_only(matrix)

    os.makedirs(config.CACHE_DIR, exist_ok=True)
    matrix.to_parquet(RAW_MATRIX_PATH)
    names_series = pd.Series(names, name="name")
    names_series.index.name = "MBID"
    names_series.to_frame().to_parquet(NAMES_PATH)

    print(
        f"  cached: {matrix.shape[0]} artists × {matrix.shape[1]} days "
        f"({full_index[0]} → {full_index[-1]})",
        flush=True,
    )
    return matrix, names_series


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Preprocess Last.fm CSVs into a cached matrix.")
    ap.add_argument("--force", action="store_true", help="Rebuild cache from scratch.")
    args = ap.parse_args()
    m, n = build_matrix(force=args.force)
    print(f"Matrix: {m.shape[0]} artists × {m.shape[1]} days. Names: {len(n)}.")
