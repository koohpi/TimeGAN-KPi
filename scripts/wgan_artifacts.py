"""Validation and hashing helpers for the market-window artifact set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ARTIFACT_FILES = (
    "market_windows.npy",
    "market_windows.parquet",
    "market_windows_meta.json",
    "market_windows_manifest.json",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def validate_artifacts(output_dir: Path, require_manifest: bool = True) -> dict[str, Any]:
    """Validate the complete NumPy/Parquet/metadata artifact set."""
    output_dir = Path(output_dir)
    npy_path = output_dir / "market_windows.npy"
    parquet_path = output_dir / "market_windows.parquet"
    metadata_path = output_dir / "market_windows_meta.json"
    manifest_path = output_dir / "market_windows_manifest.json"

    required = [npy_path, parquet_path, metadata_path]
    if require_manifest:
        required.append(manifest_path)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing market-window artifacts: {missing}")

    metadata = _load_json(metadata_path)
    windows = np.load(npy_path, allow_pickle=False)
    if windows.dtype != np.float32:
        raise ValueError(f"Expected float32 NumPy windows, got {windows.dtype}")
    if windows.ndim != 3:
        raise ValueError(f"Expected a 3D window tensor, got shape {windows.shape}")
    if not np.isfinite(windows).all():
        raise ValueError("NumPy windows contain NaN or Inf")

    shape = tuple(metadata.get("shape", ()))
    if shape != windows.shape:
        raise ValueError(f"Metadata shape {shape} does not match NumPy shape {windows.shape}")
    if metadata.get("n_windows") != windows.shape[0]:
        raise ValueError("Metadata window count does not match NumPy window count")
    if metadata.get("seq_len") != windows.shape[1]:
        raise ValueError("Metadata sequence length does not match NumPy tensor")

    features = list(metadata.get("features", []))
    if len(features) != windows.shape[2]:
        raise ValueError("Metadata feature count does not match NumPy tensor")

    flat = pd.read_parquet(parquet_path)
    if len(flat) != windows.shape[0]:
        raise ValueError(
            f"Parquet rows {len(flat)} do not match NumPy windows {windows.shape[0]}"
        )
    if not np.array_equal(flat["window_id"].to_numpy(), np.arange(len(flat))):
        raise ValueError("Parquet window_id is not contiguous")

    columns = [f"{feature}_t{t}" for feature in features for t in range(windows.shape[1])]
    missing_columns = [column for column in columns if column not in flat.columns]
    if missing_columns:
        raise ValueError(f"Parquet is missing flattened feature columns: {missing_columns[:5]}")
    reconstructed = flat[columns].to_numpy(dtype=np.float32).reshape(
        len(flat), len(features), windows.shape[1]
    ).transpose(0, 2, 1)
    if not np.allclose(reconstructed, windows, rtol=0.0, atol=1e-6):
        max_error = float(np.max(np.abs(reconstructed - windows)))
        raise ValueError(f"Parquet and NumPy values differ; max absolute error={max_error}")

    starts = pd.to_datetime(flat["start_date"])
    ends = pd.to_datetime(flat["end_date"])
    if not starts.is_monotonic_increasing or not ends.is_monotonic_increasing:
        raise ValueError("Parquet window dates are not monotonic")
    if not starts.iloc[0].date().isoformat() == metadata["date_range"][0]:
        raise ValueError("Metadata start date does not match Parquet")
    if not ends.iloc[-1].date().isoformat() == metadata["date_range"][1]:
        raise ValueError("Metadata end date does not match Parquet")

    result = {
        "shape": list(windows.shape),
        "dtype": str(windows.dtype),
        "features": features,
        "seq_len": int(windows.shape[1]),
        "n_windows": int(windows.shape[0]),
        "date_range": metadata["date_range"],
        "sha256": {
            "market_windows.npy": sha256_file(npy_path),
            "market_windows.parquet": sha256_file(parquet_path),
            "market_windows_meta.json": sha256_file(metadata_path),
        },
    }

    if require_manifest:
        manifest = _load_json(manifest_path)
        if manifest.get("artifacts") != result["sha256"]:
            raise ValueError("Manifest hashes do not match the live artifact files")
        for key in ("shape", "dtype", "features", "seq_len", "n_windows", "date_range"):
            if manifest.get(key) != result[key]:
                raise ValueError(f"Manifest field {key!r} does not match live artifacts")

    return result
