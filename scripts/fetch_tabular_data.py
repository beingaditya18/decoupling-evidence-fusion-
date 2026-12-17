#!/usr/bin/env python3
"""
Download and verify the public UCI tabular datasets and physical sensor dataset
expected by `src/run_tabular_benchmark.py`:
  1. breast_cancer_wisconsin (sklearn.datasets.load_breast_cancer / UCI ID 17)
  2. ionosphere (OpenML data_id=59 / UCI ID 52)
  3. spambase (OpenML data_id=44 / UCI ID 94)
  4. satimage (UCI statlog/satimage: sat.trn + sat.tst / UCI ID 146)
  5. waveform (OpenML data_id=60 / UCI ID 107)
  6. occupancy_sensors (UCI Occupancy Detection / UCI ID 357)

Saves `.npz` archives into `tabular_data/` and verifies SHA-256 checksums against
`results/tabular_manifest.json`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import pathlib
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np
from numpy.lib import format as np_format
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.preprocessing import LabelEncoder


REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "results"
MANIFEST_PATH = RESULTS_DIR / "tabular_manifest.json"
DATA_DIR = REPO_DIR / "tabular_data"


def compute_sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_deterministic_npz(path: pathlib.Path, **arrays: np.ndarray) -> None:
    """Save `.npz` with fixed ZIP metadata for cross-OS deterministic checksums."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key, arr in arrays.items():
            zi = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.create_system = 3
            zi.external_attr = 0o600 << 16
            with zf.open(zi, mode="w", force_zip64=True) as fid:
                np_format.write_array(fid, np.asanyarray(arr), allow_pickle=False)


def _download_bytes(urls: list[str], timeout: int = 60) -> bytes:
    last_err: Exception | None = None
    for url in urls:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "decoupling-evidence-fusion-fetcher/1.0"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed to download from all candidate URLs {urls}: {last_err}")


def fetch_breast_cancer() -> tuple[np.ndarray, np.ndarray]:
    d = load_breast_cancer()
    return np.asarray(d.data, dtype=np.float64), np.asarray(d.target, dtype=np.int64)


def fetch_openml_xy(data_id: int) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as tmpdir:
        d = fetch_openml(data_id=data_id, as_frame=False, parser="auto", data_home=tmpdir)
        X = np.asarray(d.data, dtype=np.float64)
        y = LabelEncoder().fit_transform(np.asarray(d.target)).astype(np.int64)
    return X, y


def fetch_satimage() -> tuple[np.ndarray, np.ndarray]:
    try:
        trn_bytes = _download_bytes([
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.trn",
        ])
        tst_bytes = _download_bytes([
            "https://archive.ics.uci.edu/ml/machine-learning-databases/statlog/satimage/sat.tst",
        ])
    except RuntimeError:
        zbytes = _download_bytes([
            "https://archive.ics.uci.edu/static/public/146/statlog+landsat+satellite.zip",
        ])
        with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
            names = {pathlib.Path(n).name.lower(): n for n in zf.namelist()}
            trn_bytes = zf.read(names["sat.trn"])
            tst_bytes = zf.read(names["sat.tst"])

    trn = np.loadtxt(io.BytesIO(trn_bytes), dtype=np.float64)
    tst = np.loadtxt(io.BytesIO(tst_bytes), dtype=np.float64)
    full = np.vstack([trn, tst])
    X = np.asarray(full[:, :-1], dtype=np.float64)
    y = LabelEncoder().fit_transform(full[:, -1].astype(np.int64)).astype(np.int64)
    return X, y


def fetch_occupancy_sensors() -> dict[str, np.ndarray]:
    zbytes = _download_bytes([
        "https://archive.ics.uci.edu/static/public/357/occupancy+detection.zip",
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00357/occupancy_data.zip",
    ])
    sensor_cols = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
    split_order = [("train", "datatraining.txt"), ("test1", "datatest.txt"), ("test2", "datatest2.txt")]

    X_parts, y_parts, split_parts = [], [], []
    with zipfile.ZipFile(io.BytesIO(zbytes)) as zf:
        by_name = {pathlib.Path(n).name.lower(): n for n in zf.namelist()}
        for split_tag, fname in split_order:
            raw = zf.read(by_name[fname]).decode("utf-8")
            reader = csv.reader(io.StringIO(raw))
            header = [col.strip().strip('"') for col in next(reader)]
            col_idx = {col: i for i, col in enumerate(header)}
            rows_x, rows_y = [], []
            for row in reader:
                if not row:
                    continue
                # UCI Occupancy Detection files have an unlabeled leading row-index column
                # (len(row) == len(header) + 1), so align from the right.
                aligned = row[-len(header):]
                rows_x.append([float(aligned[col_idx[c]]) for c in sensor_cols])
                rows_y.append(int(aligned[col_idx["Occupancy"]]))
            X_parts.append(np.asarray(rows_x, dtype=np.float64))
            y_parts.append(np.asarray(rows_y, dtype=np.int64))
            split_parts.append(np.full(len(rows_y), split_tag))

    return {
        "X": np.vstack(X_parts),
        "y": np.concatenate(y_parts),
        "sensor_names": np.asarray(sensor_cols),
        "split": np.concatenate(split_parts),
    }


def main() -> int:
    if not MANIFEST_PATH.exists():
        print(f"ERROR: Manifest not found: {MANIFEST_PATH}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    loaders = {
        "breast_cancer_wisconsin": fetch_breast_cancer,
        "ionosphere": lambda: fetch_openml_xy(59),
        "spambase": lambda: fetch_openml_xy(44),
        "satimage": fetch_satimage,
        "waveform": lambda: fetch_openml_xy(60),
    }

    all_ok = True
    for rec in manifest:
        name = rec["name"]
        out_path = DATA_DIR / f"{name}.npz"
        print(f"[FETCH] {name} ...", flush=True)
        if name in loaders:
            X, y = loaders[name]()
            arrays = {"X": X, "y": y}
        elif name == "occupancy_sensors":
            arrays = fetch_occupancy_sensors()
            X, y = arrays["X"], arrays["y"]
        else:
            print(f"ERROR: Unknown dataset in manifest: {name}", file=sys.stderr)
            all_ok = False
            continue

        assert X.shape == (rec["n_samples"], rec["n_features"]), (
            f"{name} X shape {X.shape} != {(rec['n_samples'], rec['n_features'])}"
        )
        assert len(y) == rec["n_samples"] and len(np.unique(y)) == rec["n_classes"], (
            f"{name} y mismatch: len={len(y)}, classes={len(np.unique(y))}"
        )

        save_deterministic_npz(out_path, **arrays)
        actual_sha = compute_sha256(out_path)
        expected_sha = rec.get("sha256", "")
        if actual_sha == expected_sha:
            print(f"  PASS {out_path.name} sha256={actual_sha}")
        else:
            print(
                f"  FAIL {out_path.name}: expected={expected_sha} actual={actual_sha}",
                file=sys.stderr,
            )
            all_ok = False

    # Always fetch occupancy_sensors.npz if not already in manifest
    if not any(rec["name"] == "occupancy_sensors" for rec in manifest):
        occ_path = DATA_DIR / "occupancy_sensors.npz"
        print("[FETCH] occupancy_sensors (UCI ID 357) ...", flush=True)
        occ_arrays = fetch_occupancy_sensors()
        save_deterministic_npz(occ_path, **occ_arrays)
        occ_sha = compute_sha256(occ_path)
        print(
            f"  OK   {occ_path.name} shape={occ_arrays['X'].shape} sha256={occ_sha}"
        )

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
