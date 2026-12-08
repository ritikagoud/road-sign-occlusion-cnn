"""Load GTSRB (Kaggle CSV layout), crop the sign ROI and split by physical sign track."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

IMAGE_SIZE = 32

@dataclass
class Arrays:
    x_train: np.ndarray
    y_train: np.ndarray
    groups: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray

def _read_csv(root: Path, filename: str):
    table = pd.read_csv(root / filename)
    images = []
    for _, row in table.iterrows():
        with Image.open(root / str(row["Path"])) as raw:
            rgb = raw.convert("RGB")
            x1, y1, x2, y2 = [int(row[key]) for key in ("Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2")]
            roi = rgb.crop((x1, y1, x2 + 1, y2 + 1))
            images.append(np.asarray(roi.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)))
    return np.stack(images).astype(np.uint8), table

def track_ids(paths: pd.Series) -> np.ndarray:
    """Separate GTSRB tracks so near-duplicate frames never cross train/validation."""
    names = paths.map(lambda p: "_".join(Path(p).stem.split("_")[:2]))
    return pd.factorize(names)[0].astype(np.int64)

def prepare(root: Path, cache: Path) -> Arrays:
    x_train, train = _read_csv(root, "Train.csv")
    x_test, test = _read_csv(root, "Test.csv")
    result = Arrays(x_train, train["ClassId"].to_numpy(dtype=np.int64),
                    track_ids(train["Path"]), x_test,
                    test["ClassId"].to_numpy(dtype=np.int64))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **result.__dict__)
    return result

def load_arrays(root: Path | None, cache: Path) -> Arrays:
    if cache.exists():
        with np.load(cache) as archive:
            return Arrays(**{key: archive[key] for key in Arrays.__dataclass_fields__})
    if root is None:
        raise FileNotFoundError(f"{cache} is missing. Supply --data-root pointing to extracted GTSRB CSVs and images.")
    return prepare(root, cache)

def track_split(y: np.ndarray, groups: np.ndarray, val_fraction: float = 0.2, seed: int = 42):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between zero and one")
    rng = np.random.default_rng(seed)
    valid_tracks = []
    for cls in np.unique(y):
        tracks = np.unique(groups[y == cls]).copy()
        rng.shuffle(tracks)
        count = min(len(tracks) - 1, max(1, round(len(tracks) * val_fraction)))
        valid_tracks.extend(tracks[:count])
    mask = np.isin(groups, valid_tracks)
    return np.flatnonzero(~mask), np.flatnonzero(mask)

def cap_per_class(y: np.ndarray, indices: np.ndarray, cap: int, seed: int = 42):
    if cap <= 0:
        return indices
    rng = np.random.default_rng(seed)
    chunks = [rng.permutation(indices[y[indices] == label])[:cap] for label in np.unique(y[indices])]
    return np.sort(np.concatenate(chunks))
