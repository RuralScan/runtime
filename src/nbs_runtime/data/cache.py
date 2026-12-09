"""A per-layer cache of what was extracted from Earth Engine, so it is extracted once.

The cache holds RAW extracted arrays (slope, elevation, NDVI, SoilGrids as stored, land-cover class shares).
Nothing in it depends on the recipes: new recipes, other eligible classes or other weights reuse the same
files and never call Earth Engine again. Each layer is saved as soon as it is fetched, so an
interrupted run resumes where it stopped.

A cache folder is keyed by the grid (extent, resolution, shape) and by the assets and methods used. Change
any of them and a new folder is used; nothing is overwritten. Adding a variable to the catalog also starts
a new folder, but nothing already extracted has changed: `adopt` brings those layers into it.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ..grid import Grid

SCHEMA_VERSION = 1


class LayerCache:
    def __init__(self, root: Path | str, grid: Grid, assets: Mapping[str, str], refresh: bool = False):
        self.root = Path(root)
        self.grid = grid
        self.assets = dict(assets)
        self.refresh = refresh
        payload = {
            "schema": SCHEMA_VERSION,
            "bbox": [round(v, 9) for v in grid.bbox],
            "resolution_m": grid.resolution_m,
            "shape": list(grid.shape),
            "assets": self.assets,
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        self.key = hashlib.sha256(blob).hexdigest()[:16]
        self.dir = self.root / self.key
        self._payload = payload

    def _file(self, name: str) -> Path:
        return self.dir / f"{name}.npz"

    def has(self, name: str) -> bool:
        return not self.refresh and self._file(name).exists()

    def get(self, name: str) -> dict[str, np.ndarray] | None:
        """The cached arrays of a layer, or None (also None when refresh is on)."""
        if not self.has(name):
            return None
        with np.load(self._file(name)) as z:
            return {k: z[k].astype(float) for k in z.files}

    def put(self, name: str, arrays: Mapping[str, np.ndarray]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.dir / f"{name}.tmp.npz"
        np.savez_compressed(tmp, **{k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()})
        os.replace(tmp, self._file(name))                       # never leave a half-written file
        meta_path = self.dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
            **self._payload, "created": datetime.now(UTC).isoformat(timespec="seconds"), "layers": {}}
        first = next(iter(arrays.values()))
        meta["layers"][name] = {
            "arrays": list(arrays),
            "shape": list(np.asarray(first).shape),
            "unknown_share": round(float(np.mean([np.isnan(a).mean() for a in arrays.values()])), 4),
            "saved": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def adopt(self) -> list[str]:
        """Bring in the layers of this cache's other folders that are still valid here, and name them.

        A folder is still valid when it is for the same grid and every asset it was built from is defined
        the same way now. That is so after a variable is added to config/variables.toml: what was already
        extracted has not changed, so it is not extracted again.
        """
        adopted = []
        if self.refresh or not self.root.is_dir():
            return adopted
        for folder in sorted(self.root.iterdir()):
            meta_path = folder / "meta.json"
            if folder == self.dir or not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            same_grid = all(meta.get(k) == self._payload[k] for k in ("schema", "bbox", "resolution_m", "shape"))
            if not same_grid or any(self.assets.get(v) != a for v, a in meta.get("assets", {}).items()):
                continue
            for name in meta.get("layers", {}):
                if (folder / f"{name}.npz").exists() and not self._file(name).exists():
                    with np.load(folder / f"{name}.npz") as z:
                        self.put(name, {k: z[k] for k in z.files})
                    adopted.append(name)
        return adopted

    def summary(self) -> dict:
        meta_path = self.dir / "meta.json"
        return json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
