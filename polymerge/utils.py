from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict
import numpy as np
from scipy.spatial import ConvexHull
import torch


@dataclass
class Polyhedron:
    vertices: np.ndarray                    # (m, 3)
    faces: List[Dict[str, np.ndarray]]      # [{"n": (3,1), "w": (3,1)}, ...]


def _faces_from_hull(hull: ConvexHull) -> List[Dict[str, np.ndarray]]:
    """Build outward face parameters from a SciPy ConvexHull."""
    faces = []
    for a, b, c, d in hull.equations:
        n_raw = np.array([a, b, c], dtype=float)
        ln = np.linalg.norm(n_raw)
        if ln == 0.0:
            continue
        n_unit = (n_raw / ln).reshape(3, 1)
        w = (-(d / (ln**2)) * n_raw).reshape(3, 1)
        faces.append({"n": n_unit, "w": w})
    return faces


def cartesian_concat(base: torch.Tensor, diff: torch.Tensor, batch_offset: int):
    out_list = []
    idx_list = []
    for i, (x, y, z) in enumerate(diff.tolist()):
        ranges = [torch.arange(x + 1), torch.arange(y + 1), torch.arange(z + 1)]
        combos = base[i] + torch.cartesian_prod(*ranges)
        out_list.append(combos)
        idx_list += [batch_offset + i] * len(combos)
    return torch.cat(out_list, dim=0), idx_list
