from itertools import product
from tqdm import tqdm
import torch
import numpy as np

from .gaussian_scene import GaussianScene
from .utils import cartesian_concat


class GridScene:
    """
    Discretizes a GaussianScene into an occupancy grid.

    For each Gaussian, all voxels within its axis-aligned bounding box are recorded
    as candidates. mark_occupied() counts how many Gaussians overlap each voxel and
    returns those with overlap count >= k.
    """

    def __init__(self, gaussian_scene: GaussianScene, grid_size: float,
                 verbose=False, device="cpu"):
        self.device = device
        self.gaussian_scene = gaussian_scene
        self.grid_size = grid_size

        lo_idx, hi_idx = gaussian_scene.ellipsoid_aabbs(grid_size)
        diff_idx = hi_idx - lo_idx
        lo_idx_cpu = lo_idx.cpu()

        all_coordinates = []
        all_indices = []
        batch_size = 10000

        for b in tqdm(range(0, len(lo_idx), batch_size), disable=not verbose,
                      desc="Building voxel map"):
            start = b
            end = min(b + batch_size, len(lo_idx))
            coordinates, idx = cartesian_concat(lo_idx_cpu[start:end], diff_idx[start:end], start)
            all_coordinates.append(coordinates)
            all_indices += idx

        # all_coordinates[i]: grid index of a voxel overlapping gaussian all_indices[i]
        self.all_coordinates = torch.cat(all_coordinates, dim=0).to(device)
        self.all_indices = torch.tensor(all_indices).to(device)

    def mark_occupied(self, k: int = 2):
        """
        Return integer voxel centers for voxels overlapping >= k Gaussians.

        Coordinates are in half-grid units: index i corresponds to world position
        i * grid_size / 2. This matches the convention expected by compress.centers_to_cover_fast.
        """
        unique_coords, inverse = torch.unique(self.all_coordinates, return_inverse=True, dim=0)
        counts = torch.zeros(len(unique_coords), dtype=torch.long, device=self.device)
        counts.scatter_add_(0, inverse, torch.ones(len(inverse), dtype=torch.long, device=self.device))

        occupied_lo_idx = unique_coords[counts >= k]
        # lo_idx * 2 + 1 maps voxel grid indices to half-grid integer centers
        return (occupied_lo_idx * 2 + 1).cpu().numpy()
