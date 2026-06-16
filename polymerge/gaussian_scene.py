import torch
import numpy as np
from scipy.stats import chi2
from plyfile import PlyData


def quat_to_R(q):
    """Convert unit quaternions (..., 4) in (w, x, y, z) order to rotation matrices (..., 3, 3)."""
    r, x, y, z = q.unbind(-1)
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    rx, ry, rz = r*x, r*y, r*z
    R = torch.stack([
        1 - 2*(yy + zz),   2*(xy - rz),       2*(xz + ry),
        2*(xy + rz),       1 - 2*(xx + zz),   2*(yz - rx),
        2*(xz - ry),       2*(yz + rx),       1 - 2*(xx + yy)
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))
    return R


class GaussianScene:
    """
    Loads a 3D Gaussian Splatting scene from a .ply file.

    Each Gaussian is a multivariate normal: N(center, R diag(exp(scale))^2 R^T).
    """

    def __init__(self, ply_dir, device="cpu", dtype=torch.double, store_R=False):
        self.device = device
        self.dtype = dtype

        plydata = PlyData.read(ply_dir)
        v = plydata['vertex'].data

        x  = np.asarray(v['x']);  y  = np.asarray(v['y']);  z  = np.asarray(v['z'])
        s0 = np.asarray(v['scale_0']); s1 = np.asarray(v['scale_1']); s2 = np.asarray(v['scale_2'])
        r  = np.asarray(v['rot_0']);   rx = np.asarray(v['rot_1'])
        ry = np.asarray(v['rot_2']);   rz = np.asarray(v['rot_3'])

        self.centers = torch.from_numpy(np.stack([x, y, z], axis=1)).to(device, dtype)
        self.scales  = torch.from_numpy(np.stack([s0, s1, s2], axis=1)).to(device, dtype)
        self.quats   = torch.from_numpy(np.stack([r, rx, ry, rz], axis=1)).to(device, dtype)

        # Squared Mahalanobis radius of the 1-sigma (68.27%) ellipsoid in 3D.
        self.D2 = torch.tensor(chi2.ppf(0.6827, df=3), device=device, dtype=dtype)
        self.R = quat_to_R(self.quats) if store_R else None

    def ellipsoid_aabbs(self, grid_size):
        """Return (lo_idx, hi_idx) integer grid indices of each Gaussian's axis-aligned bounding box."""
        R = self.R if self.R is not None else quat_to_R(self.quats)
        s = torch.exp(self.scales)
        h = (torch.abs(R) @ (torch.sqrt(self.D2) * s)[..., None]).squeeze(-1)
        lo_idx = torch.floor((self.centers - h) / grid_size).to(torch.long)
        hi_idx = torch.floor((self.centers + h) / grid_size).to(torch.long)
        return lo_idx, hi_idx
