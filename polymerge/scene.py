from typing import List
import torch
import numpy as np
from scipy.spatial import ConvexHull
from .utils import Polyhedron, _faces_from_hull


class HalfPlane:
    def __init__(self, n, w):
        self.n = n
        self.w = w


class Polytope:
    def __init__(self, halfplanes: List[HalfPlane]):
        self.ns = torch.vstack([halfplane.n for halfplane in halfplanes])
        self.ws = torch.vstack([halfplane.w for halfplane in halfplanes])
        self.nfaces = len(self.ns)

    @classmethod
    def from_hull(cls, hull: ConvexHull):
        V = hull.points[hull.vertices]
        faces = _faces_from_hull(hull)
        P = Polyhedron(vertices=V, faces=faces)

        halfplanes = []
        for face in P.faces:
            assert face["n"].shape == (3, 1)
            assert face["w"].shape == (3, 1)
            halfplanes.append(
                HalfPlane(
                    n=torch.tensor(face["n"].flatten()),
                    w=torch.tensor(face["w"].flatten()),
                )
            )
        return cls(halfplanes)


class PolytopeScene:
    def __init__(self, polytopes: List[Polytope] = [], ids: List[int] = [], device: str = "cpu"):
        assert len(polytopes) == len(ids)
        assert len(np.unique(ids)) == len(ids)

        self.device = device
        self.npolys = len(polytopes)

        if len(polytopes) > 0:
            self.ns = torch.vstack([p.ns for p in polytopes]).to(torch.float32).to(self.device)
            self.ws = torch.vstack([p.ws for p in polytopes]).to(torch.float32).to(self.device)
            self.ids = torch.hstack(
                [torch.tensor([id] * p.nfaces) for p, id in zip(polytopes, ids)]
            ).to(self.device)
        else:
            self.ns = torch.empty((0, 3), dtype=torch.float32, device=self.device)
            self.ws = torch.empty((0, 3), dtype=torch.float32, device=self.device)
            self.ids = torch.empty((0,), dtype=torch.long, device=self.device)

    @classmethod
    def from_hulls(cls, hulls: List[ConvexHull], device: str = "cpu"):
        polytopes = [Polytope.from_hull(hull) for hull in hulls]
        ids = np.arange(len(polytopes))
        return cls(polytopes, ids, device)
