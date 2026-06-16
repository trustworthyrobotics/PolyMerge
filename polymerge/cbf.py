import torch
from .scene import PolytopeScene
from .dynamics import ControlAffineSystem


class CBF:
    def __init__(self, scene: PolytopeScene, dynamics: ControlAffineSystem, alpha=None, device="cpu"):
        self.scene = scene
        self.dynamics = dynamics
        self.alpha = alpha
        self.device = device

    def get_h(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def get_h_dot(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def pass_constraint(self, x: torch.Tensor, u: torch.Tensor) -> bool:
        raise NotImplementedError

    def solve(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class SpherePolytopeCBF(CBF):
    """
    Relative-degree-1 CBF for a spherical agent among polytope obstacles.

    h(x) is a smooth under-approximation of the min signed distance using
    log-sum-exp (softmax within each polytope, softmin across polytopes).
    """

    def __init__(self, r, scene: PolytopeScene, dynamics: ControlAffineSystem,
                 kappa, b, alpha, device="cpu"):
        self.r = r
        self.kappa = float(kappa)
        self.b = float(b)
        super().__init__(scene, dynamics, alpha=alpha, device=device)
        self.npolys = scene.npolys
        self.h = None
        self.h_dot = None
        self.softmax_weights = None
        self.softmin_weights = None
        self._a = None
        self._c = None

    def get_h(self, x: torch.Tensor) -> torch.Tensor:
        eps = 1e-20
        x = x.to(self.device)

        hs = (self.scene.ns * (x - self.scene.ws)).sum(dim=-1) - self.r

        hs_ = self.kappa * hs
        hs_maxs = torch.zeros(self.npolys, dtype=torch.float32, device=self.device) \
            .scatter_reduce_(dim=0, index=self.scene.ids, src=hs_, reduce="max", include_self=False)
        hs_shifted = torch.exp(hs_ - hs_maxs[self.scene.ids])
        hs_shifted_sum = torch.zeros(self.npolys, dtype=torch.float32, device=self.device) \
            .scatter_reduce_(dim=0, index=self.scene.ids, src=hs_shifted, reduce="sum", include_self=False)

        hps = (hs_maxs + torch.log(hs_shifted_sum + eps) - self.b) / self.kappa

        hps_ = -self.kappa * hps
        hps_max = torch.max(hps_)
        hps_shifted = torch.exp(hps_ - hps_max)
        hps_shifted_sum = torch.sum(hps_shifted)
        h = -(hps_max + torch.log(hps_shifted_sum + eps)) / self.kappa

        self.h = h
        self.softmax_weights = hs_shifted / (hs_shifted_sum[self.scene.ids] + eps)
        self.softmin_weights = hps_shifted / (hps_shifted_sum + eps)
        return h

    def get_h_dot(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        D = x.numel()

        softmax_ns = torch.zeros((self.npolys, D), dtype=torch.float32, device=self.device) \
            .scatter_reduce_(
                dim=0,
                index=self.scene.ids[:, None].expand(-1, D),
                src=(self.softmax_weights.unsqueeze(-1) * self.scene.ns),
                reduce="sum",
                include_self=False
            )

        grad_h = (self.softmin_weights.unsqueeze(-1) * softmax_ns).sum(dim=0)
        self.h_dot = grad_h
        return grad_h

    def get_h_true(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        hs = (self.scene.ns * (x - self.scene.ws)).sum(dim=-1) - self.r
        hs_maxs = torch.zeros(self.npolys, dtype=torch.float32, device=self.device) \
            .scatter_reduce_(dim=0, index=self.scene.ids, src=hs, reduce="max", include_self=False)
        return torch.min(hs_maxs)

    def pass_constraint(self, x: torch.Tensor, u: torch.Tensor) -> bool:
        x = x.to(self.device)
        u = u.to(self.device)

        h = self.get_h(x)
        a = self.get_h_dot(x)
        fx = self.dynamics.f(x)
        gx = self.dynamics.g(x)

        lhs = a @ (fx + gx @ u) + (self.alpha * h)
        self._a = a
        self._c = lhs

        lhs = lhs.flatten()
        if lhs.numel() != 1:
            raise ValueError(f"Expected scalar CBF constraint, got shape {lhs.shape}")
        return bool(lhs.item() >= 0.0)

    def solve(self, x: torch.Tensor, u: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        x = x.to(self.device)
        u = u.to(self.device)

        if self._c is None or self._a is None:
            if self.pass_constraint(x, u):
                return u
        else:
            if self._c.item() >= 0.0:
                return u

        a = self._a
        fx = self.dynamics.f(x)
        gx = self.dynamics.g(x)
        h = self.h if self.h is not None else self.get_h(x)
        r = a @ (fx + gx @ u) + (self.alpha * h)
        d = gx.T @ a
        denom = (d @ d).clamp_min(eps)
        return u - (r / denom) * d
