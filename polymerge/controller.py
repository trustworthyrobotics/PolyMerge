import torch
from .dynamics import ControlAffineSystem, SingleIntegratorSystem


class CLF:
    def __init__(self, dynamics: ControlAffineSystem, V_fun, u_fun, gamma, device="cpu"):
        self.dynamics = dynamics
        self._V_fun = V_fun
        self._u_fun = u_fun
        self.gamma = float(gamma)
        self.device = device

    def v(self, x):
        return self._V_fun(x)

    def u(self, x):
        return self._u_fun(x)


class SingleIntegratorCLF(CLF):
    def __init__(self, dynamics: SingleIntegratorSystem, goal, gamma, device="cpu"):
        self.goal = goal.to(device)

        def V(x):
            x = x.to(device)
            return 0.5 * (torch.norm(x - self.goal) ** 2)

        def u(x):
            x = x.to(device)
            fx, gx = dynamics.f(x), dynamics.g(x)
            e = x - self.goal
            a = gx.T @ e
            b = -(e @ fx) - gamma * V(x)
            denom = (torch.norm(a) ** 2).clamp_min(1e-12)
            return (b / denom) * a

        super().__init__(dynamics, V, u, gamma, device)
