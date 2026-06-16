import torch


class ControlAffineSystem:
    def __init__(self, state_dim, control_dim, f_fun, g_fun, device="cpu"):
        self.state_dim = state_dim
        self.control_dim = control_dim
        self._f = f_fun
        self._g = g_fun
        self.device = device

    def f(self, x):
        return self._f(x)

    def g(self, x):
        return self._g(x)


class SingleIntegratorSystem(ControlAffineSystem):
    def __init__(self, n, device="cpu"):
        f_fun = lambda x: torch.zeros(n, dtype=torch.float32, device=device)
        g_fun = lambda x: torch.eye(n, dtype=torch.float32, device=device)
        super().__init__(state_dim=n, control_dim=n, f_fun=f_fun, g_fun=g_fun, device=device)
