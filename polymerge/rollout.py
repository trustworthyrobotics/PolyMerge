"""Single-integrator CBF rollout loop and default CBF/CLF parameters."""
from collections import deque

import numpy as np
import torch

from .controller import SingleIntegratorCLF


DELTA_T = 0.01
CBF_ALPHA = 2.0
CBF_RADIUS = 0.05
CBF_KAPPA = 100
CBF_B = 10
CLF_GAMMA = 1.5


def rollout(start_np, goal_np, cbf, dynamics, device):
    start = torch.tensor(start_np, device=device, dtype=torch.float32)
    goal = torch.tensor(goal_np, device=device, dtype=torch.float32)
    controller = SingleIntegratorCLF(dynamics, goal, gamma=CLF_GAMMA, device=device)

    x = start.clone()
    states = [x.detach().cpu().numpy()]

    max_steps = 5000
    stuck_window = 50
    stuck_dist_tol = 1e-3
    stuck_state_tol = 1e-4
    goal_tol = 0.001

    dist_history = deque(maxlen=stuck_window)
    small_move_count = 0
    stop_reason = "max_steps"
    distance_to_goal = float("inf")

    for _ in range(max_steps):
        prev_x = x.clone()

        u = controller.u(x)
        if not cbf.pass_constraint(x, u):
            u = cbf.solve(x, u)

        x = x + DELTA_T * (dynamics.f(x) + dynamics.g(x) @ u)
        states.append(x.detach().cpu().numpy())

        distance_to_goal = torch.norm(x - goal).item()
        dist_history.append(distance_to_goal)

        if distance_to_goal < goal_tol:
            stop_reason = "reached_goal"
            break

        step_move = torch.norm(x - prev_x).item()
        if step_move < stuck_state_tol:
            small_move_count += 1
        else:
            small_move_count = 0
        if small_move_count >= stuck_window:
            stop_reason = "stuck_state"
            break

        if len(dist_history) == stuck_window:
            if max(dist_history) - min(dist_history) < stuck_dist_tol:
                stop_reason = "stuck_distance"
                break

    return {
        "trajectory": np.array(states),
        "stop_reason": stop_reason,
        "final_distance_to_goal": distance_to_goal,
    }
