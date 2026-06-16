#!/usr/bin/env python3
"""
Run a CBF-based simulation on a compressed Gaussian Splatting scene.

Usage:
    python scripts/simulate.py <compressed_pkl> \\
        --start X Y Z --goal X Y Z --npolytopes N \\
        [--out trajectory.npy] [--device cpu]

The compressed_pkl is produced by scripts/compress_scene.py.
"""
import argparse
import pickle

import numpy as np
import torch

from polymerge.compress import replay_merging
from polymerge.scene import PolytopeScene
from polymerge.dynamics import SingleIntegratorSystem
from polymerge.cbf import SpherePolytopeCBF
from polymerge.rollout import rollout, CBF_RADIUS, CBF_KAPPA, CBF_B, CBF_ALPHA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("compressed_pkl", help="Path to compressed.pkl from compress_scene.py")
    parser.add_argument("--start", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                        help="Start position")
    parser.add_argument("--goal", nargs=3, type=float, required=True, metavar=("X", "Y", "Z"),
                        help="Goal position")
    parser.add_argument("--npolytopes", type=int, required=True,
                        help="Number of polytopes to reconstruct from the compressed scene")
    parser.add_argument("--out", default=None,
                        help="Path to save trajectory as .npy file (optional)")
    parser.add_argument("--device", default="cpu",
                        help="Torch device, e.g. cpu or cuda:0 (default: cpu)")
    args = parser.parse_args()

    device = torch.device(args.device)

    print("Loading compressed scene...")
    with open(args.compressed_pkl, "rb") as f:
        data = pickle.load(f)

    subcover = data["subcover"]
    centers = data["centers"]
    merged = data["merged"]
    grid_size = data["grid_size"]
    cover_sizes = data["cover_sizes"]

    max_available = cover_sizes[0]
    npolytopes = min(args.npolytopes, max_available)
    if npolytopes < args.npolytopes:
        print(f"Warning: only {max_available} polytopes available; using {npolytopes}.")

    print(f"Reconstructing scene with {npolytopes} polytopes...")
    _, checkpoint_hulls = replay_merging(subcover, centers, merged, grid_size, [npolytopes])
    hulls = checkpoint_hulls[npolytopes]

    scene = PolytopeScene.from_hulls(hulls, device=str(device))
    dynamics = SingleIntegratorSystem(n=3, device=str(device))
    cbf = SpherePolytopeCBF(
        CBF_RADIUS, scene, dynamics,
        kappa=CBF_KAPPA, b=CBF_B, alpha=CBF_ALPHA,
        device=str(device)
    )

    start = np.array(args.start, dtype=np.float32)
    goal = np.array(args.goal, dtype=np.float32)

    print(f"Running simulation: start={start}, goal={goal}")
    result = rollout(start, goal, cbf, dynamics, str(device))

    traj = result["trajectory"]
    print(f"  Stop reason:              {result['stop_reason']}")
    print(f"  Final distance to goal:   {result['final_distance_to_goal']:.4f}")
    print(f"  Trajectory steps:         {len(traj)}")

    if args.out:
        np.save(args.out, traj)
        print(f"  Trajectory saved to {args.out}")


if __name__ == "__main__":
    main()
