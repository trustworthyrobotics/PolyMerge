#!/usr/bin/env python3
"""
Quantitative benchmarks for a compressed PolyMerge scene.

Two metrics, both deterministic and text/CSV output (no plots):

  compression-curve : wasted-volume vs polytope-count, read directly from the
                      compressed.pkl produced by compress_scene.py.
  safety            : minimum signed clearance of a trajectory to the polytope
                      scene at a given polytope count (collision if < 0).

Usage:
    python scripts/benchmark.py compression-curve <compressed_pkl> --out curve.csv
    python scripts/benchmark.py safety <compressed_pkl> --trajectory traj.npy \\
        --npolytopes N --radius 0.05 [--device cpu] --out safety.json
"""
import argparse
import json
import pickle

import numpy as np
import torch

from polymerge.compress import replay_merging
from polymerge.scene import PolytopeScene
from polymerge.dynamics import SingleIntegratorSystem
from polymerge.cbf import SpherePolytopeCBF
from polymerge.rollout import CBF_KAPPA, CBF_B, CBF_ALPHA


def _load(pkl):
    with open(pkl, "rb") as f:
        return pickle.load(f)


def compression_curve(args):
    data = _load(args.compressed_pkl)
    sizes = data["cover_sizes"]
    volumes = data["volumes"]
    lines = ["npolytopes,wasted_volume"]
    for n, v in zip(sizes, volumes):
        lines.append(f"{int(n)},{repr(float(v))}")
    text = "\n".join(lines) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"Wrote compression curve ({len(sizes)} rows) to {args.out}")
    else:
        print(text, end="")


def safety(args):
    data = _load(args.compressed_pkl)
    subcover = data["subcover"]
    centers = data["centers"]
    merged = data["merged"]
    grid_size = data["grid_size"]
    cover_sizes = data["cover_sizes"]

    npolytopes = min(args.npolytopes, cover_sizes[0])
    _, checkpoint_hulls = replay_merging(subcover, centers, merged, grid_size, [npolytopes])
    hulls = checkpoint_hulls[npolytopes]

    scene = PolytopeScene.from_hulls(hulls, device=args.device)
    dynamics = SingleIntegratorSystem(n=3, device=args.device)
    cbf = SpherePolytopeCBF(args.radius, scene, dynamics,
                            kappa=CBF_KAPPA, b=CBF_B, alpha=CBF_ALPHA, device=args.device)

    traj = np.load(args.trajectory)
    clearances = []
    for p in traj:
        x = torch.tensor(p, device=args.device, dtype=torch.float32)
        clearances.append(cbf.get_h_true(x).item())
    clearances = np.array(clearances)

    result = {
        "npolytopes": int(npolytopes),
        "radius": float(args.radius),
        "n_steps": int(traj.shape[0]),
        "min_clearance": repr(float(clearances.min())),
        "n_collisions": int((clearances < 0.0).sum()),
    }
    text = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"Wrote safety report to {args.out}")
    else:
        print(text, end="")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compression-curve")
    c.add_argument("compressed_pkl")
    c.add_argument("--out", default=None)
    c.set_defaults(func=compression_curve)

    s = sub.add_parser("safety")
    s.add_argument("compressed_pkl")
    s.add_argument("--trajectory", required=True)
    s.add_argument("--npolytopes", type=int, required=True)
    s.add_argument("--radius", type=float, default=0.05)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", default=None)
    s.set_defaults(func=safety)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
