#!/usr/bin/env python3
"""
Compress a Gaussian Splatting scene into a polytope representation.

Usage:
    python scripts/compress_scene.py <ply_path> <out_dir> [--grid_size 0.1] [--k 2]

Output:
    <out_dir>/compressed.pkl  containing subcover, centers, cover_sizes, volumes,
                              merged, and grid_size needed for simulate.py
"""
import argparse
import os
import pickle

from polymerge.gaussian_scene import GaussianScene
from polymerge.grid_scene import GridScene
from polymerge.compress import (
    centers_to_cover_fast,
    greedy_set_cover,
    agglomerative_clustering,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ply_path", help="Path to the Gaussian Splatting .ply file")
    parser.add_argument("out_dir", help="Directory to save compression results")
    parser.add_argument("--grid_size", type=float, default=0.1,
                        help="Voxel grid size in meters (default: 0.1)")
    parser.add_argument("--k", type=int, default=2,
                        help="Min Gaussian overlap count to mark a voxel occupied (default: 2)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("Loading scene...")
    scene = GaussianScene(ply_dir=args.ply_path)
    print(f"  {len(scene.centers)} Gaussians")

    print("Building grid and marking occupied voxels...")
    grid = GridScene(scene, args.grid_size, verbose=args.verbose)
    centers_int = grid.mark_occupied(k=args.k)
    print(f"  {len(centers_int)} occupied voxels")

    if len(centers_int) == 0:
        print("No occupied voxels found. Try a larger grid_size or smaller k.")
        return

    print("Computing initial cover...")
    cover = centers_to_cover_fast(centers_int, verbose=args.verbose)

    print("Running greedy set cover...")
    universe = set(range(len(centers_int)))
    chosen = greedy_set_cover(universe, cover, verbose=args.verbose)
    subcover = [sorted(cover[i][0]) for i in chosen]
    print(f"  Initial polytope count: {len(subcover)}")

    print("Running agglomerative clustering (this may take a while)...")
    cover_sizes, volumes, merged = agglomerative_clustering(subcover, centers_int, verbose=args.verbose)

    out_path = os.path.join(args.out_dir, "compressed.pkl")
    with open(out_path, "wb") as f:
        pickle.dump({
            "subcover": subcover,
            "centers": centers_int,
            "cover_sizes": cover_sizes,
            "volumes": volumes,
            "merged": merged,
            "grid_size": args.grid_size,
        }, f)

    print(f"\nSaved to {out_path}")
    print(f"  Polytope count range: {cover_sizes[-1]} (fully merged) to {cover_sizes[0]} (initial)")


if __name__ == "__main__":
    main()
