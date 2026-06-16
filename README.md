# PolyMerge (RA-L 2026)

*PolyMerge: Compressing 3D Gaussian Splats With Polytope Coverings for Provably
Safe Resource-Constrained Navigation* — published in IEEE Robotics and Automation
Letters (RA-L), 2026.

Safe navigation in 3D Gaussian Splatting (3DGS) scenes using Control Barrier
Functions (CBFs) over a compressed **convex-polytope** obstacle representation.

The pipeline has two stages:

1. **Compression** — a `.ply` 3DGS scene is voxelized and compressed into a set of
   convex polytopes via greedy weighted set cover followed by agglomerative
   clustering. The full merge history is saved, so the scene can be reconstructed
   at *any* polytope count without recompressing.
2. **Simulation** — a single-integrator agent navigates from a start to a goal
   using a Control Lyapunov Function (CLF) for goal-reaching and a CBF for
   obstacle avoidance.

## Installation

Tested with Python 3.10. Install the package and its pinned dependencies:

```bash
pip install -e .
```

This installs the `polymerge` package and the dependencies in
`requirements.txt`.

## Quickstart

Run the full pipeline on a 3DGS `.ply` scene. Any `.ply` exported by standard 3D
Gaussian Splatting training works — the loader reads the `x,y,z`, `scale_0..2`
(log-scale), and `rot_0..3` (quaternion `w,x,y,z`) fields.

```bash
# 1. Compress the scene into polytopes
python scripts/compress_scene.py /path/to/scene.ply out/ --grid_size 0.1 --k 2

# 2. Navigate from start to goal (npolytopes is clamped to the available max)
python scripts/simulate.py out/compressed.pkl \
    --start X Y Z --goal X Y Z --npolytopes N \
    --out trajectory.npy

# 3. Benchmarks
python scripts/benchmark.py compression-curve out/compressed.pkl --out curve.csv
python scripts/benchmark.py safety out/compressed.pkl \
    --trajectory trajectory.npy --npolytopes N --radius 0.05 --out safety.json
```

Choose `--start`/`--goal` in the same world coordinates as your `.ply`. Tune
`--grid_size` (voxel size, meters) and `--k` (minimum Gaussians overlapping a
voxel for it to count as occupied) to control how aggressively the scene is
discretized. The safety benchmark reports the trajectory's minimum signed
clearance to the polytope scene and flags collisions (`min_clearance < 0`).

## Scripts and arguments

### `scripts/compress_scene.py`
| Argument | Description |
|---|---|
| `ply_path` | Path to the 3DGS `.ply` file |
| `out_dir` | Directory where `compressed.pkl` is saved |
| `--grid_size` | Voxel size in meters (default: `0.1`) |
| `--k` | Min Gaussians overlapping a voxel to mark it occupied (default: `2`) |
| `--verbose` | Progress bars / step logging |

Output `compressed.pkl` contains `subcover`, `centers`, `cover_sizes`, `volumes`,
`merged`, and `grid_size` — the full merge history needed to reconstruct the scene
at any polytope count.

### `scripts/simulate.py`
| Argument | Description |
|---|---|
| `compressed_pkl` | Path to `compressed.pkl` |
| `--start` | Start position (3 floats) |
| `--goal` | Goal position (3 floats) |
| `--npolytopes` | Number of polytopes to reconstruct (clamped to the available max) |
| `--out` | Optional path to save the trajectory as `.npy`, shape `(T, 3)` |
| `--device` | Torch device (default: `cpu`; e.g. `cuda:0`) |

### `scripts/benchmark.py`
| Subcommand | Description |
|---|---|
| `compression-curve <pkl> --out curve.csv` | CSV of wasted-volume vs polytope-count (read from the merge history) |
| `safety <pkl> --trajectory traj.npy --npolytopes N --radius R --out safety.json` | Minimum signed clearance of the trajectory to the polytope scene; reports collisions (`min_clearance < 0`) |

## CBF / CLF parameters

Simulation defaults live in `polymerge/rollout.py`:

| Parameter | Value | Description |
|---|---|---|
| `DELTA_T` | `0.01` | Simulation timestep (s) |
| `CBF_RADIUS` | `0.05` | Agent radius (m) |
| `CBF_KAPPA` | `100` | Log-sum-exp smoothing sharpness |
| `CBF_B` | `10` | CBF bias shift |
| `CBF_ALPHA` | `2.0` | CBF decay rate |
| `CLF_GAMMA` | `1.5` | CLF convergence rate |

## Repository structure

```
polymerge/               importable package
  gaussian_scene.py      3DGS .ply loader (GaussianScene)
  grid_scene.py          occupancy-grid construction (GridScene)
  compress.py            greedy set cover + agglomerative clustering + replay
  geometry.py            hull/voxel intersection geometry helpers
  scene.py               polytope scene representation (PolytopeScene)
  dynamics.py            single-integrator control-affine dynamics
  controller.py          single-integrator CLF controller
  cbf.py                 sphere-vs-polytope Control Barrier Function
  rollout.py             CBF rollout loop + default parameters
  utils.py               geometry dataclasses / helpers
scripts/                 command-line entry points
```

## Citation

If you use this work, please cite:

```bibtex
@ARTICLE{11513900,
  author={Hong, Jihoon and Chiu, Chih-Yuan and Fridovich-Keil, Sara and Chou, Glen},
  journal={IEEE Robotics and Automation Letters},
  title={PolyMerge: Compressing 3D Gaussian Splats With Polytope Coverings for Provably Safe Resource-Constrained Navigation},
  year={2026},
  volume={11},
  number={7},
  pages={8512-8519},
  keywords={Modeling;Convex hulls;Drones;Navigation;Ellipsoids;Safety;Hardware;Trajectory;Memory;Merging;Vision-based navigation;collision avoidance;reactive and sensor-based planning},
  doi={10.1109/LRA.2026.3692083}}
```

## License

See [LICENSE](LICENSE).
