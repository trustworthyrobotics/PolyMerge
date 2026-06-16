from typing import List, Sequence, Tuple, Set
from tqdm import tqdm
from scipy.spatial import ConvexHull
import numpy as np
from collections import defaultdict
from heapq import heappush, heappop
from itertools import product
import torch

from .geometry import segment_aabb_intersections_batched, voxel_edges_vs_hull

# Device used for the torch geometry kernels in _partial_overlap_volume. The
# compression pipeline is CPU-only and deterministic.
device = "cpu"


# Corner offsets for a unit voxel centered at an integer coordinate.
# Each voxel at integer index i spans [i-1, i+1] in each axis.
_offsets = np.array([
    [sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
], dtype=int)


def _to_corners(centers, unique=True):
    corners = centers[:, None, :] + _offsets[None, :, :]
    if unique:
        return np.unique(corners.reshape(-1, 3), axis=0)
    return corners


# ---------------------------------------------------------------------------
# Initial cover construction
# ---------------------------------------------------------------------------

def centers_to_cover_fast(centers_int, eps=1e-12, n=1, verbose=False):
    """
    Build an initial set cover from integer voxel centers.

    For each center, the candidate subset includes all neighbors within ±2 grid steps.
    The cost of each subset is the wasted volume of its convex hull beyond the voxels it
    contains (lower cost = tighter fit).

    Returns a list of (set_of_indices, cost) tuples, one per center.
    """
    T = centers_int
    key_dtype = np.dtype((np.void, T.dtype.itemsize * T.shape[1]))
    T_keys = np.ascontiguousarray(T).view(key_dtype).ravel()
    perm = np.argsort(T_keys, kind="quicksort")
    T_sorted = T_keys[perm]

    cover = []
    differences = np.arange(-n, n + 1, 1) * 2

    for i, center in tqdm(enumerate(centers_int), disable=not verbose):
        possible_values_per_col = [a + differences for a in center]
        possible_neighbours = np.array(list(product(*possible_values_per_col)))
        Q_keys = np.ascontiguousarray(possible_neighbours).view(key_dtype).ravel()
        pos = np.searchsorted(T_sorted, Q_keys, side="left")

        valid = pos < T_sorted.size
        found = np.zeros(Q_keys.shape, dtype=bool)
        if np.any(valid):
            found[valid] = (T_sorted[pos[valid]] == Q_keys[valid])

        found_indices = np.full(possible_neighbours.shape[0], -1, dtype=int)
        if np.any(found):
            found_indices[found] = perm[pos[found]]
        found_indices = np.sort(found_indices[found_indices >= 0])

        ball_points = centers_int[found_indices]
        voxel_corners = _to_corners(ball_points)
        cost = ConvexHull(voxel_corners).volume / 8 - len(ball_points)
        cover.append((set(found_indices.tolist()), cost + eps))

    return cover


# ---------------------------------------------------------------------------
# Greedy weighted set cover
# ---------------------------------------------------------------------------

def greedy_set_cover(
    universe: Set,
    subsets: Sequence[Tuple[Set, float]],
    verbose: bool = False,
) -> List[int]:
    """
    Greedy cost-weighted set cover.

    Repeatedly selects the subset with the highest (gain / cost) ratio until
    all elements of universe are covered. Uses a lazy-deletion max-heap for
    efficiency when subsets are small.

    Returns a list of chosen subset indices.
    """
    if not isinstance(universe, set):
        universe = set(universe)
    n_universe = len(universe)

    subsets = [(S & universe, cost) for (S, cost) in subsets]

    union_all = set().union(*(S for S, _ in subsets)) if subsets else set()
    if union_all != universe:
        raise ValueError("Universe cannot be covered by the given subsets")

    covered: Set = set()
    chosen: List[int] = []

    element_to_sets = defaultdict(list)
    for i, (S, _) in enumerate(subsets):
        for x in S:
            element_to_sets[x].append(i)

    gains = [len(S) for S, _ in subsets]
    costs = [cost for _, cost in subsets]
    version = [0] * len(subsets)

    heap = []
    for i in range(len(subsets)):
        if gains[i] > 0:
            heappush(heap, (-gains[i] / costs[i], i, version[i]))

    remaining = n_universe
    pbar = tqdm(total=n_universe, disable=not verbose)

    while remaining > 0:
        if not heap:
            raise ValueError("Universe cannot be fully covered (no useful subset left)")

        neg_eff, i, ver_at_insert = heappop(heap)
        if ver_at_insert != version[i] or gains[i] == 0:
            continue

        S_i, _ = subsets[i]
        newly_covered = [x for x in S_i if x not in covered]
        if not newly_covered:
            gains[i] = 0
            version[i] += 1
            continue

        chosen.append(i)
        gains[i] = 0
        version[i] += 1

        for x in newly_covered:
            covered.add(x)
            remaining -= 1
            pbar.update(1)
            for j in element_to_sets[x]:
                if gains[j] > 0:
                    gains[j] -= 1
                    version[j] += 1
                    if gains[j] > 0:
                        heappush(heap, (-gains[j] / costs[j], j, version[j]))

    pbar.close()
    return chosen


# ---------------------------------------------------------------------------
# Partial overlap volume (used as merge cost)
# ---------------------------------------------------------------------------

def _partial_overlap_volume(hull, occupied_voxels):
    """Volume of the hull that overlaps with voxels not fully contained in it."""
    max_pts = np.max(hull.points, axis=0).astype(int)
    min_pts = np.min(hull.points, axis=0).astype(int)

    nearby = occupied_voxels[
        np.all((occupied_voxels >= min_pts) & (occupied_voxels <= max_pts), axis=1)
    ]

    corners = _to_corners(nearby, unique=False)
    corners_h = np.concatenate([corners, np.ones(corners.shape[:-1])[..., np.newaxis]], axis=-1)
    plane_eval = np.einsum("pcd,ed->pec", corners_h, hull.equations)

    corners_mask = (plane_eval <= 1e-6).all(1)
    voxels_mask = (~corners_mask).any(-1) & corners_mask.any(-1)

    corners_mask = corners_mask[voxels_mask]
    voxels_intersected = nearby[voxels_mask]
    corners_intersected = corners[voxels_mask]

    P_hull_edge, _, voxel_idx_hull_edge, _, _ = segment_aabb_intersections_batched(
        torch.tensor(hull.points, device=device, dtype=torch.float32),
        torch.tensor(hull.simplices, device=device, dtype=torch.long),
        torch.tensor(voxels_intersected - 1, device=device, dtype=torch.float),
        torch.tensor(voxels_intersected + 1, device=device, dtype=torch.float),
        eps=1e-9, voxel_chunk=8192)

    P_voxel_edge, voxel_idx_voxel_edge, _, _, _, _ = voxel_edges_vs_hull(
        hull.points, hull,
        torch.tensor(voxels_intersected - 1, device=device, dtype=torch.float),
        torch.tensor(voxels_intersected + 1, device=device, dtype=torch.float),
        eps=1e-7, device=device, dtype=torch.float32, edge_chunk=32768)

    sort_order = np.argsort(voxel_idx_hull_edge)
    P_hull_edge = P_hull_edge[sort_order]
    voxel_idx_hull_edge = voxel_idx_hull_edge[sort_order]

    sort_order = np.argsort(voxel_idx_voxel_edge)
    P_voxel_edge = P_voxel_edge[sort_order]
    voxel_idx_voxel_edge = voxel_idx_voxel_edge[sort_order]

    partial_volumes = []
    for i in range(len(voxels_intersected)):
        ci = corners_intersected[i]
        cm = corners_mask[i]
        candidates = torch.concat([
            torch.tensor(ci[cm], device=device, dtype=torch.float),
            P_hull_edge[voxel_idx_hull_edge == i],
            P_voxel_edge[voxel_idx_voxel_edge == i],
        ])
        candidates = torch.unique(torch.round(candidates * 10000) / 10000, dim=0)
        try:
            partial_volumes.append(ConvexHull(candidates.cpu().numpy()).volume)
        except Exception:
            continue

    return sum(partial_volumes)


def _merge_cost(centers_a, centers_b, all_centers):
    """Cost of merging two groups: wasted volume of their combined convex hull."""
    merged = np.unique(np.vstack((centers_a, centers_b)), axis=0)
    hull = ConvexHull(_to_corners(merged))
    return hull.volume - (_partial_overlap_volume(hull, all_centers) + 8 * len(merged))


# ---------------------------------------------------------------------------
# Agglomerative clustering
# ---------------------------------------------------------------------------

def _AABB_overlap(AABBs):
    A = np.asarray(AABBs)
    A_min, A_max = A[:, 0, :], A[:, 1, :]
    cond = (A_max[:, None, :] >= A_min[None, :, :]) & (A_max[None, :, :] >= A_min[:, None, :])
    return np.all(cond, axis=2)


def _update_distance(subcover, centers, i_, j_, metrics, hulls_all, AABBs_all, overlap_filter):
    """Remove merged pair from the distance matrix and add the merged cluster."""
    m = metrics.shape[0]
    distances = np.array(metrics)
    i, j = min(i_, j_), max(i_, j_)

    hulls_all.pop(j)
    hulls_all.pop(i)
    AABBs_all = np.delete(np.delete(AABBs_all, j, axis=0), i, axis=0)

    merged_centers = np.unique(np.vstack((centers[subcover[i_]], centers[subcover[j_]])), axis=0)
    chull = ConvexHull(_to_corners(merged_centers))
    hulls_all.append(chull)
    AABBs_all = np.array(AABBs_all.tolist() + [
        np.stack([np.min(chull.points, axis=0), np.max(chull.points, axis=0)])
    ])
    overlap_filter = _AABB_overlap(AABBs_all)

    for ax in (j, i):
        distances = np.delete(np.delete(distances, ax, axis=0), ax, axis=1)

    new_distances = np.ones((m - 1, m - 1)) * np.inf
    new_distances[:m - 2, :m - 2] = distances
    distances = new_distances

    subcover_new = [x for k, x in enumerate(subcover) if k != i_ and k != j_]
    subcover_new.append(np.unique(subcover[i_] + subcover[j_]).tolist())
    subcover = subcover_new

    for k, c in enumerate(subcover[:-1]):
        if overlap_filter[-1, k]:
            c_centers = centers[c]
            c_merged = np.unique(np.vstack((c_centers, merged_centers)), axis=0)
            c_hull = ConvexHull(_to_corners(c_merged))
            distances[-1, k] = c_hull.volume - (_partial_overlap_volume(c_hull, centers) + 8 * len(c_merged))

    return subcover, distances, hulls_all, AABBs_all, overlap_filter


def agglomerative_clustering(subcover_orig, centers, verbose=False):
    """
    Iteratively merge the two polytopes with the lowest merge cost until one remains.

    Returns:
        cover_sizes: list of polytope counts at each step (descending)
        volumes:     list of total wasted volume at each step
        merged:      list of [i, j] merge pairs (indices into subcover at that step)
    """
    L = len(subcover_orig)

    # --- build initial distance matrix ---
    hulls_all = []
    AABBs_all = np.ones((L, 2, 3)) * np.inf
    if verbose:
        print("Building initial hulls...")
    for i in tqdm(range(L), disable=not verbose):
        pts = centers[subcover_orig[i]]
        chull = ConvexHull(_to_corners(pts))
        hulls_all.append(chull)
        AABBs_all[i] = np.stack([np.min(chull.points, axis=0), np.max(chull.points, axis=0)])

    overlap_filter = _AABB_overlap(AABBs_all)
    distance = np.ones((L, L)) * np.inf

    if verbose:
        print("Building initial cost matrix...")
    rows, cols = np.where(overlap_filter)
    for (r, c) in tqdm(zip(rows, cols), total=len(rows), disable=not verbose):
        if r < c:
            distance[r, c] = _merge_cost(centers[subcover_orig[r]], centers[subcover_orig[c]], centers)

    # --- track per-cluster wasted volumes ---
    individual_volumes = []
    if verbose:
        print("Computing initial volumes...")
    for cover in tqdm(subcover_orig, disable=not verbose):
        pts = centers[cover]
        hull = ConvexHull(_to_corners(pts))
        individual_volumes.append(hull.volume - (_partial_overlap_volume(hull, centers) + 8 * len(pts)))

    subcover = list(subcover_orig)
    cover_sizes = [len(subcover)]
    volumes = [float(np.sum(individual_volumes))]
    merged = []

    # --- main merge loop ---
    it = 0
    while len(subcover) > 1:
        min_indices = np.where(distance == np.min(distance))
        for c1_idx, c2_idx in zip(min_indices[0], min_indices[1]):
            if c1_idx != c2_idx:
                break

        subcover, distance, hulls_all, AABBs_all, overlap_filter = _update_distance(
            subcover, centers, c1_idx, c2_idx, distance, hulls_all, AABBs_all, overlap_filter)
        it += 1

        individual_volumes.pop(max(c1_idx, c2_idx))
        individual_volumes.pop(min(c1_idx, c2_idx))

        new_pts = centers[subcover[-1]]
        new_hull = ConvexHull(_to_corners(new_pts))
        individual_volumes.append(
            new_hull.volume - (_partial_overlap_volume(new_hull, centers) + 8 * len(new_pts)))

        cover_sizes.append(len(subcover))
        volumes.append(float(np.sum(individual_volumes)))
        merged.append([c1_idx, c2_idx])

        if verbose:
            print(f"  step {it}: polytopes={len(subcover)}, volume={volumes[-1]:.4f}")

    return cover_sizes, volumes, merged


# ---------------------------------------------------------------------------
# Replay merging at a given polytope count
# ---------------------------------------------------------------------------

def replay_merging(subcover, centers, merged, grid_size, checkpoint_sizes: List[int],
                   verbose=False):
    """
    Replay the merge sequence to reconstruct polytopes at specific counts.

    Returns:
        checkpoint_covers: dict mapping size -> list of index lists
        checkpoint_hulls:  dict mapping size -> list of ConvexHull objects (in world coords)
    """
    checkpoint_covers = {}
    checkpoint_hulls = {}
    temp_subcover = list(subcover)

    def _record(size):
        checkpoint_covers[size] = list(temp_subcover)
        checkpoint_hulls[size] = [
            ConvexHull((_to_corners(centers[x]) * grid_size) / 2) for x in temp_subcover
        ]

    if len(temp_subcover) in checkpoint_sizes:
        _record(len(temp_subcover))

    for (i, j) in tqdm(merged, disable=not verbose):
        i_, j_ = min(i, j), max(i, j)
        cover2 = temp_subcover.pop(j_)
        cover1 = temp_subcover.pop(i_)
        temp_subcover.append(np.unique(cover1 + cover2, axis=0).tolist())
        if len(temp_subcover) in checkpoint_sizes:
            _record(len(temp_subcover))
        if len(temp_subcover) < min(checkpoint_sizes):
            break

    return checkpoint_covers, checkpoint_hulls
