"""Low-level geometry helpers for computing hull/voxel intersections."""

import torch
import numpy as np
from scipy.spatial import ConvexHull


def unique_edges_from_triangles(simplices: torch.LongTensor):
    e01 = simplices[:, [0, 1]]
    e12 = simplices[:, [1, 2]]
    e20 = simplices[:, [2, 0]]
    E = torch.cat([e01, e12, e20], dim=0)
    E = torch.sort(E, dim=1).values
    return torch.unique(E, dim=0)


@torch.no_grad()
def segment_aabb_intersections_batched(points, simplices, box_min, box_max,
                                       eps=1e-9, voxel_chunk=8192):
    """Find intersection points between hull edges and axis-aligned voxel faces."""
    device = points.device
    E = unique_edges_from_triangles(simplices)
    P0 = points[E[:, 0]]
    P1 = points[E[:, 1]]
    d = P1 - P0

    e_min = torch.minimum(P0, P1)
    e_max = torch.maximum(P0, P1)

    Ne, T = P0.shape[0], box_min.shape[0]
    all_pts, all_ei, all_vi, all_f, all_t = [], [], [], [], []

    for s in range(0, T, voxel_chunk):
        tmin = s
        tmax = min(T, s + voxel_chunk)
        bmin = box_min[tmin:tmax]
        bmax = box_max[tmin:tmax]
        Tv = bmin.shape[0]

        overlap = (e_max[:, None, :] >= bmin[None, :, :] - eps).all(-1) & \
                  (e_min[:, None, :] <= bmax[None, :, :] + eps).all(-1)
        if not overlap.any():
            continue

        inv_d = torch.where(torch.abs(d) > eps, 1.0 / d, torch.full_like(d, float('inf')))
        t1 = (bmin[None, :, :] - P0[:, None, :]) * inv_d[:, None, :]
        t2 = (bmax[None, :, :] - P0[:, None, :]) * inv_d[:, None, :]

        tmin_ax = torch.minimum(t1, t2)
        tmax_ax = torch.maximum(t1, t2)

        t_enter = torch.maximum(torch.maximum(tmin_ax[..., 0], tmin_ax[..., 1]), tmin_ax[..., 2])
        t_exit = torch.minimum(torch.minimum(tmax_ax[..., 0], tmax_ax[..., 1]), tmax_ax[..., 2])

        valid = overlap & (t_exit >= t_enter - eps) & (t_exit >= -eps) & (t_enter <= 1 + eps)
        if not valid.any():
            continue

        t0 = torch.clamp(t_enter, 0.0, 1.0)
        t1c = torch.clamp(t_exit, 0.0, 1.0)

        a_ent = torch.stack([tmin_ax[..., 0], tmin_ax[..., 1], tmin_ax[..., 2]], dim=-1).argmax(-1)
        side_ent = (t1.gather(-1, a_ent[..., None]).squeeze(-1) >=
                    t2.gather(-1, a_ent[..., None]).squeeze(-1)).to(torch.int64)
        face_ent = a_ent * 2 + side_ent

        a_ex = torch.stack([tmax_ax[..., 0], tmax_ax[..., 1], tmax_ax[..., 2]], dim=-1).argmin(-1)
        side_ex = (t1.gather(-1, a_ex[..., None]).squeeze(-1) <
                   t2.gather(-1, a_ex[..., None]).squeeze(-1)).to(torch.int64)
        face_ex = a_ex * 2 + side_ex

        Q0 = P0[:, None, :] + t0[..., None] * d[:, None, :]
        Q1 = P0[:, None, :] + t1c[..., None] * d[:, None, :]
        single = torch.abs(t1c - t0) <= 1e-12

        ne_idx = torch.arange(Ne, device=device)[:, None].expand(Ne, Tv)
        vo_idx = torch.arange(tmin, tmax, device=device)[None, :].expand(Ne, Tv)

        m0 = valid & ~single
        if m0.any():
            all_pts.append(Q0[m0])
            all_ei.append(ne_idx[m0])
            all_vi.append(vo_idx[m0])
            all_f.append(face_ent[m0])
            all_t.append(t0[m0])

        m1 = valid
        all_pts.append(torch.where(single[..., None], Q0, Q1)[m1])
        all_ei.append(ne_idx[m1])
        all_vi.append(vo_idx[m1])
        all_f.append(torch.where(single, face_ent, face_ex)[m1])
        all_t.append(torch.where(single, t0, t1c)[m1])

    if not all_pts:
        Z = points.new_zeros((0, 3))
        Zl = points.new_zeros((0,), dtype=torch.long)
        return Z, Zl, Zl, Zl, points.new_zeros((0,))

    P = torch.cat(all_pts, dim=0)
    edge_ix = torch.cat(all_ei, dim=0)
    voxel_ix = torch.cat(all_vi, dim=0)
    face_id = torch.cat(all_f, dim=0)
    t_param = torch.cat(all_t, dim=0)

    key = torch.round(P * 1e9).to(torch.int64)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    order = torch.argsort(inv)
    inv_sorted = inv[order]
    mask = torch.ones_like(inv_sorted, dtype=torch.bool)
    mask[1:] = inv_sorted[1:] != inv_sorted[:-1]
    sel = torch.sort(order[mask]).values

    return P[sel], edge_ix[sel], voxel_ix[sel], face_id[sel], t_param[sel]


def voxel_edges_from_boxes(box_min: torch.Tensor, box_max: torch.Tensor):
    """Return all 12 edges of each axis-aligned box."""
    assert box_min.shape == box_max.shape and box_min.shape[1] == 3
    T = box_min.shape[0]
    device, dtype = box_min.device, box_min.dtype
    dlt = box_max - box_min

    def edges_along_axis(a):
        b, c = [i for i in range(3) if i != a]
        B = torch.stack([box_min[:, b], box_min[:, b], box_max[:, b], box_max[:, b]], dim=1)
        C = torch.stack([box_min[:, c], box_max[:, c], box_min[:, c], box_max[:, c]], dim=1)
        A0 = box_min[:, a].unsqueeze(1).expand(T, 4)
        dA = dlt[:, a].unsqueeze(1).expand(T, 4)
        S = torch.zeros((T, 4, 3), dtype=dtype, device=device)
        E = torch.zeros((T, 4, 3), dtype=dtype, device=device)
        S[:, :, a] = A0;  S[:, :, b] = B;  S[:, :, c] = C
        E[:, :, a] = A0 + dA;  E[:, :, b] = B;  E[:, :, c] = C
        vox_ix = torch.arange(T, device=device).repeat_interleave(4)
        local4 = torch.arange(4, device=device).repeat(T)
        return S.reshape(-1, 3), E.reshape(-1, 3), vox_ix, local4

    Sx, Ex, Vx, Lx = edges_along_axis(0)
    Sy, Ey, Vy, Ly = edges_along_axis(1)
    Sz, Ez, Vz, Lz = edges_along_axis(2)

    return (torch.cat([Sx, Sy, Sz], dim=0),
            torch.cat([Ex, Ey, Ez], dim=0),
            torch.cat([Vx, Vy, Vz], dim=0),
            torch.cat([Lx, Ly + 4, Lz + 8], dim=0))


@torch.no_grad()
def clip_segments_to_polyhedron(A: torch.Tensor, b: torch.Tensor,
                                P0: torch.Tensor, P1: torch.Tensor,
                                eps=1e-9, edge_chunk=65536):
    """Clip line segments to the interior of a convex polyhedron {x | Ax + b <= 0}."""
    device = P0.device
    AT = A.t()
    d_all = P1 - P0

    out_Q, out_s, out_f, out_t, out_e = [], [], [], [], []

    for s in range(0, P0.shape[0], edge_chunk):
        e0, e1 = s, min(P0.shape[0], s + edge_chunk)
        P0b = P0[e0:e1]
        db = d_all[e0:e1]

        B = P0b @ AT + b
        K = db @ AT

        pos = K > eps
        neg = K < -eps
        par = ~(pos | neg)

        alive = ~(par & (B > eps)).any(dim=1)
        if not alive.any():
            continue

        Te = torch.where(neg, (-B) / K, torch.full_like(B, float('-inf')))
        Tx = torch.where(pos, (-B) / K, torch.full_like(B, float('inf')))

        t_enter, face_ent = Te.max(dim=1)
        t_exit, face_ex = Tx.min(dim=1)

        inside0 = (B <= eps).all(dim=1)
        t_enter = torch.where(inside0 & torch.isinf(t_enter) & (t_enter < 0),
                              torch.zeros_like(t_enter), t_enter)

        valid = alive & (t_exit >= t_enter - eps) & (t_exit >= -eps) & (t_enter <= 1 + eps)
        if not valid.any():
            continue

        t0 = torch.clamp(t_enter, 0.0, 1.0)
        t1 = torch.clamp(t_exit, 0.0, 1.0)
        Q0 = P0b + t0.unsqueeze(1) * db
        Q1 = P0b + t1.unsqueeze(1) * db
        single = torch.abs(t1 - t0) <= 1e-12
        seg_ids = torch.arange(e0, e1, device=device)

        m0 = valid & ~single
        if m0.any():
            out_Q.append(Q0[m0]);  out_s.append(seg_ids[m0])
            out_f.append(face_ent[m0]);  out_t.append(t0[m0])
            out_e.append(torch.zeros_like(face_ent[m0], dtype=torch.long))

        m1 = valid
        Q_exit = torch.where(single.unsqueeze(1), Q0, Q1)
        F_exit = torch.where(single, face_ent, face_ex)
        T_exit = torch.where(single, t0, t1)
        E_exit = torch.where(single,
                             torch.zeros_like(face_ent, dtype=torch.long),
                             torch.ones_like(face_ex, dtype=torch.long))
        out_Q.append(Q_exit[m1]);  out_s.append(seg_ids[m1])
        out_f.append(F_exit[m1]);  out_t.append(T_exit[m1]);  out_e.append(E_exit[m1])

    if not out_Q:
        Zf = P0.new_zeros((0,), dtype=torch.long)
        return P0.new_zeros((0, 3)), Zf, Zf, P0.new_zeros((0,)), Zf

    Q = torch.cat(out_Q, dim=0)
    seg_ix = torch.cat(out_s, dim=0)
    face_ix = torch.cat(out_f, dim=0)
    t_param = torch.cat(out_t, dim=0)
    ent_or_ex = torch.cat(out_e, dim=0)

    key = torch.round(Q * 1e9).to(torch.int64)
    _, inv = torch.unique(key, dim=0, return_inverse=True)
    order = torch.argsort(inv)
    inv_sorted = inv[order]
    keep_mask = torch.ones_like(inv_sorted, dtype=torch.bool)
    keep_mask[1:] = inv_sorted[1:] != inv_sorted[:-1]
    keep = torch.sort(order[keep_mask]).values

    return Q[keep], seg_ix[keep], face_ix[keep], t_param[keep], ent_or_ex[keep]


def voxel_edges_vs_hull(points_np, hull, box_min, box_max, eps=1e-9,
                        device=None, dtype=torch.float32, edge_chunk=65536):
    """Find intersection points between voxel edges and a convex hull."""
    if device is None:
        device = box_min.device
    H = hull.equations
    A = torch.tensor(H[:, :3], dtype=dtype, device=device)
    b = torch.tensor(H[:, 3], dtype=dtype, device=device)

    E0, E1, voxel_ix_all, edge_local_all = voxel_edges_from_boxes(box_min, box_max)
    Q, seg_ix, face_ix, t_param, ent_or_ex = clip_segments_to_polyhedron(
        A, b, E0, E1, eps=eps, edge_chunk=edge_chunk)

    return Q, voxel_ix_all[seg_ix], edge_local_all[seg_ix], face_ix, t_param, ent_or_ex
