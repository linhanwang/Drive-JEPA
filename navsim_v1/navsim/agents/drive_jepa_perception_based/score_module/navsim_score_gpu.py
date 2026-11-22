"""
NAVSIM v1 training PDMS on the GPU, batched over samples and proposals: the scores of compute_navsim_score.get_sub_score
(fast_transform_trajectory + PDMSimulator + train_pdm_scorer.PDMScorer + key agents) without the per-sample Python,
the shapely geometry and the process pool. Reads the numeric metric cache of scripts/misc/build_score_cache.py.

Same formulas in float64: the LQR tracker and kinematic bicycle model step by step; point-in-polygon by ray crossing
for the ego areas; polygon intersection (touching included, as shapely's intersects) by the separating axis test for
collisions and TTC; the centerline projection with GEOS's project semantics; the comfort metrics' Savitzky-Golay
filters as matrices. Verified against the CPU path by scripts/misc/check_score_gpu.py. Known difference: when several
objects hit a proposal at its first at-fault collision (or TTC) step, the key agent is the lowest object index, where
the STRtree version returns the first object in tree order.
"""
import math
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

try:  # point-in-polygon and the simulation loop as Triton kernels (NAVSIM_SCORE_TRITON=0: the torch fallbacks)
    import triton
    import triton.language as tl
    HAS_TRITON = os.environ.get("NAVSIM_SCORE_TRITON", "1") == "1"
    try:  # Triton >= 3: atan2 / tan / fmod only in the backend's libdevice (NVIDIA, or Intel on triton-xpu)
        from triton.language.extra import libdevice as _libdevice
        _atan2, _tan, _fmod = _libdevice.atan2, _libdevice.tan, _libdevice.fmod
    except ImportError:  # Triton 2.1 (torch 2.1 on the 4090): tl.math has them
        _atan2, _tan, _fmod = tl.math.atan2, tl.math.tan, tl.math.fmod
except ImportError:  # pragma: no cover
    HAS_TRITON = False

# pacifica (nuplan get_pacifica_parameters; the metric caches' ego states all carry it)
HALF_LENGTH = (4.049 + 1.127) / 2.0
HALF_WIDTH = 1.1485
REAR_AXLE_TO_CENTER = HALF_LENGTH - 1.127
WHEEL_BASE = 3.089

N_POSES = 40  # proposal steps at 0.1 s (4 s)
DT = 0.1
N_FRAMES = 51  # observation frames: N_POSES + 1 + 1 s TTC horizon
TTC_SHIFTS = (0, 3, 6, 9)  # future_time_idcs of PDMScorer._calculate_ttc
POLY_TYPES = ["LANE", "LANE_CONNECTOR", "ROADBLOCK", "INTERSECTION", "CARPARK_AREA", "DRIVABLE_AREA"]
LANE_CODES = (0, 1)
DRIVABLE_CODES = (2, 3, 4, 5)
INTERSECTION_CODE = 3

# StateIndex
X, Y, H, VX, VY, AX, AY, SA, SR, AV, AA = range(11)

# LQR / bicycle parameters (BatchLQRTracker, BatchKinematicBicycleModel defaults)
TRACKING_HORIZON = 10
JERK_PENALTY = 1e-4
CURVATURE_RATE_PENALTY = 1e-2
INITIAL_CURVATURE_PENALTY = 1e-10
STOPPING_GAIN = 0.5
STOPPING_VELOCITY = 0.2
Q_LON, R_LON = 10.0, 1.0
Q_LAT = (1.0, 10.0, 0.0)
R_LAT = 1.0
MAX_STEERING_ANGLE = math.pi / 3
ACCEL_TIME_CONSTANT = 0.2
STEERING_TIME_CONSTANT = 0.05

# scorer thresholds (PDMScorerConfig, get_collision_type)
STOPPED_SPEED_TTC = 5e-03
STOPPED_SPEED_COLLISION = 5e-02
PROGRESS_DISTANCE_THRESHOLD = 5.0
AHEAD_RAD = math.radians(30)
BEHIND_RAD = math.radians(150)
WEIGHTS = (5.0, 5.0, 2.0)  # progress, ttc, comfort (driving direction weight 0)

# comfort bounds (pdm_comfort_metrics)
MAX_ABS_MAG_JERK = 8.37
MAX_ABS_LAT_ACCEL = 4.89
MAX_LON_ACCEL, MIN_LON_ACCEL = 2.40, -4.05
MAX_ABS_YAW_ACCEL = 1.93
MAX_ABS_LON_JERK = 4.13
MAX_ABS_YAW_RATE = 0.95


if HAS_TRITON:
    @triton.jit
    def _pip_crossings_kernel(px_ptr, py_ptr, off_ptr, len_ptr, vx_ptr, vy_ptr, out_ptr, n_pairs,
                              BLOCK_P: tl.constexpr, BLOCK_V: tl.constexpr):
        """ray-crossing count of each (point, polygon) pair over the polygon's edges"""
        pid = tl.program_id(0)
        offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
        m = offs < n_pairs
        px = tl.load(px_ptr + offs, mask=m, other=0.0)
        py = tl.load(py_ptr + offs, mask=m, other=0.0)
        off = tl.load(off_ptr + offs, mask=m, other=0)
        V = tl.load(len_ptr + offs, mask=m, other=0)
        count = tl.zeros([BLOCK_P], dtype=tl.int32)
        vmax = tl.max(V, axis=0)
        for j0 in range(0, vmax, BLOCK_V):
            j = j0 + tl.arange(0, BLOCK_V)
            jj = j[None, :]
            valid = jj < V[:, None]
            nxt = tl.where(jj + 1 < V[:, None], jj + 1, 0)
            i1 = off[:, None] + tl.where(valid, jj, 0)
            i2 = off[:, None] + nxt
            x1 = tl.load(vx_ptr + i1, mask=valid, other=0.0)
            y1 = tl.load(vy_ptr + i1, mask=valid, other=0.0)
            x2 = tl.load(vx_ptr + i2, mask=valid, other=0.0)
            y2 = tl.load(vy_ptr + i2, mask=valid, other=0.0)
            straddle = (y1 > py[:, None]) != (y2 > py[:, None])
            # the ray to +x crosses the edge iff the point is on the left of the edge oriented towards +y
            d = (x2 - x1) * (py[:, None] - y1) - (px[:, None] - x1) * (y2 - y1)
            cross = straddle & valid & tl.where(y2 > y1, d > 0, d < 0)
            count += tl.sum(cross.to(tl.int32), axis=1)
        tl.store(out_ptr + offs, count, mask=m)

    @triton.jit
    def _simulate_kernel(poses_ptr, ego_ptr, vel_ptr, curv_ptr, c_ptr, out_ptr, n_traj,
                         BLOCK_N: tl.constexpr):
        """One lane per trajectory: the 40 BatchLQRTracker.track_trajectory + BatchKinematicBicycleModel.propagate_state
        steps of _loop in registers. poses (N, 41, 3), ego (N, 11), velocity / curvature (N, 40) float64 ->
        out (N, 41, 11) float64; c_ptr: the float64 constants of _sim_consts (Python float kernel arguments and
        float literals are single precision in Triton)."""
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        m = n < n_traj
        DT = tl.load(c_ptr + 0)
        WB = tl.load(c_ptr + 1)
        C_ACC = tl.load(c_ptr + 2)
        STOP_GAIN = tl.load(c_ptr + 3)
        STOP_V = tl.load(c_ptr + 4)
        QLAT0 = tl.load(c_ptr + 5)
        QLAT1 = tl.load(c_ptr + 6)
        RLAT = tl.load(c_ptr + 7)
        MAX_SA = tl.load(c_ptr + 8)
        K_ACC = tl.load(c_ptr + 9)
        K_SA = tl.load(c_ptr + 10)
        PI = tl.load(c_ptr + 11)
        TWO_PI = tl.load(c_ptr + 12)
        e = ego_ptr + n * 11
        x = tl.load(e + 0, mask=m, other=0.0)
        y = tl.load(e + 1, mask=m, other=0.0)
        h = tl.load(e + 2, mask=m, other=0.0)
        vx = tl.load(e + 3, mask=m, other=0.0)
        vy = tl.load(e + 4, mask=m, other=0.0)
        ax = tl.load(e + 5, mask=m, other=0.0)
        ay = tl.load(e + 6, mask=m, other=0.0)
        sa = tl.load(e + 7, mask=m, other=0.0)
        sr = tl.load(e + 8, mask=m, other=0.0)
        av = tl.load(e + 9, mask=m, other=0.0)
        aa = tl.load(e + 10, mask=m, other=0.0)
        o = out_ptr + n * (41 * 11)
        tl.store(o + 0, x, mask=m)
        tl.store(o + 1, y, mask=m)
        tl.store(o + 2, h, mask=m)
        tl.store(o + 3, vx, mask=m)
        tl.store(o + 4, vy, mask=m)
        tl.store(o + 5, ax, mask=m)
        tl.store(o + 6, ay, mask=m)
        tl.store(o + 7, sa, mask=m)
        tl.store(o + 8, sr, mask=m)
        tl.store(o + 9, av, mask=m)
        tl.store(o + 10, aa, mask=m)
        for step in range(1, 41):
            k = step - 1  # tracker iteration: reference pose k, horizon k .. min(k + 10, 39)
            r = poses_ptr + n * (41 * 3) + k * 3
            rx = tl.load(r + 0, mask=m, other=0.0)
            ry = tl.load(r + 1, mask=m, other=0.0)
            rh = tl.load(r + 2, mask=m, other=0.0)
            x_err = x - rx
            y_err = y - ry
            lat_err = (-x_err) * tl.math.sin(rh) + y_err * tl.math.cos(rh)
            dh = h - rh
            h_err = _atan2(tl.math.sin(dh), tl.math.cos(dh))
            ref_idx = tl.minimum(k + 10, 39)
            v_ref = tl.load(vel_ptr + n * 40 + ref_idx, mask=m, other=0.0)
            v0 = vx
            stop = (v_ref <= STOP_V) & (v0 <= STOP_V)
            accel_stop = (-STOP_GAIN) * (v0 - v_ref)
            accel = C_ACC * (v0 - v_ref)
            adt = accel * DT
            # A = I, Bm = 0, g = 0, then 10 affine steps S = [[1, s01, 0], [0, 1, s12], [0, 0, 1]]
            a00 = x * 0.0 + 1.0
            a01 = x * 0.0
            a02 = x * 0.0
            a10 = x * 0.0
            a11 = x * 0.0 + 1.0
            a12 = x * 0.0
            a20 = x * 0.0
            a21 = x * 0.0
            a22 = x * 0.0 + 1.0
            b0 = x * 0.0
            b1 = x * 0.0
            b2 = x * 0.0
            g0 = x * 0.0
            g1 = x * 0.0
            g2 = x * 0.0
            for i in tl.static_range(10):
                vp = v0 + adt * i
                ci = tl.load(curv_ptr + n * 40 + tl.minimum(k + i, 39), mask=m, other=0.0)
                s01 = vp * DT
                s12 = vp * DT / WB
                aff1 = (-vp) * ci * DT
                a00 = a00 + s01 * a10
                a01 = a01 + s01 * a11
                a02 = a02 + s01 * a12
                a10 = a10 + s12 * a20
                a11 = a11 + s12 * a21
                a12 = a12 + s12 * a22
                b0 = b0 + s01 * b1
                b1 = b1 + s12 * b2
                b2 = b2 + DT
                g0 = g0 + s01 * g1
                g1 = g1 + s12 * g2 + aff1
            e0 = a00 * lat_err + a01 * h_err + a02 * sa + g0
            e1 = a10 * lat_err + a11 * h_err + a12 * sa + g1
            e2 = a20 * lat_err + a21 * h_err + a22 * sa + g2
            e1 = _atan2(tl.math.sin(e1), tl.math.cos(e1))
            e2 = _atan2(tl.math.sin(e2), tl.math.cos(e2))
            q0 = b0 * QLAT0
            q1 = b1 * QLAT1
            inv = -1.0 / (q0 * b0 + q1 * b1 + RLAT)
            steer_rate = inv * (q0 * e0 + q1 * e1)
            accel_cmd = tl.where(stop, accel_stop, accel)
            rate_cmd = tl.where(stop, steer_rate * 0.0, steer_rate)
            # propagate
            ideal_sa = DT * rate_cmd + sa
            upd_accel = K_ACC * (accel_cmd - ax) + ax
            upd_sa = K_SA * (ideal_sa - sa) + sa
            upd_rate = (upd_sa - sa) / DT
            x_dot = vx * tl.math.cos(h)
            y_dot = vx * tl.math.sin(h)
            h_dot = vx * _tan(sa) / WB
            nx = x + x_dot * DT
            ny = y + y_dot * DT
            hm = _fmod(h + h_dot * DT + PI, TWO_PI)  # torch.remainder: fmod, then the sign of the divisor
            hm = tl.where((hm != 0.0) & (hm < 0.0), hm + TWO_PI, hm)
            nh = hm - PI
            nvx = vx + upd_accel * DT
            nsa = tl.minimum(tl.maximum(sa + upd_rate * DT, -MAX_SA), MAX_SA)
            nav = nvx * _tan(nsa) / WB
            naa = (nav - av) / DT
            x = nx
            y = ny
            h = nh
            vx = nvx
            vy = vy * 0.0
            ax = upd_accel
            ay = ay * 0.0
            sa = nsa
            sr = upd_rate
            av = nav
            aa = naa
            o = out_ptr + n * (41 * 11) + step * 11
            tl.store(o + 0, x, mask=m)
            tl.store(o + 1, y, mask=m)
            tl.store(o + 2, h, mask=m)
            tl.store(o + 3, vx, mask=m)
            tl.store(o + 4, vy, mask=m)
            tl.store(o + 5, ax, mask=m)
            tl.store(o + 6, ay, mask=m)
            tl.store(o + 7, sa, mask=m)
            tl.store(o + 8, sr, mask=m)
            tl.store(o + 9, av, mask=m)
            tl.store(o + 10, aa, mask=m)

    @triton.jit
    def _project_kernel(px_ptr, py_ptr, ax_ptr, ay_ptr, bx_ptr, by_ptr, cum_ptr, slen_ptr, nseg_ptr, out_ptr, n_pts,
                        n_seg, BLOCK_M: tl.constexpr, BLOCK_L: tl.constexpr):
        """_project per point: the first nearest segment (strict < over increasing segment index) of sample
        program_id(0), then its length along the line. points (B, n_pts), segments a / b / cum / slen (B, n_seg) of
        which the sample's first nseg_ptr[b] are real (the padding repeats the last point: degenerate segments at
        the last point, never nearer than the last real segment, so skipping them is exact)."""
        b = tl.program_id(0)
        n_seg_b = tl.load(nseg_ptr + b)
        mo = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
        mm = mo < n_pts
        px = tl.load(px_ptr + b * n_pts + mo, mask=mm, other=0.0)
        py = tl.load(py_ptr + b * n_pts + mo, mask=mm, other=0.0)
        best = px * 0.0 + float("inf")
        best_i = tl.zeros([BLOCK_M], dtype=tl.int32)
        for j0 in range(0, n_seg_b, BLOCK_L):
            j = j0 + tl.arange(0, BLOCK_L)
            jm = j < n_seg_b
            ax = tl.load(ax_ptr + b * n_seg + j, mask=jm, other=0.0)
            ay = tl.load(ay_ptr + b * n_seg + j, mask=jm, other=0.0)
            bx = tl.load(bx_ptr + b * n_seg + j, mask=jm, other=0.0)
            by = tl.load(by_ptr + b * n_seg + j, mask=jm, other=0.0)
            ddx = bx - ax
            ddy = by - ay
            l2 = ddx * ddx + ddy * ddy
            degenerate = (ddx == 0.0) & (ddy == 0.0)
            PX = px[:, None]
            PY = py[:, None]
            AX = ax[None, :]
            AY = ay[None, :]
            DDX = ddx[None, :]
            DDY = ddy[None, :]
            L2 = l2[None, :]
            r = ((PX - AX) * DDX + (PY - AY) * DDY) / L2
            d_a = tl.math.sqrt((PX - AX) * (PX - AX) + (PY - AY) * (PY - AY))
            d_b = tl.math.sqrt((PX - bx[None, :]) * (PX - bx[None, :]) + (PY - by[None, :]) * (PY - by[None, :]))
            sd = ((AY - PY) * DDX - (AX - PX) * DDY) / L2
            dist = tl.where(degenerate[None, :] | (r <= 0.0), d_a, tl.where(r >= 1.0, d_b, tl.abs(sd) * tl.math.sqrt(L2)))
            dist = tl.where(jm[None, :], dist, float("inf"))
            bmin = tl.min(dist, axis=1)
            cand = tl.where(dist == bmin[:, None], j[None, :], 2147483647)
            bidx = tl.min(cand, axis=1)
            upd = bmin < best
            best = tl.where(upd, bmin, best)
            best_i = tl.where(upd, bidx, best_i)
        # the fraction along the chosen segment, as _project
        ax = tl.load(ax_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        ay = tl.load(ay_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        bx = tl.load(bx_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        by = tl.load(by_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        ddx = bx - ax
        ddy = by - ay
        l2 = ddx * ddx + ddy * ddy
        degenerate = (ddx == 0.0) & (ddy == 0.0)
        r = ((px - ax) * ddx + (py - ay) * ddy) / l2
        frac = tl.where(r != r, 1.0, tl.minimum(tl.maximum(r, 0.0), 1.0))
        frac = tl.where(degenerate, 1.0, frac)
        frac = tl.where((px == bx) & (py == by), 1.0, frac)
        frac = tl.where((px == ax) & (py == ay), 0.0, frac)
        cum = tl.load(cum_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        slen = tl.load(slen_ptr + b * n_seg + best_i, mask=mm, other=0.0)
        tl.store(out_ptr + b * n_pts + mo, cum + frac * slen, mask=mm)

    @triton.jit
    def _collision_candidates_kernel(ebb_ptr, obb_ptr, present_ptr, shift_ptr, cnt_ptr, out_ptr, n_prop, n_obj,
                                     n_steps, n_frames, cap, S: tl.constexpr, BLOCK_P: tl.constexpr,
                                     BLOCK_N: tl.constexpr):
        """(ego box at step t shifted by s) x (object box at frame t + shift[s]) pairs whose float32 bounding boxes
        overlap, appended as (b, p, t, s, n) rows at out_ptr (a counter at cnt_ptr; rows beyond cap are dropped and
        the caller retries). ebb (B, T, S, P, 4) and obb (B, F, N, 4) float32 [xmin, ymin, xmax, ymax];
        present (B, F, N) bool. One program per (b, t, s) and a (BLOCK_P x BLOCK_N) tile."""
        pid = tl.program_id(0)
        b = pid // (n_steps * S)
        ts = pid % (n_steps * S)
        t = ts // S
        sh = ts % S
        f = t + tl.load(shift_ptr + sh)
        p = tl.program_id(1) * BLOCK_P + tl.arange(0, BLOCK_P)
        n = tl.program_id(2) * BLOCK_N + tl.arange(0, BLOCK_N)
        pm = p < n_prop
        nm = n < n_obj
        e = ebb_ptr + ((b * n_steps + t) * S + sh) * n_prop * 4 + p * 4
        ex0 = tl.load(e + 0, mask=pm, other=0.0)
        ey0 = tl.load(e + 1, mask=pm, other=0.0)
        ex1 = tl.load(e + 2, mask=pm, other=0.0)
        ey1 = tl.load(e + 3, mask=pm, other=0.0)
        o = obb_ptr + (b * n_frames + f) * n_obj * 4 + n * 4
        ox0 = tl.load(o + 0, mask=nm, other=0.0)
        oy0 = tl.load(o + 1, mask=nm, other=0.0)
        ox1 = tl.load(o + 2, mask=nm, other=0.0)
        oy1 = tl.load(o + 3, mask=nm, other=0.0)
        pr = tl.load(present_ptr + (b * n_frames + f) * n_obj + n, mask=nm, other=0) != 0
        cand = (pm[:, None] & (nm & pr)[None, :] & (ex0[:, None] <= ox1[None, :]) & (ox0[None, :] <= ex1[:, None])
                & (ey0[:, None] <= oy1[None, :]) & (oy0[None, :] <= ey1[:, None]))
        if tl.sum(cand.to(tl.int32)) > 0:
            idx = tl.atomic_add(cnt_ptr + tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32), 1, mask=cand)
            ok = cand & (idx < cap)
            row = out_ptr + idx.to(tl.int64) * 5
            tl.store(row + 0, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32) + b, mask=ok)
            tl.store(row + 1, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32) + p[:, None], mask=ok)
            tl.store(row + 2, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32) + t, mask=ok)
            tl.store(row + 3, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32) + sh, mask=ok)
            tl.store(row + 4, tl.zeros([BLOCK_P, BLOCK_N], dtype=tl.int32) + n[None, :], mask=ok)





def score_cache_root(default: str) -> str:
    """NAVSIM_SCORE_CACHE overrides the default numeric metric cache location."""
    return os.environ.get("NAVSIM_SCORE_CACHE", default)


class ScoreCache:
    """The numeric metric cache (build_score_cache.py), memory-mapped; batches of samples as padded device tensors."""

    def __init__(self, root: str):
        self._pinned: Dict[str, torch.Tensor] = {}
        self.root = str(root)
        index = np.load(os.path.join(self.root, "index.npz"))
        self.tokens = [str(t) for t in index["tokens"]]
        self.logs = [str(l) for l in index["logs"]]
        self._row = {t: i for i, t in enumerate(self.tokens)}
        self.ego_state = index["ego_state"]
        self.pdm_progress = index["pdm_progress"]
        self.obj_off, self.poly_off, self.cl_off, self.scores_off = (
            index["obj_off"], index["poly_off"], index["cl_off"], index["scores_off"])
        mm = lambda name: np.load(os.path.join(self.root, name), mmap_mode="r")
        self.obj_center, self.obj_yaw, self.obj_mask = mm("obj_center.npy"), mm("obj_yaw.npy"), mm("obj_mask.npy")
        self.obj_dims, self.obj_heading, self.obj_flags = mm("obj_dims.npy"), mm("obj_heading.npy"), mm("obj_flags.npy")
        self.poly_ids, self.poly_route = mm("poly_ids.npy"), mm("poly_route.npy")
        self.centerline = mm("centerline.npy")
        self.scores_values = mm("scores_values.npy")
        # the global polygon table (small: deduplicated by map token), loaded once
        self.polygon_vertices = np.load(os.path.join(self.root, "polygon_vertices.npy"))
        self.polygon_off = np.load(os.path.join(self.root, "polygon_off.npy"))
        self.polygon_types = np.load(os.path.join(self.root, "polygon_types.npy"))

    def __contains__(self, token) -> bool:
        return token in self._row

    def __len__(self) -> int:
        return len(self.tokens)

    def scores_index(self, token: str) -> np.ndarray:
        i = self._row[token]
        return np.array(self.scores_values[self.scores_off[i]:self.scores_off[i + 1]])

    def batch(self, tokens: Sequence[str], device) -> Dict[str, torch.Tensor]:
        """Padded arrays of the samples (objects: N padded, present mask; polygons: ids -1 padded; centerline: the
        last point repeated), moved to device."""
        rows = np.array([self._row[t] for t in tokens])
        B = len(rows)
        n_obj = self.obj_off[rows + 1] - self.obj_off[rows]
        N = max(int(n_obj.max()), 1)
        pinned = torch.device(device).type == "cuda"
        staged = {}

        def new(name, shape, dtype, fill):
            """array of the batch; on CUDA a view of a pinned staging buffer (grown on demand) for an async copy"""
            if not pinned:
                return np.full(shape, fill, dtype=dtype)
            size = int(np.prod(shape))
            tdtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            buf = self._pinned.get(name)
            if buf is None or buf.numel() < size or buf.dtype != tdtype:
                buf = self._pinned[name] = torch.empty(int(size * 1.5) + 1, dtype=tdtype, pin_memory=True)
            t = buf[:size].view(*shape)
            staged[name] = t
            arr = t.numpy()
            arr[...] = fill
            return arr

        center = new("obj_center", (B, N, N_FRAMES, 2), np.float64, 0)
        yaw = new("obj_yaw", (B, N, N_FRAMES), np.float64, 0)
        mask = new("obj_mask", (B, N, N_FRAMES), bool, False)
        dims = new("obj_dims", (B, N, 2), np.float64, 1)
        heading = new("obj_heading", (B, N), np.float64, 0)
        flags = new("obj_flags", (B, N, 2), bool, False)
        n_poly = self.poly_off[rows + 1] - self.poly_off[rows]
        M = max(int(n_poly.max()), 1)
        poly_ids = new("poly_ids", (B, M), np.int64, -1)
        poly_route = new("poly_route", (B, M), bool, False)
        n_cl = self.cl_off[rows + 1] - self.cl_off[rows]
        L = int(n_cl.max())
        centerline = new("centerline", (B, L, 2), np.float64, 0)
        for i, r in enumerate(rows):
            s = slice(self.obj_off[r], self.obj_off[r + 1])
            n = n_obj[i]
            center[i, :n], yaw[i, :n], mask[i, :n] = self.obj_center[s], self.obj_yaw[s], self.obj_mask[s]
            dims[i, :n], heading[i, :n], flags[i, :n] = self.obj_dims[s], self.obj_heading[s], self.obj_flags[s]
            s = slice(self.poly_off[r], self.poly_off[r + 1])
            poly_ids[i, :n_poly[i]], poly_route[i, :n_poly[i]] = self.poly_ids[s], self.poly_route[s]
            s = slice(self.cl_off[r], self.cl_off[r + 1])
            centerline[i, :n_cl[i]] = self.centerline[s]
            centerline[i, n_cl[i]:] = centerline[i, n_cl[i] - 1]
        ego_state = new("ego_state", (B, 11), np.float64, 0)
        ego_state[...] = self.ego_state[rows]
        pdm_progress = new("pdm_progress", (B,), np.float64, 0)
        pdm_progress[...] = self.pdm_progress[rows]
        cl_len = new("cl_len", (B,), np.int32, 0)
        cl_len[...] = n_cl
        if not pinned:
            out = dict(ego_state=ego_state, pdm_progress=pdm_progress, cl_len=cl_len, obj_center=center, obj_yaw=yaw,
                       obj_mask=mask, obj_dims=dims, obj_heading=heading, obj_flags=flags, poly_ids=poly_ids,
                       poly_route=poly_route, centerline=centerline)
            res = {k: torch.from_numpy(np.ascontiguousarray(v)).to(device) for k, v in out.items()}
        else:  # async copies from the pinned buffers (12 pageable copies with their syncs otherwise)
            res = {k: t.to(device, non_blocking=True) for k, t in staged.items()}
        flags = res.pop("obj_flags")
        res["obj_agent"], res["obj_stopped"] = flags[..., 0], flags[..., 1]
        return res


def _savgol_matrix(n: int, window: int, polyorder: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """scipy.signal.savgol_filter (mode 'interp') along the last axis as a matrix: y_filtered = y @ M.T"""
    from scipy.signal import savgol_filter
    return savgol_filter(np.eye(n), min(window, n), polyorder, deriv=deriv, delta=delta, axis=0)


def _interp_matrix() -> np.ndarray:
    """fast_transform_trajectory's interp1d from the 9 poses at 0.5 s to the 41 at 0.1 s, as a (41, 9) matrix"""
    t_src = np.arange(0.0, 4.0 + 0.5, 0.5)
    t_tgt = np.arange(0.0, 4.0 + 0.1, 0.1)
    W = np.zeros((len(t_tgt), len(t_src)))
    k = np.clip(np.searchsorted(t_src, t_tgt, side="right") - 1, 0, len(t_src) - 2)
    w = (t_tgt - t_src[k]) / (t_src[k + 1] - t_src[k])
    W[np.arange(len(t_tgt)), k] = 1 - w
    W[np.arange(len(t_tgt)), k + 1] += w
    return W


class NavsimScoreGPU:
    def __init__(self, cache: ScoreCache, device, pip_elems: float = 3e7, cuda_graph: bool = True):
        """pip_elems caps the (pairs, vertices) float64 tensors of the eager point-in-polygon test processed at once;
        cuda_graph: replay the 40-step simulation (~2000 small kernels) from a CUDA graph per proposal count"""
        self.cache = cache
        self.device = torch.device(device)
        self._pip_elems = pip_elems
        self._cuda_graph = cuda_graph and self.device.type == "cuda"
        self._graphs = {}
        self._cand_cap = 1 << 20  # rows of the collision candidate buffer, grown on demand
        dev, f64 = self.device, torch.float64
        self.interp = torch.tensor(_interp_matrix(), dtype=f64, device=dev)  # (41, 9)
        T = N_POSES + 1
        sg = lambda *a, **k: torch.tensor(_savgol_matrix(T, *a, **k), dtype=f64, device=dev)
        self.sg_acc_full = sg(T, 2)  # _extract_ego_acceleration with window_length=n_time
        self.sg_acc_8 = sg(8, 2)  # its default window of 8 inside _extract_ego_jerk
        self.sg_deriv_full = sg(T, 2, deriv=1, delta=DT)  # _approximate_derivatives, window n_time
        self.sg_yaw_rate = sg(5, 2, deriv=1, delta=DT)  # _extract_ego_yaw_rate (default window 5)
        self.sg_yaw_acc = sg(5, 3, deriv=2, delta=DT)
        # global polygon table
        self.pv = torch.from_numpy(cache.polygon_vertices).to(dev)  # (sum V, 2)
        self.pvx, self.pvy = self.pv[:, 0].contiguous(), self.pv[:, 1].contiguous()
        self.poff = torch.from_numpy(cache.polygon_off).to(dev)  # (G + 1,)
        self.plen = self.poff[1:] - self.poff[:-1]
        self.ptype = torch.from_numpy(cache.polygon_types.astype(np.int64)).to(dev)
        G = len(self.plen)
        pid = torch.repeat_interleave(torch.arange(G, device=dev), self.plen)
        full = lambda v: torch.full((G,), v, dtype=f64, device=dev)
        self.pbbox = torch.stack([  # (G, 4) [xmin, ymin, xmax, ymax]
            full(float("inf")).scatter_reduce(0, pid, self.pv[:, 0], "amin"),
            full(float("inf")).scatter_reduce(0, pid, self.pv[:, 1], "amin"),
            full(-float("inf")).scatter_reduce(0, pid, self.pv[:, 0], "amax"),
            full(-float("inf")).scatter_reduce(0, pid, self.pv[:, 1], "amax")], dim=-1)
        self.max_vertices = int(np.diff(cache.polygon_off).max())
        # LQR constants
        self.I3 = torch.eye(3, dtype=f64, device=dev)
        self.q_lat = torch.diag(torch.tensor(Q_LAT, dtype=f64, device=dev))
        n = N_POSES  # displacements
        tri = np.triu(np.ones((n, n), dtype=bool), k=1)
        self.upper_mask = torch.from_numpy(np.repeat(tri, 2, axis=0)).to(dev)  # (2n, n)
        # _make_banded_difference_matrix as written: the second assignment overwrites the +1 band except its last
        # entry, so the "jerk" penalty is in effect a ridge on the accelerations (kept: the scores are defined by it)
        banded = np.zeros((n - 2, n - 1))
        banded[:, 1:] = np.eye(n - 2)
        banded[:, :-1] = -np.eye(n - 2)
        R = np.concatenate([np.zeros((n - 2, 1)), banded], axis=1)  # (n - 2, n)
        self.RtR = torch.tensor(R.T @ R, dtype=f64, device=dev)
        self.tri_low = torch.tril(torch.ones(n, n, dtype=f64, device=dev))
        Qc = CURVATURE_RATE_PENALTY * torch.eye(n, dtype=f64, device=dev)
        Qc[0, 0] = INITIAL_CURVATURE_PENALTY
        self.Qc = Qc
        # constants of _track (no host-to-device copies inside the CUDA graph capture)
        self.in_matrix = torch.tensor([0.0, 0.0, DT], dtype=f64, device=dev)[None, :, None]
        self.horizon_steps = torch.arange(TRACKING_HORIZON, dtype=f64, device=dev)
        # TTC constants (no host-to-device copies per call)
        self.ttc_shifts = torch.tensor(TTC_SHIFTS, device=dev)
        self.ttc_shift_dt = self.ttc_shifts.double() * DT
        self.ttc_frames = torch.arange(N_POSES + 1, device=dev)[:, None] + self.ttc_shifts[None]  # (T, S)
        # float64 constants of _simulate_kernel, with the reference's Python-side constant folding
        Bl = TRACKING_HORIZON * DT
        self._sim_consts = torch.tensor([
            DT, WHEEL_BASE, (-1.0 / (Bl * Q_LON * Bl + R_LON)) * Bl * Q_LON, STOPPING_GAIN, STOPPING_VELOCITY,
            Q_LAT[0], Q_LAT[1], R_LAT, MAX_STEERING_ANGLE, DT / (DT + ACCEL_TIME_CONSTANT),
            DT / (DT + STEERING_TIME_CONSTANT), math.pi, 2 * math.pi], dtype=f64, device=dev)

    # ------------------------------------------------------------------ trajectory transform + simulation
    @staticmethod
    def _unwrap(p: torch.Tensor) -> torch.Tensor:
        """np.unwrap along the last dim (discont = period / 2 = pi)"""
        pi = math.pi
        dd = p[..., 1:] - p[..., :-1]
        ddmod = torch.remainder(dd + pi, 2 * pi) - pi
        ddmod = torch.where((ddmod == -pi) & (dd > 0), torch.full_like(ddmod, pi), ddmod)
        corr = torch.where(dd.abs() < pi, torch.zeros_like(dd), ddmod - dd)
        return torch.cat([p[..., :1], p[..., 1:] + corr.cumsum(-1)], dim=-1)

    def _transform(self, proposals: torch.Tensor, ego_state: torch.Tensor) -> torch.Tensor:
        """fast_transform_trajectory: (B, P, 8, 3) ego-frame poses -> (B, P, 41, 3) global poses at 0.1 s"""
        rel = proposals.double()
        x0, y0, h0 = ego_state[:, X], ego_state[:, Y], ego_state[:, H]
        c, s = torch.cos(h0), torch.sin(h0)
        rx, ry = rel[..., 0], rel[..., 1]
        ax = rx * c[:, None, None] - ry * s[:, None, None] + x0[:, None, None]
        ay = rx * s[:, None, None] + ry * c[:, None, None] + y0[:, None, None]
        ah = rel[..., 2] + h0[:, None, None]
        B, P = rel.shape[:2]
        origin = ego_state[:, None, None, :3].expand(B, P, 1, 3)
        poses = torch.cat([origin, torch.stack([ax, ay, ah], dim=-1)], dim=2)  # (B, P, 9, 3)
        poses = torch.cat([poses[..., :2], self._unwrap(poses[..., 2])[..., None]], dim=-1)
        out = torch.einsum("tk,bpkc->bptc", self.interp, poses)
        h = torch.remainder(out[..., 2] + math.pi, 2 * math.pi) - math.pi
        return torch.cat([out[..., :2], h[..., None]], dim=-1)

    def _profiles(self, poses: torch.Tensor):
        """get_velocity_curvature_profiles_with_derivatives_from_poses: (N, 41, 3) -> velocity, curvature (N, 40)"""
        N, T, _ = poses.shape
        n = T - 1
        diff = poses[:, 1:] - poses[:, :-1]
        xy_disp = diff[..., :2]
        h_disp = torch.atan2(torch.sin(diff[..., 2]), torch.cos(diff[..., 2]))  # normalize_angle
        headings = poses[:, :-1, 2]
        y = xy_disp.reshape(N, -1)  # [dx0, dy0, dx1, dy1, ...]
        col = torch.stack([torch.cos(headings), torch.sin(headings)], dim=-1).reshape(N, -1)  # (N, 2n)
        A = (col[..., None] * DT ** 2).expand(N, 2 * n, n).clone()
        A[..., 0] = col * DT
        A = A.masked_fill(self.upper_mask[None], 0.0)
        At = A.transpose(1, 2)
        # the reference uses scipy's pinv; the regularized normal matrices are positive definite, so a solve gives the
        # same result (~1e-12) without the batched SVD (16 s for 1024 proposals on a 4090)
        M = At @ A + JERK_PENALTY * self.RtR
        x = torch.linalg.solve_ex(M, At @ y[..., None])[0][..., 0]  # no error check: no host sync
        v0, acc = x[:, 0], x[:, 1:]
        velocity = v0[:, None] + torch.cat([torch.zeros_like(v0[:, None]), (acc * DT).cumsum(-1)], dim=-1)  # (N, n)
        A2 = self.tri_low[None].expand(N, n, n).clone()
        A2[:, :, 0] = velocity * DT
        A2[:, 1:, 1:] = A2[:, 1:, 1:] * (velocity * DT ** 2)[:, 1:, None]
        A2t = A2.transpose(1, 2)
        x2 = torch.linalg.solve_ex(A2t @ A2 + self.Qc, A2t @ h_disp[..., None])[0][..., 0]
        c0, rate = x2[:, 0], x2[:, 1:]
        curvature = c0[:, None] + torch.cat([torch.zeros_like(c0[:, None]), (rate * DT).cumsum(-1)], dim=-1)
        return velocity, curvature

    def _track(self, k: int, state: torch.Tensor, ref_poses: torch.Tensor, velocity: torch.Tensor,
               curvature: torch.Tensor):
        """BatchLQRTracker.track_trajectory at iteration k: (N, 11) current states -> accel, steering rate (N,)"""
        ref = ref_poses[:, k]
        x_err, y_err = state[:, X] - ref[:, 0], state[:, Y] - ref[:, 1]
        href = ref[:, 2]
        lat_err = -x_err * torch.sin(href) + y_err * torch.cos(href)
        h_err = state[:, H] - href
        h_err = torch.atan2(torch.sin(h_err), torch.cos(h_err))
        v0 = state[:, VX]
        lat0 = torch.stack([lat_err, h_err, state[:, SA]], dim=-1)  # (N, 3)
        n_poses = velocity.shape[1]
        ref_idx = min(k + TRACKING_HORIZON, n_poses - 1)
        v_ref = velocity[:, ref_idx]
        ref_len = ref_idx - k
        curv = curvature[:, k:ref_idx]
        if ref_len < TRACKING_HORIZON:
            curv = torch.cat([curv, curvature[:, ref_idx, None].expand(-1, TRACKING_HORIZON - ref_len)], dim=1)
        stop = (v_ref <= STOPPING_VELOCITY) & (v0 <= STOPPING_VELOCITY)
        accel_stop = -STOPPING_GAIN * (v0 - v_ref)
        # longitudinal LQR: A = 1, B = horizon * dt, g = 0
        Bl = TRACKING_HORIZON * DT
        accel = (-1.0 / (Bl * Q_LON * Bl + R_LON)) * Bl * Q_LON * (v0 - v_ref)
        # lateral LQR along the velocity profile under that acceleration
        vprof = v0[:, None] + accel[:, None] * DT * self.horizon_steps  # (N, 10): profile[:, :horizon]
        N = state.shape[0]
        A = self.I3[None].expand(N, 3, 3)
        Bm = torch.zeros(N, 3, 1, dtype=state.dtype, device=state.device)
        g = torch.zeros(N, 3, dtype=state.dtype, device=state.device)
        in_matrix = self.in_matrix
        for i in range(TRACKING_HORIZON):
            S = self.I3[None].repeat(N, 1, 1)
            S[:, 0, 1] = vprof[:, i] * DT
            S[:, 1, 2] = vprof[:, i] * DT / WHEEL_BASE
            aff = torch.zeros(N, 3, dtype=state.dtype, device=state.device)
            aff[:, 1] = -vprof[:, i] * curv[:, i] * DT
            A = S @ A
            Bm = S @ Bm + in_matrix
            g = (S @ g[..., None])[..., 0] + aff
        err0 = (A @ lat0[..., None])[..., 0] + g
        ang = err0[:, 1:]
        err0 = torch.cat([err0[:, :1], torch.atan2(torch.sin(ang), torch.cos(ang))], dim=-1)
        BtQ = Bm.transpose(1, 2) @ self.q_lat  # (N, 1, 3)
        inv = -1.0 / ((BtQ @ Bm)[:, 0, 0] + R_LAT)
        steer_rate = inv * (BtQ @ err0[..., None])[:, 0, 0]
        return torch.where(stop, accel_stop, accel), torch.where(stop, torch.zeros_like(steer_rate), steer_rate)

    @staticmethod
    def _propagate(state: torch.Tensor, accel_cmd: torch.Tensor, steer_rate_cmd: torch.Tensor) -> torch.Tensor:
        """BatchKinematicBicycleModel.propagate_state over dt"""
        accel, sa = state[:, AX], state[:, SA]
        ideal_sa = DT * steer_rate_cmd + sa
        upd_accel = DT / (DT + ACCEL_TIME_CONSTANT) * (accel_cmd - accel) + accel
        upd_sa = DT / (DT + STEERING_TIME_CONSTANT) * (ideal_sa - sa) + sa
        upd_rate = (upd_sa - sa) / DT
        vx, h = state[:, VX], state[:, H]
        x_dot, y_dot = vx * torch.cos(h), vx * torch.sin(h)
        h_dot = vx * torch.tan(sa) / WHEEL_BASE
        out = state.clone()
        out[:, X] = state[:, X] + x_dot * DT
        out[:, Y] = state[:, Y] + y_dot * DT
        out[:, H] = torch.remainder(h + h_dot * DT + math.pi, 2 * math.pi) - math.pi  # principal_value
        out[:, VX] = vx + upd_accel * DT
        out[:, VY] = 0.0
        out[:, SA] = torch.clamp(sa + upd_rate * DT, -MAX_STEERING_ANGLE, MAX_STEERING_ANGLE)
        out[:, AV] = out[:, VX] * torch.tan(out[:, SA]) / WHEEL_BASE
        out[:, AX] = upd_accel
        out[:, AY] = 0.0
        out[:, AA] = (out[:, AV] - state[:, AV]) / DT
        out[:, SR] = upd_rate
        return out

    def _loop(self, poses, ego_state, velocity, curvature) -> torch.Tensor:
        """the 40 tracker + motion model steps: (N, 41, 11) simulated states"""
        states = [ego_state]
        for k in range(1, N_POSES + 1):
            accel, rate = self._track(k - 1, states[-1], poses, velocity, curvature)
            states.append(self._propagate(states[-1], accel, rate))
        return torch.stack(states, dim=1)

    def _simulate(self, poses: torch.Tensor, ego_state: torch.Tensor) -> torch.Tensor:
        """PDMSimulator.simulate_proposals: (N, 41, 3) reference poses, (N, 11) initial states -> (N, 41, 11).
        The step loop runs as one Triton kernel (_simulate_kernel); without Triton it replays from a CUDA graph per
        proposal count (~2000 small kernels); the profile fits (linear solves, not capturable) run eagerly before."""
        velocity, curvature = self._profiles(poses)
        if HAS_TRITON and poses.is_cuda:  # one kernel, one lane per trajectory (the graph replay: ~2000 kernels, 16 ms)
            N = poses.shape[0]
            out = torch.empty(N, N_POSES + 1, 11, dtype=poses.dtype, device=poses.device)
            BLOCK_N = 128
            _simulate_kernel[(triton.cdiv(N, BLOCK_N),)](
                poses.contiguous(), ego_state.contiguous(), velocity.contiguous(), curvature.contiguous(),
                self._sim_consts, out, N, BLOCK_N=BLOCK_N, num_warps=4)
            return out
        if not self._cuda_graph:
            return self._loop(poses, ego_state, velocity, curvature)
        key = poses.shape[0]
        if key not in self._graphs:
            static = [poses.clone(), ego_state.clone(), velocity.clone(), curvature.clone()]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):  # warmup on a side stream, as the CUDA graphs docs
                    self._loop(*static)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                static_out = self._loop(*static)
            self._graphs[key] = (graph, static, static_out)
        graph, static, static_out = self._graphs[key]
        for dst, src in zip(static, (poses, ego_state, velocity, curvature)):
            dst.copy_(src)
        graph.replay()
        return static_out.clone()

    # ------------------------------------------------------------------ geometry helpers
    @staticmethod
    def _corners(center_x, center_y, heading, half_length, half_width) -> torch.Tensor:
        """OrientedBox.all_corners / state_array_to_coords_array: (...) -> (..., 4, 2) [FL, RL, RR, FR]"""
        c, s = torch.cos(heading), torch.sin(heading)
        lon = torch.stack([half_length, -half_length, -half_length, half_length], dim=-1)
        lat = torch.stack([half_width, half_width, -half_width, -half_width], dim=-1)
        # translate_lon_and_lat: lat * cos(h + pi/2) + lon * cos(h) = -lat * sin(h) + lon * cos(h)
        hp = heading + math.pi / 2
        cx = center_x[..., None] + lat * torch.cos(hp)[..., None] + lon * c[..., None]
        cy = center_y[..., None] + lat * torch.sin(hp)[..., None] + lon * s[..., None]
        return torch.stack([cx, cy], dim=-1)

    def _points_in_polygons(self, pts: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """pts (B, Q, 2), ids (B, M) polygon ids (-1 padding) -> (B, Q, M) bool: point strictly inside (ray crossing;
        boundary points are undefined, as shapely.vectorized.contains differs only on the boundary)."""
        B, Q, _ = pts.shape
        M = ids.shape[1]
        b, q, m, inside = self._pip_pairs(pts, ids)
        out = torch.zeros(B, Q, M, dtype=torch.bool, device=pts.device)
        out[b, q, m] = inside
        return out

    def _pip_pairs(self, pts: torch.Tensor, ids: torch.Tensor):
        """_points_in_polygons as a pair list: the (b, q, m) of the bounding-box candidates and their inside flag"""
        B, Q, _ = pts.shape
        M = ids.shape[1]
        dev = pts.device
        valid = ids >= 0
        g = ids.clamp(min=0)
        bb = self.pbbox[g]  # (B, M, 4)
        px, py = pts[..., 0, None], pts[..., 1, None]
        cand = valid[:, None] & (px >= bb[:, None, :, 0]) & (px <= bb[:, None, :, 2]) & (py >= bb[:, None, :, 1]) \
            & (py <= bb[:, None, :, 3])
        b, q, m = cand.nonzero(as_tuple=True)
        gg = g[b, m]
        V, off = self.plen[gg], self.poff[gg]
        qx, qy = pts[b, q, 0], pts[b, q, 1]
        if HAS_TRITON:
            order = torch.argsort(gg)  # blocks of pairs of the same polygon: shared vertex loads, same lengths
            n = len(order)
            count = torch.empty(n, dtype=torch.int32, device=dev)
            if n:
                BLOCK_P = 64
                _pip_crossings_kernel[((n + BLOCK_P - 1) // BLOCK_P,)](
                    qx[order].contiguous(), qy[order].contiguous(), off[order].contiguous(), V[order].contiguous(),
                    self.pvx, self.pvy, count, n, BLOCK_P=BLOCK_P, BLOCK_V=32)
            inside = torch.empty(n, dtype=torch.bool, device=dev)
            inside[order] = (count % 2) == 1
            return b, q, m, inside
        inside = torch.zeros(len(b), dtype=torch.bool, device=dev)
        bounds = [0, 32, 64, 128, 256, 512, 1024, 2048, 4096, 1 << 30]
        bucket = torch.bucketize(V, torch.tensor(bounds[1:-1], device=dev), right=False)  # V <= bounds[i + 1]
        counts = torch.bincount(bucket, minlength=len(bounds) - 1).tolist()
        order = torch.argsort(bucket, stable=True)
        pos = 0
        for i, cnt in enumerate(counts):
            if cnt == 0:
                continue
            Vk = min(bounds[i + 1], self.max_vertices)
            sel_all = order[pos:pos + cnt]
            pos += cnt
            chunk = max(1, int(self._pip_elems // Vk))
            j = torch.arange(Vk, device=dev)
            for c0 in range(0, cnt, chunk):
                sel = sel_all[c0:c0 + chunk]
                Vs, offs = V[sel][:, None], off[sel][:, None]
                jj = torch.minimum(j[None], Vs - 1)
                nxt = torch.where(j[None] + 1 < Vs, j[None] + 1, torch.where(j[None] < Vs, torch.zeros_like(jj), jj))
                v1 = self.pv[offs + jj]  # (n, Vk, 2); padded edges are degenerate (no crossing)
                v2 = self.pv[offs + nxt]
                x0, y0 = qx[sel][:, None], qy[sel][:, None]
                x1, y1, x2, y2 = v1[..., 0], v1[..., 1], v2[..., 0], v2[..., 1]
                cross = (y1 > y0) != (y2 > y0)
                d = (x2 - x1) * (y0 - y1) - (x0 - x1) * (y2 - y1)  # as the kernel: orientation, no division
                cross = cross & torch.where(y2 > y1, d > 0, d < 0)
                inside[sel] = (cross.sum(-1) % 2) == 1
        return b, q, m, inside

    def _collision_candidates(self, ego_s, box, present, frames):
        """(b, p, t, s, n) of the ego-shifted / object box pairs whose bounding boxes overlap. ego_s (B, P, T, S, 4, 2),
        box (B, N, F, 4, 2), present (B, N, F), frames (T, S) frame of each (step, shift)."""
        B, P, T, S = ego_s.shape[:4]
        N, F = box.shape[1:3]
        dev = ego_s.device
        if not (HAS_TRITON and ego_s.is_cuda):  # the dense (B, P, T, S, N) test
            box_f, present_f = box[:, :, frames], present[:, :, frames]
            e_min, e_max = ego_s.amin(-2), ego_s.amax(-2)  # (B, P, T, S, 2)
            b_min, b_max = box_f.amin(-2), box_f.amax(-2)  # (B, N, T, S, 2)
            b_min, b_max = b_min.permute(0, 2, 3, 1, 4), b_max.permute(0, 2, 3, 1, 4)  # (B, T, S, N, 2)
            cand = present_f.permute(0, 2, 3, 1)[:, None]
            for c in (0, 1):
                cand = cand & (e_min[..., None, c] <= b_max[:, None, ..., c]) & (b_min[:, None, ..., c] <= e_max[..., None, c])
            return cand.nonzero(as_tuple=True)
        # float32 boxes with a 1 mm outward margin: a superset of the float64 overlaps (the exact test follows)
        eps = 1e-3
        ebb = torch.cat([ego_s.amin(-2) - eps, ego_s.amax(-2) + eps], -1).float().permute(0, 2, 3, 1, 4).contiguous()
        obb = torch.cat([box.amin(-2) - eps, box.amax(-2) + eps], -1).float().permute(0, 2, 1, 3).contiguous()
        pres = present.permute(0, 2, 1).contiguous()  # (B, F, N)
        cap = max(int(self._cand_cap), 1 << 16)
        while True:
            cnt = torch.zeros(1, dtype=torch.int32, device=dev)
            out = torch.empty(cap, 5, dtype=torch.int32, device=dev)
            BP, BN = 64, 64
            _collision_candidates_kernel[(B * T * S, triton.cdiv(P, BP), triton.cdiv(N, BN))](
                ebb, obb, pres, self.ttc_shifts, cnt, out, P, N, T, F, cap, S=S, BLOCK_P=BP, BLOCK_N=BN)
            n = int(cnt.item())
            if n <= cap:
                break
            cap = 2 * n
        self._cand_cap = max(self._cand_cap, 2 * n)
        rows = out[:n].long()
        return rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]

    @staticmethod
    def _sat(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """a (n, Ka, 2), b (n, Kb, 2) convex polygons (a segment for Ka = 2) -> (n,) bool intersecting (touching
        included): no separating axis among the edge normals of both"""
        def normals(p):
            e = p.roll(-1, dims=-2) - p  # (n, K, 2) edge k = corner k+1 - corner k (a segment: both directions)
            return torch.stack([-e[..., 1], e[..., 0]], dim=-1)
        axes = torch.cat([normals(a), normals(b)], dim=1)  # (n, Ka + Kb, 2)
        # projections as elementwise products, not an einsum: a batched float64 GEMM of (A, 2) x (2, K) matrices is
        # cuBLAS's slowest case on a consumer GPU (1/64 fp64 rate), 2/3 of the scorer's time at P = 64
        ax, ay = axes[..., 0, None], axes[..., 1, None]  # (n, A, 1)
        pa = ax * a[:, None, :, 0] + ay * a[:, None, :, 1]  # (n, A, Ka)
        pb = ax * b[:, None, :, 0] + ay * b[:, None, :, 1]
        sep = (pa.amax(-1) < pb.amin(-1)) | (pb.amax(-1) < pa.amin(-1))
        return ~sep.any(-1)

    @staticmethod
    def _project(points: torch.Tensor, line: torch.Tensor) -> torch.Tensor:
        """GEOS LineString.project: points (B, M, 2), line (B, L, 2) -> (B, M) length along the line of the nearest
        point (the first nearest segment on ties, fraction clamped to [0, 1])"""
        a, b = line[:, :-1], line[:, 1:]
        dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
        len2 = dx * dx + dy * dy
        seg_len = torch.sqrt(len2)
        cum = torch.cat([torch.zeros_like(seg_len[:, :1]), seg_len.cumsum(-1)[:, :-1]], dim=-1)  # length before segment
        px, py = points[..., 0, None], points[..., 1, None]
        ax, ay, bx, by = a[:, None, :, 0], a[:, None, :, 1], b[:, None, :, 0], b[:, None, :, 1]
        ddx, ddy, l2 = dx[:, None], dy[:, None], len2[:, None]
        degenerate = (ddx == 0) & (ddy == 0)
        r = ((px - ax) * ddx + (py - ay) * ddy) / l2
        d_a = torch.sqrt((px - ax) * (px - ax) + (py - ay) * (py - ay))
        d_b = torch.sqrt((px - bx) * (px - bx) + (py - by) * (py - by))
        s = ((ay - py) * ddx - (ax - px) * ddy) / l2
        dist = torch.where(degenerate | (r <= 0), d_a, torch.where(r >= 1, d_b, s.abs() * torch.sqrt(l2)))
        frac = torch.where(torch.isnan(r), torch.ones_like(r), r.clamp(0, 1))
        frac = torch.where(degenerate, torch.ones_like(r), frac)
        frac = torch.where((px == bx) & (py == by), torch.ones_like(r), frac)
        frac = torch.where((px == ax) & (py == ay), torch.zeros_like(r), frac)
        i = torch.argmin(dist, dim=-1, keepdim=True)
        Mn = points.shape[1]
        fr = torch.gather(frac, -1, i)[..., 0]
        return (torch.gather(cum[:, None].expand(-1, Mn, -1), -1, i)[..., 0]
                + fr * torch.gather(seg_len[:, None].expand(-1, Mn, -1), -1, i)[..., 0])

    def _project_any(self, points: torch.Tensor, line: torch.Tensor, n_points: torch.Tensor = None) -> torch.Tensor:
        """_project; with Triton one kernel instead of the (B, M, L) float64 intermediates. n_points (B,) int32: the
        real points of each line (the rest is padding)."""
        if not (HAS_TRITON and points.is_cuda):
            return self._project(points, line)
        B, Mn, _ = points.shape
        a, b = line[:, :-1], line[:, 1:]
        dx, dy = b[..., 0] - a[..., 0], b[..., 1] - a[..., 1]
        seg_len = torch.sqrt(dx * dx + dy * dy)
        cum = torch.cat([torch.zeros_like(seg_len[:, :1]), seg_len.cumsum(-1)[:, :-1]], dim=-1)
        out = torch.empty(B, Mn, dtype=points.dtype, device=points.device)
        c = lambda x: x.contiguous()
        BLOCK_M = 32
        n_seg = a.shape[1]
        nseg = torch.full((B,), n_seg, dtype=torch.int32, device=points.device) if n_points is None \
            else (n_points - 1).clamp(min=1, max=n_seg).to(torch.int32)
        _project_kernel[(B, triton.cdiv(Mn, BLOCK_M))](
            c(points[..., 0]), c(points[..., 1]), c(a[..., 0]), c(a[..., 1]), c(b[..., 0]), c(b[..., 1]), c(cum),
            c(seg_len), nseg, out, Mn, n_seg, BLOCK_M=BLOCK_M, BLOCK_L=64, num_warps=4)
        return out

    @staticmethod
    def _relative_angle(ego_xy, ego_h, target_xy) -> torch.Tensor:
        """nuplan get_agent_relative_angle: arccos of the ego direction and the unit vector to the target (nan when the
        target is at the ego position or the dot product rounds beyond 1: no 'ahead' and no 'behind', as numpy)"""
        v = target_xy - ego_xy
        v = v / torch.linalg.norm(v, dim=-1, keepdim=True)
        return torch.acos(torch.cos(ego_h) * v[..., 0] + torch.sin(ego_h) * v[..., 1])

    # ------------------------------------------------------------------ the scorer
    @torch.no_grad()
    def __call__(self, proposals: torch.Tensor, tokens: Sequence[str], batch: Optional[Dict] = None):
        """
        proposals (B, P, 8, 3) ego-frame poses (x, y, heading) at 0.5 s; tokens: the samples
        -> scores (B, P, 6) float64 [no at-fault collision, drivable area, progress, TTC, comfort, final],
           key_agent_corners (B, P, 40, 2, 4, 2) float64 (ego frame), key_agent_labels (B, P, 40, 2) bool,
           ego_areas (B, P, 40, 2) bool [non-drivable, oncoming traffic] at steps 1..40
        """
        d = batch if batch is not None else self.cache.batch(tokens, self.device)
        dev = self.device
        B, P = proposals.shape[:2]
        T = N_POSES + 1
        ego0 = d["ego_state"]  # (B, 11)
        poses = self._transform(proposals.to(dev), ego0).reshape(B * P, T, 3)
        states = self._simulate(poses, ego0[:, None].expand(B, P, 11).reshape(B * P, 11)).reshape(B, P, T, 11)

        # ego geometry: corners + centre (state_array_to_coords_array), rear axle for the intersection test
        h = states[..., H]
        cx = states[..., X] + REAR_AXLE_TO_CENTER * torch.cos(h)
        cy = states[..., Y] + REAR_AXLE_TO_CENTER * torch.sin(h)
        hl = torch.full_like(h, HALF_LENGTH)
        hw = torch.full_like(h, HALF_WIDTH)
        ego_corners = self._corners(cx, cy, h, hl, hw)  # (B, P, T, 4, 2)
        center = torch.stack([cx, cy], dim=-1)
        rear_axle = states[..., :2]
        speed = torch.hypot(states[..., VX], states[..., VY])  # (B, P, T)

        # ego areas (PDMScorer._calculate_ego_area) + rear axle in an intersection (TTC)
        pts = torch.cat([ego_corners, center[..., None, :], rear_axle[..., None, :]], dim=-2)  # (B, P, T, 6, 2)
        M = d["poly_ids"].shape[1]
        ptype = self.ptype[d["poly_ids"].clamp(min=0)]  # (B, M)
        valid = d["poly_ids"] >= 0
        is_lane = valid & ((ptype == LANE_CODES[0]) | (ptype == LANE_CODES[1]))
        is_drivable = valid & sum((ptype == c) for c in DRIVABLE_CODES).bool()
        on_route = is_lane & d["poly_route"]
        is_intersection = valid & (ptype == INTERSECTION_CODE)
        # the containing (point, polygon) pairs, aggregated by scatter (the dense (B, P, T, 6, M) bool is ~140 MB)
        pb, pq, pm, pin = self._pip_pairs(pts.reshape(B, -1, 2), d["poly_ids"])
        pc = pq % 6
        pt = (pq // 6) % T
        pp = pq // (6 * T)
        corner = pc < 4
        u8 = lambda cond: (pin & cond).to(torch.uint8)  # weights: accumulate, no compaction (nonzero = host sync)
        acc = lambda shape, idx, w: torch.zeros(*shape, dtype=torch.uint8, device=dev).index_put_(idx, w, accumulate=True)
        corners_per_lane = acc((B, P, T, M), (pb, pp, pt, pm), u8(corner & is_lane[pb, pm]))
        multiple = ((corners_per_lane > 0).sum(-1) > 1) & (corners_per_lane != 4).all(-1)
        corner_drivable = acc((B, P, T, 4), (pb, pp, pt, pc.clamp(max=3)), u8(corner & is_drivable[pb, pm])) > 0
        nondrivable = corner_drivable.sum(-1) < 4
        oncoming = acc((B, P, T), (pb, pp, pt), u8((pc == 4) & on_route[pb, pm])) == 0
        in_intersection = acc((B, P, T), (pb, pp, pt), u8((pc == 5) & is_intersection[pb, pm])) > 0
        ego_areas = torch.stack([nondrivable[:, :, 1:], oncoming[:, :, 1:]], dim=-1)
        lateral_ok = multiple | nondrivable  # (B, P, T)

        # object boxes per frame
        N = d["obj_center"].shape[1]
        oc = d["obj_center"]  # (B, N, F, 2)
        box = self._corners(oc[..., 0], oc[..., 1], d["obj_yaw"], d["obj_dims"][..., None, 0] / 2,
                            d["obj_dims"][..., None, 1] / 2)  # (B, N, F, 4, 2)
        present = d["obj_mask"]  # (B, N, F)
        # ego polygons shifted for TTC: + speed along the heading * delta_t, queried at frame t + shift
        dxy = torch.stack([torch.cos(h) * speed, torch.sin(h) * speed], dim=-1)  # (B, P, T, 2)
        shifts = self.ttc_shift_dt
        ego_s = ego_corners[:, :, :, None] + (dxy[:, :, :, None] * shifts[:, None])[..., None, :]  # (B, P, T, S, 4, 2)
        S = len(TTC_SHIFTS)
        frames = self.ttc_frames  # (T, S)
        box_f = box[:, :, frames]  # (B, N, T, S, 4, 2)
        present_f = present[:, :, frames]  # (B, N, T, S)
        # candidates by bounding box, then the exact test on the pairs
        ib, ip, it, is_, in_ = self._collision_candidates(ego_s, box, present, frames)
        hit = self._sat(ego_s[ib, ip, it, is_], box_f[ib, in_, it, is_])
        ok = speed >= STOPPED_SPEED_TTC  # TTC events while stopped are skipped without consuming the object
        lin = (ib * P + ip) * N + in_
        first = lambda key, none: (torch.full((B * P * N,), none, dtype=torch.long, device=dev)
                                   .scatter_reduce_(0, lin, torch.where(hit, key, none), "amin").reshape(B, P, N))
        col_first = first(torch.where(is_ == 0, it, T), T)  # first intersecting step per object (T: none)
        ttc_first = first(torch.where(ok[ib, ip, it], it * S + is_, T * S), T * S)  # events ordered (step, shift)

        def gather_t(x, idx):  # x (B, P, T, ...) at idx (B, P, N) -> (B, P, N, ...)
            flat = x.reshape(B, P, T, -1)
            out = torch.gather(flat, 2, idx[..., None].expand(B, P, N, flat.shape[-1]))
            return out.reshape(B, P, N, *x.shape[3:])

        bidx_n = torch.arange(B, device=dev)[:, None, None].expand(B, P, N)
        nidx_n = torch.arange(N, device=dev)[None, None].expand(B, P, N)

        def gather_frame(x, idx):  # x (B, N, F, ...) at frame idx (B, P, N) -> (B, P, N, ...)
            return x[bidx_n, nidx_n, idx]

        # --- no at-fault collision (PDMScorer._calculate_no_at_fault_collision): each object's first intersecting step
        any_col = col_first < T  # (B, P, N)
        t1 = torch.where(any_col, col_first, 0)
        sp1 = gather_t(speed, t1)
        pose1 = gather_t(states[..., :3], t1)  # (B, P, N, 3)
        ctr1 = gather_frame(oc, t1)  # (B, P, N, 2) box centroid at the collision step
        angle = self._relative_angle(pose1[..., :2], pose1[..., 2], ctr1)
        behind = angle > BEHIND_RAD
        # the front segment (FL - FR) at the collision step against the box: only where there is a collision
        cb, cp, cn = any_col.nonzero(as_tuple=True)
        ct = t1[cb, cp, cn]
        front = ego_corners[cb, cp, ct][:, [0, 3]]  # (n, 2, 2)
        front_hit = torch.zeros(B, P, N, dtype=torch.bool, device=dev)
        front_hit[cb, cp, cn] = self._sat(front, box[cb, cn, ct])
        lat1 = gather_t(lateral_ok, t1)
        stopped_obj = d["obj_stopped"][:, None]
        at_fault = any_col & ~(sp1 <= STOPPED_SPEED_COLLISION) & (stopped_obj | (~behind & (front_hit | lat1)))
        obj_score = torch.where(d["obj_agent"][:, None], 0.0, 0.5).double().expand(B, P, N)
        collision = torch.where(at_fault, obj_score, torch.ones_like(obj_score)).amin(-1)  # (B, P)
        inf = torch.full_like(t1, T, dtype=torch.long)
        col_time = torch.where(at_fault, t1, inf).amin(-1)  # (B, P): T when none
        col_key = torch.where(at_fault, t1 * N + torch.arange(N, device=dev), T * N).amin(-1)  # first (step, object)
        col_obj = col_key % N

        # --- TTC (PDMScorer._calculate_ttc): events ordered (step, shift); an object's first event decides
        any_ttc = ttc_first < T * S
        e1 = torch.where(any_ttc, ttc_first, 0)
        t1, s1 = e1 // S, e1 % S
        f1 = t1 + self.ttc_shifts[s1]
        pose1 = gather_t(states[..., :3], t1)
        ctr1 = gather_frame(oc, f1)
        angle = self._relative_angle(pose1[..., :2], pose1[..., 2], ctr1)
        area1 = gather_t(lateral_ok | in_intersection, t1)
        qualifies = any_ttc & ((angle < AHEAD_RAD) | (area1 & ~(angle > BEHIND_RAD)))
        ttc = (~qualifies.any(-1)).double()
        ttc_time = torch.where(qualifies, t1, inf).amin(-1)
        ttc_key = torch.where(qualifies, e1 * N + torch.arange(N, device=dev), T * S * N).amin(-1)
        ttc_obj = ttc_key % N

        # --- drivable area compliance
        dac = (~nondrivable.any(-1)).double()

        # --- progress along the centerline (start and end centre points), normalized with pdm_progress
        ends = torch.stack([center[:, :, 0], center[:, :, -1]], dim=2).reshape(B, 2 * P, 2)
        proj = self._project_any(ends, d["centerline"], d.get("cl_len")).reshape(B, P, 2)
        progress_raw = (proj[..., 1] - proj[..., 0]).clamp(min=0)
        multi = collision * dac
        raw = progress_raw * multi
        max_raw = torch.maximum(raw, d["pdm_progress"][:, None])
        fast = max_raw > PROGRESS_DISTANCE_THRESHOLD
        progress = torch.where(fast, raw / max_raw, torch.ones_like(raw))
        progress = torch.where(~fast & (multi == 0), torch.zeros_like(raw), progress)

        # --- comfort (ego_is_comfortable)
        comfort = self._comfort(states.reshape(B * P, T, 11)).reshape(B, P)

        weighted = (WEIGHTS[0] * progress + WEIGHTS[1] * ttc + WEIGHTS[2] * comfort) / sum(WEIGHTS)
        final = multi * weighted
        scores = torch.stack([collision, dac, progress, ttc, comfort, final], dim=-1)

        # --- key agents: the first at-fault / TTC object's box at steps 1..time, in the ego frame
        key_corners, key_labels = [], []
        for obj, time in ((col_obj, col_time), (ttc_obj, ttc_time)):
            steps = torch.arange(1, T, device=dev)
            bidx = torch.arange(B, device=dev)[:, None, None]
            kb = box[bidx, obj[..., None], steps[None, None]]  # (B, P, 40, 4, 2)
            km = present[bidx, obj[..., None], steps[None, None]]  # (B, P, 40)
            keep = km & (steps[None, None] <= time[..., None]) & (time[..., None] < T)
            key_corners.append(kb * keep[..., None, None])
            key_labels.append(keep)
        kc = torch.stack(key_corners, dim=3)  # (B, P, 40, 2, 4, 2) global
        kl = torch.stack(key_labels, dim=3)
        x0, y0, h0 = ego0[:, X], ego0[:, Y], ego0[:, H]
        c, s = torch.cos(h0), torch.sin(h0)
        # the reference shifts and rotates its whole array, the zero (unlabelled) entries included
        rx = kc[..., 0] - x0[:, None, None, None, None]
        ry = kc[..., 1] - y0[:, None, None, None, None]
        kc = torch.stack([rx * c[:, None, None, None, None] + ry * s[:, None, None, None, None],
                          -rx * s[:, None, None, None, None] + ry * c[:, None, None, None, None]], dim=-1)
        return scores, kc, kl, ego_areas

    def _comfort(self, states: torch.Tensor) -> torch.Tensor:
        """ego_is_comfortable: (N, 41, 11) -> (N,) float64 1.0 when all six metrics are within bounds"""
        r8 = lambda x: torch.round(x * 1e8) / 1e8
        sg = lambda M, x: x @ M.T
        ax, ay = states[..., AX], states[..., AY]
        lon_acc = r8(sg(self.sg_acc_full, ax))
        lat_acc = r8(sg(self.sg_acc_full, ay))
        jerk = r8(sg(self.sg_deriv_full, r8(sg(self.sg_acc_8, torch.hypot(ax, ay)))))
        lon_jerk = r8(sg(self.sg_deriv_full, r8(sg(self.sg_acc_8, ax))))
        hd = states[..., H]
        adj = torch.cat([torch.zeros_like(hd[:, :1]), torch.round((hd[:, 1:] - hd[:, :-1]) / (2 * math.pi)).cumsum(-1)],
                        dim=-1)
        unwrapped = hd - 2 * math.pi * adj
        yaw_acc = r8(sg(self.sg_yaw_acc, unwrapped))
        yaw_rate = r8(sg(self.sg_yaw_rate, unwrapped))
        within = lambda x, lo, hi: ((x > lo) & (x < hi)).all(-1)
        ok = within(lon_acc, MIN_LON_ACCEL, MAX_LON_ACCEL) & within(lat_acc, -MAX_ABS_LAT_ACCEL, MAX_ABS_LAT_ACCEL) \
            & within(jerk, -MAX_ABS_MAG_JERK, MAX_ABS_MAG_JERK) & within(lon_jerk, -MAX_ABS_LON_JERK, MAX_ABS_LON_JERK) \
            & within(yaw_acc, -MAX_ABS_YAW_ACCEL, MAX_ABS_YAW_ACCEL) & within(yaw_rate, -MAX_ABS_YAW_RATE, MAX_ABS_YAW_RATE)
        return ok.double()
