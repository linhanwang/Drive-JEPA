"""
PDMSimulator.simulate_proposals of one frame's proposals on the GPU, for the momentum-aware selection
(DriveJEPAModel.calibrate_score): fast_transform_trajectory + the LQR tracker / kinematic bicycle simulation, in float64.
Port of the simulation part of navsim_v1's score_module/navsim_score_gpu.py (verified there against the CPU path; the
simulation_v2 code and fast_transform_trajectory are identical in both checkouts): the profile fits as linear solves,
where the reference uses scipy's pinv (same result to ~1e-12), and the 40 tracker + motion model steps as one Triton
kernel. Pacifica vehicle parameters (the metric caches' ego states all carry them).
"""
import math
import os

import numpy as np
import torch

try:  # NAVSIM_SCORE_TRITON=0: no GPU simulation, calibrate_score keeps the CPU simulator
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

WHEEL_BASE = 3.089  # pacifica
N_POSES = 40  # proposal steps at 0.1 s (4 s)
DT = 0.1

# StateIndex
X, Y, H = range(3)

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


if HAS_TRITON:
    @triton.jit
    def _simulate_kernel(poses_ptr, ego_ptr, vel_ptr, curv_ptr, c_ptr, out_ptr, n_traj,
                         BLOCK_N: tl.constexpr):
        """One lane per trajectory: the 40 BatchLQRTracker.track_trajectory + BatchKinematicBicycleModel.propagate_state
        steps of PDMSimulator.simulate_proposals in registers. poses (N, 41, 3), ego (N, 11), velocity / curvature (N, 40) float64 ->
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


class GPUProposalSimulator:
    def __init__(self, device):
        dev, f64 = torch.device(device), torch.float64
        self.interp = torch.tensor(_interp_matrix(), dtype=f64, device=dev)  # (41, 9)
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
        # float64 constants of _simulate_kernel, with the reference's Python-side constant folding
        Bl = TRACKING_HORIZON * DT
        self._sim_consts = torch.tensor([
            DT, WHEEL_BASE, (-1.0 / (Bl * Q_LON * Bl + R_LON)) * Bl * Q_LON, STOPPING_GAIN, STOPPING_VELOCITY,
            Q_LAT[0], Q_LAT[1], R_LAT, MAX_STEERING_ANGLE, DT / (DT + ACCEL_TIME_CONSTANT),
            DT / (DT + STEERING_TIME_CONSTANT), math.pi, 2 * math.pi], dtype=f64, device=dev)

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
        """fast_transform_trajectory: (P, 8, 3) ego-frame poses, (11,) ego state -> (P, 41, 3) global poses at 0.1 s"""
        rel = proposals.double()
        x0, y0, h0 = ego_state[X], ego_state[Y], ego_state[H]
        c, s = torch.cos(h0), torch.sin(h0)
        rx, ry = rel[..., 0], rel[..., 1]
        ax = rx * c - ry * s + x0
        ay = rx * s + ry * c + y0
        ah = rel[..., 2] + h0
        origin = ego_state[None, None, :3].expand(rel.shape[0], 1, 3)
        poses = torch.cat([origin, torch.stack([ax, ay, ah], dim=-1)], dim=1)  # (P, 9, 3)
        poses = torch.cat([poses[..., :2], self._unwrap(poses[..., 2])[..., None]], dim=-1)
        out = torch.einsum("tk,pkc->ptc", self.interp, poses)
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
        # same result (~1e-12) without the batched SVD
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

    def __call__(self, proposals: torch.Tensor, ego_state: torch.Tensor) -> torch.Tensor:
        """(P, 8, 3) proposals in the ego frame at 0.5 s, (11,) float64 initial state (ego_state_to_state_array) ->
        (P, 41, 11) simulated states, as fast_transform_trajectory + PDMSimulator.simulate_proposals"""
        poses = self._transform(proposals, ego_state)
        velocity, curvature = self._profiles(poses)
        N = poses.shape[0]
        out = torch.empty(N, N_POSES + 1, 11, dtype=poses.dtype, device=poses.device)
        BLOCK_N = 128
        _simulate_kernel[(triton.cdiv(N, BLOCK_N),)](
            poses.contiguous(), ego_state[None].expand(N, 11).contiguous(), velocity.contiguous(),
            curvature.contiguous(), self._sim_consts, out, N, BLOCK_N=BLOCK_N, num_warps=4)
        return out
