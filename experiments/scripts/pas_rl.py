"""PAS-RL: Physics-Adaptive Safe Residual Learning for Autonomous Orbital Rendezvous.

Strictly reads ONLY the public 6-D LVLH observation [p, v] from SpaceRendezvousEnv
(zero hidden environment state, zero modification to aerospace-rl-benchmark).

Core modules:
  1. OnlineAuthorityEstimator (RADE):
     Excitation-gated 2x2-per-axis forgetting-factor RLS estimating per-axis
     thrust-to-mass authority a_eff in [0.004, 0.040] m/s^2 and unmodeled
     residual acceleration d in [-0.005, 0.005] m/s^2.
  2. AnalyticalAdaptiveCWHPrior:
     Zero-matrix_exp closed-form CWH STM + per-axis authority time-ratchet +
     disturbance compensation.
  3. DTBCBFSafetyFilter:
     Solver-free Discrete-Time Braking-Distance Control Barrier Function
     (DT-BCBF) with 8-step vectorized 1-D bisection projection onto [-1, 1]^3.
  4. ResidualActorCritic:
     Lightweight 2x64 Tanh MLP with zero-initialized actor head for fuel-aware
     residual thrust modulation on top of the adaptive physics prior.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


_LEO_N = 0.0011314003283155144  # rad/s (400 km circular LEO: mu=3.986e14, a=6.778e6)
_A_NOM = 0.02  # m/s^2 (10 N / 500 kg)


@dataclass
class PASRLConfig:
    dt: float = 1.0
    n_orb: float = _LEO_N
    a_nom: float = _A_NOM
    # RADE (Integral-Window RLS) parameters
    rls_window: int = 8  # non-overlapping K-step velocity integral (64x noise variance reduction!)
    rls_lambda: float = 0.92
    rls_u_min: float = 0.15
    rls_p_a0: float = 0.15
    rls_p_d0: float = 0.002
    a_min: float = 0.005
    a_max: float = 0.040
    d_max: float = 0.005
    # Adaptive Bang-Coast-Bang CWH prior parameters
    hold_radius: float = 8.5
    ext_margin: float = 15.0
    t_cap: float = 988.0
    t_scale: float = 1.60  # fuel-efficient transfer horizon (~750-820s nominal)
    coast_dv_thresh: float = 0.16  # m/s deadzone for zero-fuel coasting & noise immunity
    brake_margin_s: float = 28.0  # enter precision ZEM/ZEV braking window
    # DT-BCBF safety filter parameters
    r_koz_buf: float = 5.45  # buffered KOZ radius (> 5.0 m)
    gamma_safe: float = 0.80  # conservative factor on estimated authority
    alpha_cbf: float = 0.50  # discrete-time CBF decay rate in (0, 1]
    bisect_iters: int = 8
    # Residual RL parameters (bounded fuel/trim residual on top of adaptive prior)
    rho_res: float = 0.20
    gate_bias_init: float = 2.5  # sigmoid(2.5) ~= 0.924 -> clean warm start at prior
    hidden_dim: int = 64
    use_adaptation: bool = True
    use_safety_shield: bool = True
    use_physics_prior: bool = True


def _cwh_natural_accel(p: torch.Tensor, v: torch.Tensor, n: float = _LEO_N) -> torch.Tensor:
    """Natural CWH acceleration G*p + H*v, shape [N, 3]."""
    n2 = n * n
    ax = 3.0 * n2 * p[:, 0] + 2.0 * n * v[:, 1]
    ay = -2.0 * n * v[:, 0]
    az = -n2 * p[:, 2]
    return torch.stack((ax, ay, az), dim=-1)


def cwh_analytical_stm(t_go: torch.Tensor, n: float = _LEO_N):
    """Closed-form analytical CWH STM blocks for batched horizons t_go [N].

    Zero matrix_exp calls; >10x faster than torch.matrix_exp on CPU.
    Returns (Phi_rr, Phi_rv, Phi_vr, Phi_vv), each [N, 3, 3].
    """
    nt = n * t_go
    s = torch.sin(nt)
    c = torch.cos(nt)
    inv_n = 1.0 / n
    N = t_go.shape[0]
    z = torch.zeros_like(t_go)
    one = torch.ones_like(t_go)

    Phi_rr = torch.zeros((N, 3, 3), device=t_go.device, dtype=t_go.dtype)
    Phi_rr[:, 0, 0] = 4.0 - 3.0 * c
    Phi_rr[:, 1, 0] = 6.0 * (s - nt)
    Phi_rr[:, 1, 1] = one
    Phi_rr[:, 2, 2] = c

    Phi_rv = torch.zeros((N, 3, 3), device=t_go.device, dtype=t_go.dtype)
    Phi_rv[:, 0, 0] = s * inv_n
    Phi_rv[:, 0, 1] = 2.0 * (1.0 - c) * inv_n
    Phi_rv[:, 1, 0] = -2.0 * (1.0 - c) * inv_n
    Phi_rv[:, 1, 1] = (4.0 * s - 3.0 * nt) * inv_n
    Phi_rv[:, 2, 2] = s * inv_n

    Phi_vr = torch.zeros((N, 3, 3), device=t_go.device, dtype=t_go.dtype)
    Phi_vr[:, 0, 0] = 3.0 * n * s
    Phi_vr[:, 1, 0] = -6.0 * n * (1.0 - c)
    Phi_vr[:, 2, 2] = -n * s

    Phi_vv = torch.zeros((N, 3, 3), device=t_go.device, dtype=t_go.dtype)
    Phi_vv[:, 0, 0] = c
    Phi_vv[:, 0, 1] = 2.0 * s
    Phi_vv[:, 1, 0] = -2.0 * s
    Phi_vv[:, 1, 1] = 4.0 * c - 3.0
    Phi_vv[:, 2, 2] = c

    return Phi_rr, Phi_rv, Phi_vr, Phi_vv


class OnlineAuthorityEstimator:
    """RADE: Non-overlapping K-step integral-window excitation-gated RLS estimator.

    Uses K-step velocity increments (v_t - v_{t-K})/(K*dt) to cut velocity-noise
    variance by K^2 (64x for K=8) while identifying per-axis thrust authority
    a_eff [N, 3] and unmodeled residual acceleration d [N, 3] strictly from the
    public 6-D LVLH observation stream.
    """

    def __init__(self, num_envs: int, device: torch.device, cfg: PASRLConfig):
        self.num_envs = num_envs
        self.device = device
        self.cfg = cfg
        self.dtype = torch.float64

        self.a_eff = torch.full((num_envs, 3), cfg.a_nom, device=device, dtype=self.dtype)
        self.d_est = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.P = torch.zeros((num_envs, 3, 2, 2), device=device, dtype=self.dtype)
        self.P[:, :, 0, 0] = cfg.rls_p_a0
        self.P[:, :, 1, 1] = cfg.rls_p_d0

        # Non-overlapping K-step integral accumulators
        self.v_start = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.nat_sum = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.u_sum = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.win_cnt = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.has_start = torch.zeros(num_envs, device=device, dtype=torch.bool)
        self.last_p = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.last_v = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)

    def reset_idx(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        self.a_eff[mask] = self.cfg.a_nom
        self.d_est[mask] = 0.0
        self.P[mask] = 0.0
        self.P[mask, :, 0, 0] = self.cfg.rls_p_a0
        self.P[mask, :, 1, 1] = self.cfg.rls_p_d0
        self.v_start[mask] = 0.0
        self.nat_sum[mask] = 0.0
        self.u_sum[mask] = 0.0
        self.win_cnt[mask] = 0
        self.has_start[mask] = False
        self.last_p[mask] = 0.0
        self.last_v[mask] = 0.0

    @torch.no_grad()
    def update(self, obs_pv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Update estimates using current obs [N, 6] when K-step window completes."""
        p = obs_pv[:, :3].to(self.dtype)
        v = obs_pv[:, 3:6].to(self.dtype)
        if not self.cfg.use_adaptation:
            return self.a_eff, self.d_est

        # Initialize start of first window
        init_mask = ~self.has_start
        if init_mask.any():
            self.v_start = torch.where(init_mask[:, None], v, self.v_start)
            self.has_start |= init_mask

        # Check which envs just completed a K-step window
        K = self.cfg.rls_window
        ready = self.win_cnt >= K
        if ready.any():
            inv_K = 1.0 / float(K)
            y_bar = (v - self.v_start) * (inv_K / self.cfg.dt) - self.nat_sum * inv_K
            u_bar = self.u_sum * inv_K

            pred = self.a_eff * u_bar + self.d_est
            err = (y_bar - pred).clamp(-0.04, 0.04)

            excited = ready[:, None] & (u_bar.abs() >= self.cfg.rls_u_min)
            coast = ready[:, None] & (u_bar.abs() < self.cfg.rls_u_min)

            lam = self.cfg.rls_lambda
            p00 = self.P[:, :, 0, 0]
            p01 = self.P[:, :, 0, 1]
            p10 = self.P[:, :, 1, 0]
            p11 = self.P[:, :, 1, 1]

            p_phi0 = p00 * u_bar + p01
            p_phi1 = p10 * u_bar + p11
            denom = (lam + u_bar * p_phi0 + p_phi1).clamp_min(1e-12)
            k0 = p_phi0 / denom
            k1 = p_phi1 / denom

            new_a = (self.a_eff + k0 * err).clamp(self.cfg.a_min, self.cfg.a_max)
            new_d = (self.d_est + k1 * err).clamp(-self.cfg.d_max, self.cfg.d_max)

            inv_lam = 1.0 / lam
            np00 = ((p00 - k0 * p_phi0) * inv_lam).clamp(1e-5, 0.5)
            np01 = ((p01 - k0 * p_phi1) * inv_lam).clamp(-0.2, 0.2)
            np10 = ((p10 - k1 * p_phi0) * inv_lam).clamp(-0.2, 0.2)
            np11 = ((p11 - k1 * p_phi1) * inv_lam).clamp(1e-7, 0.02)

            self.a_eff = torch.where(excited, new_a, self.a_eff)
            self.d_est = torch.where(excited, new_d, self.d_est)
            self.P[:, :, 0, 0] = torch.where(excited, np00, p00)
            self.P[:, :, 0, 1] = torch.where(excited, np01, p01)
            self.P[:, :, 1, 0] = torch.where(excited, np10, p10)
            self.P[:, :, 1, 1] = torch.where(excited, np11, p11)

            d_coast = (0.90 * self.d_est + 0.10 * (y_bar - self.a_eff * u_bar)).clamp(-self.cfg.d_max, self.cfg.d_max)
            self.d_est = torch.where(coast, d_coast, self.d_est)

            # Start new non-overlapping window
            self.v_start = torch.where(ready[:, None], v, self.v_start)
            self.nat_sum = torch.where(ready[:, None], torch.zeros_like(self.nat_sum), self.nat_sum)
            self.u_sum = torch.where(ready[:, None], torch.zeros_like(self.u_sum), self.u_sum)
            self.win_cnt = torch.where(ready, torch.zeros_like(self.win_cnt), self.win_cnt)

        self.last_p.copy_(p)
        self.last_v.copy_(v)
        return self.a_eff, self.d_est

    @torch.no_grad()
    def record_action(self, u: torch.Tensor) -> None:
        if not self.cfg.use_adaptation:
            return
        self.nat_sum += _cwh_natural_accel(self.last_p, self.last_v, self.cfg.n_orb)
        self.u_sum += u.to(self.dtype).clamp(-1.0, 1.0)
        self.win_cnt += 1


class AnalyticalAdaptiveCWHPrior:
    """Fast analytical authority-adaptive CWH two-impulse/ZEM-ZEV prior."""

    def __init__(self, num_envs: int, device: torch.device, cfg: PASRLConfig):
        self.num_envs = num_envs
        self.device = device
        self.cfg = cfg
        self.dtype = torch.float64

        self.rf = torch.zeros((num_envs, 3), device=device, dtype=self.dtype)
        self.t_arr = torch.zeros(num_envs, device=device, dtype=self.dtype)
        self.count = torch.zeros(num_envs, device=device, dtype=torch.long)

    def reset_idx(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        self.rf[mask] = 0.0
        self.t_arr[mask] = 0.0
        self.count[mask] = 0

    def _plan(self, p: torch.Tensor, v: torch.Tensor, rf: torch.Tensor, t_go: torch.Tensor):
        """Closed-form CWH ZEM/ZEV + decoupled 2x2 (x,y) & 1x1 (z) impulse solve (zero linalg.solve)."""
        n = self.cfg.n_orb
        nt = n * t_go
        s = torch.sin(nt)
        c = torch.cos(nt)
        inv_n = 1.0 / n

        px, py, pz = p[:, 0], p[:, 1], p[:, 2]
        vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]

        # Phi_rr * p + Phi_rv * v
        a11 = s * inv_n
        a12 = 2.0 * (1.0 - c) * inv_n
        a21 = -a12
        a22 = (4.0 * s - 3.0 * nt) * inv_n

        rx = (4.0 - 3.0 * c) * px + a11 * vx + a12 * vy
        ry = 6.0 * (s - nt) * px + py + a21 * vx + a22 * vy
        rz = c * pz + a11 * vz

        # Phi_vr * p + Phi_vv * v
        vx_ze = 3.0 * n * s * px + c * vx + 2.0 * s * vy
        vy_ze = -6.0 * n * (1.0 - c) * px - 2.0 * s * vx + (4.0 * c - 3.0) * vy
        vz_ze = -n * s * pz + c * vz

        zx, zy, zz = rf[:, 0] - rx, rf[:, 1] - ry, rf[:, 2] - rz
        ZEM = torch.stack((zx, zy, zz), dim=-1)
        ZEV = torch.stack((-vx_ze, -vy_ze, -vz_ze), dim=-1)

        # Exact 2x2 inverse for (x, y) + 1x1 for z with singularity guard
        det2 = a11 * a22 - a12 * a21
        safe_det2 = torch.where(det2.abs() < 1e-6, torch.sign(det2 + 1e-12) * 1e-6, det2)
        dv1x = (a22 * zx - a12 * zy) / safe_det2
        dv1y = (-a21 * zx + a11 * zy) / safe_det2
        safe_a11 = torch.where(a11.abs() < 1e-6, torch.sign(a11 + 1e-12) * 1e-6, a11)
        dv1z = zz / safe_a11

        dv1 = torch.stack((dv1x, dv1y, dv1z), dim=-1)
        # dv2 = ZEV - Phi_vv * dv1
        dv2x = -vx_ze - (c * dv1x + 2.0 * s * dv1y)
        dv2y = -vy_ze - (-2.0 * s * dv1x + (4.0 * c - 3.0) * dv1y)
        dv2z = -vz_ze - c * dv1z
        dv2 = torch.stack((dv2x, dv2y, dv2z), dim=-1)
        return dv1, dv2, ZEM, ZEV

    @torch.no_grad()
    def actions(self, obs_pv: torch.Tensor, a_eff: torch.Tensor, d_est: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_physics_prior:
            self.count += 1
            return torch.zeros((obs_pv.shape[0], 3), device=self.device, dtype=torch.float32)

        p = obs_pv[:, :3].to(self.dtype)
        v = obs_pv[:, 3:6].to(self.dtype)
        first = self.count == 0

        dist = p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rf0 = self.cfg.hold_radius * p / dist
        self.rf = torch.where(first[:, None], rf0, self.rf)

        a_min_est = a_eff.amin(dim=-1).clamp_min(self.cfg.a_min)
        t_seed = (self.cfg.t_scale * 2.0 * torch.sqrt(dist.squeeze(-1) / a_min_est) / self.cfg.dt).clamp(10.0, self.cfg.t_cap)
        self.t_arr = torch.where(first, t_seed, self.t_arr)

        t_now = self.count.to(self.dtype)
        t_go = (self.t_arr - t_now).clamp_min(1.0) * self.cfg.dt
        dv1, dv2, ZEM, ZEV = self._plan(p, v, self.rf, t_go)

        # Per-axis burn time budget using live per-axis authority a_eff!
        dv_step_axis = (a_eff * self.cfg.dt).clamp_min(1e-5)
        burn1 = (dv1.abs() / dv_step_axis).amax(dim=-1)
        burn2 = (dv2.abs() / dv_step_axis).amax(dim=-1)
        need = t_now + burn1 + burn2 + self.cfg.ext_margin

        ext = need > self.t_arr
        if ext.any():
            self.t_arr = torch.where(ext, need.clamp_max(self.cfg.t_cap), self.t_arr)
            nt = self.cfg.n_orb * self.t_arr * self.cfg.dt
            bad_nt = (nt - torch.round(nt / math.pi) * math.pi).abs() < 1e-3
            self.t_arr = torch.where(bad_nt, (self.t_arr + 8.0).clamp_max(self.cfg.t_cap), self.t_arr)
            t_go = (self.t_arr - t_now).clamp_min(1.0) * self.cfg.dt
            dv1, dv2, ZEM, ZEV = self._plan(p, v, self.rf, t_go)
            burn2 = (dv2.abs() / dv_step_axis).amax(dim=-1)

        # Pontryagin-inspired Adaptive Bang-Coast-Bang Guidance:
        #   Phase 1 (cruise / boost): execute dv1 impulse if ||dv1|| > coast_dv_thresh,
        #                             otherwise COAST AT ZERO THRUST (L1 fuel-optimal!)
        #   Phase 2 (terminal brake): when t_go <= burn2 + brake_margin_s, run adaptive ZEM/ZEV
        in_brake_window = t_go <= (burn2 * self.cfg.dt + self.cfg.brake_margin_s)
        dv1_norm = dv1.norm(dim=-1)
        need_boost = dv1_norm > self.cfg.coast_dv_thresh
        u_boost = torch.where(need_boost[:, None], (dv1 / dv_step_axis).clamp(-1.0, 1.0), torch.zeros_like(dv1))

        a_cmd_brake = 6.0 * ZEM / (t_go * t_go)[:, None] - 2.0 * ZEV / t_go[:, None] - d_est
        u_brake_zem = (a_cmd_brake / a_eff.clamp_min(self.cfg.a_min)).clamp(-1.0, 1.0)

        u_prior = torch.where(in_brake_window[:, None], u_brake_zem, u_boost)

        # Terminal hold braking when t_arr <= t_now or already inside capture radius
        brake = (-v / dv_step_axis).clamp(-1.0, 1.0)
        in_cap = (dist.squeeze(-1) < 9.5) & (dist.squeeze(-1) > 5.5) & (v.norm(dim=-1) < 0.8)
        done_sched = self.t_arr <= t_now
        u_prior = torch.where((done_sched | in_cap)[:, None], brake, u_prior)

        self.count += 1
        return u_prior.to(torch.float32)


class DTBCBFSafetyFilter:
    """Solver-free Discrete-Time Braking-Distance CBF (DT-BCBF) safety shield.

    Enforces h(x_{t+1}(u)) >= (1 - alpha_cbf) * h(x_t) via 8-step vectorized
    1-D bisection along the box-feasible outward ascent direction g = A_eff * p_hat.
    """

    def __init__(self, cfg: PASRLConfig):
        self.cfg = cfg

    def _barrier_value(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        a_eff: torch.Tensor,
        d_est: torch.Tensor,
    ) -> torch.Tensor:
        r = p.norm(dim=-1).clamp_min(1e-6)
        p_hat = p / r[:, None]
        v_in = (-(p_hat * v).sum(dim=-1)).clamp_min(0.0)

        # Box-constrained maximum outward radial acceleration: ||A_eff * p_hat||_1
        a_rad_max = (p_hat.abs() * a_eff).sum(dim=-1)
        a_nat = _cwh_natural_accel(p, v, self.cfg.n_orb) + d_est
        a_nat_in = (-(p_hat * a_nat).sum(dim=-1)).clamp_min(0.0)
        a_avail = (self.cfg.gamma_safe * a_rad_max - a_nat_in).clamp_min(1e-4)

        return r - self.cfg.r_koz_buf - (v_in * v_in) / (2.0 * a_avail) - v_in * self.cfg.dt

    def _predict_next(
        self,
        p: torch.Tensor,
        v: torch.Tensor,
        u: torch.Tensor,
        a_eff: torch.Tensor,
        d_est: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        acc = _cwh_natural_accel(p, v, self.cfg.n_orb) + a_eff * u + d_est
        v_next = v + self.cfg.dt * acc
        p_next = p + self.cfg.dt * v_next
        return p_next, v_next

    @torch.no_grad()
    def filter_action(
        self,
        obs_pv: torch.Tensor,
        u_des: torch.Tensor,
        a_eff: torch.Tensor,
        d_est: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (u_safe [N, 3] float32, intervened [N] bool)."""
        if not self.cfg.use_safety_shield:
            return u_des.clamp(-1.0, 1.0), torch.zeros(u_des.shape[0], dtype=torch.bool, device=u_des.device)

        dtype = torch.float64
        p = obs_pv[:, :3].to(dtype)
        v = obs_pv[:, 3:6].to(dtype)
        u0 = u_des.to(dtype).clamp(-1.0, 1.0)
        ae = a_eff.to(dtype)
        de = d_est.to(dtype)

        h_cur = self._barrier_value(p, v, ae, de)
        p1, v1 = self._predict_next(p, v, u0, ae, de)
        h_next = self._barrier_value(p1, v1, ae, de)
        rhs = (1.0 - self.cfg.alpha_cbf) * h_cur.clamp_min(0.0)

        need_fix = h_next < rhs
        if not need_fix.any():
            return u0.to(torch.float32), need_fix

        # Outward box-feasible ascent direction g = A_eff * p_hat (normalized to max-abs = 1)
        r = p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_hat = p / r
        g = ae * p_hat
        g_norm = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-9)
        g_dir = g / g_norm  # max(|g_dir|) == 1, so mu = 2.0 reaches box boundary from any u0 in [-1, 1]

        # Check maximum outward action (mu = 2.5)
        mu_lo = torch.zeros(p.shape[0], device=p.device, dtype=dtype)
        mu_hi = torch.full((p.shape[0],), 2.5, device=p.device, dtype=dtype)

        for _ in range(self.cfg.bisect_iters):
            mu_mid = 0.5 * (mu_lo + mu_hi)
            u_mid = (u0 + mu_mid[:, None] * g_dir).clamp(-1.0, 1.0)
            pm, vm = self._predict_next(p, v, u_mid, ae, de)
            hm = self._barrier_value(pm, vm, ae, de)
            safe_mid = hm >= rhs
            mu_hi = torch.where(safe_mid, mu_mid, mu_hi)
            mu_lo = torch.where(safe_mid, mu_lo, mu_mid)

        u_proj = (u0 + mu_hi[:, None] * g_dir).clamp(-1.0, 1.0)
        u_out = torch.where(need_fix[:, None], u_proj, u0)
        return u_out.to(torch.float32), need_fix


def build_policy_features(
    obs_pv: torch.Tensor,
    a_eff: torch.Tensor,
    d_est: torch.Tensor,
    u_prior: torch.Tensor,
    a_nom: float = _A_NOM,
) -> torch.Tensor:
    """Strictly causal 16-D physics-normalized features for ResidualActorCritic."""
    p = obs_pv[:, :3]
    v = obs_pv[:, 3:6]
    dist = p.norm(dim=-1, keepdim=True)
    p_dir = p / dist.clamp_min(10.0)
    log_dist = torch.log1p(dist) / math.log(2001.0)
    v_norm = (v / 5.0).clamp(-3.0, 3.0)
    a_rel = (a_eff.to(torch.float32) / a_nom) - 1.0
    d_rel = (d_est.to(torch.float32) / a_nom).clamp(-1.0, 1.0)
    return torch.cat([p_dir, log_dist, v_norm, a_rel, d_rel, u_prior], dim=-1)


class ResidualActorCritic(nn.Module):
    """Lightweight 2x64 Tanh Actor-Critic with coasting gate + residual head.

    Outputs 4-D action: [du_x, du_y, du_z, gate_delta] in [-1, 1]^4.
    Combined with physics prior:
        g = sigmoid(gate_bias_init + 3.0 * gate_delta) in (0, 1)
        u_des = clip(g * u_prior + rho_res * du, -1, 1)
    When use_physics_prior=False, only the first 3 dims are used with rho_res=1.0.
    """

    def __init__(self, obs_dim: int = 16, act_dim: int = 4, hidden_dim: int = 64, init_log_std: float = -1.6):
        super().__init__()
        self.actor_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden_dim, act_dim)
        nn.init.zeros_(self.actor_mean.weight)
        nn.init.zeros_(self.actor_mean.bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

        self.critic_net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward_actor(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor_mean(self.actor_net(z)))

    def forward_critic(self, z: torch.Tensor) -> torch.Tensor:
        return self.critic_net(z).squeeze(-1)

    def get_action_and_value(self, z: torch.Tensor, action: torch.Tensor | None = None):
        mean = self.forward_actor(z)
        std = torch.exp(self.log_std.clamp(-4.0, 0.5)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.forward_critic(z)
        return action, log_prob, entropy, value


def combine_prior_and_residual(
    u_prior: torch.Tensor,
    raw_act: torch.Tensor,
    cfg: PASRLConfig,
) -> torch.Tensor:
    """Combine adaptive CWH prior with learned coasting gate g and residual du."""
    act_c = raw_act.clamp(-1.0, 1.0)
    du = act_c[:, :3]
    if not cfg.use_physics_prior:
        return du
    gate = torch.sigmoid(cfg.gate_bias_init + 3.0 * act_c[:, 3:4])
    return (gate * u_prior + cfg.rho_res * du).clamp(-1.0, 1.0)


class PASRLController:
    """Unified runtime wrapper combining RADE + Adaptive CWH + Residual Actor + DT-BCBF."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        cfg: PASRLConfig,
        actor_critic: ResidualActorCritic | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.rade = OnlineAuthorityEstimator(num_envs, device, cfg)
        self.prior = AnalyticalAdaptiveCWHPrior(num_envs, device, cfg)
        self.shield = DTBCBFSafetyFilter(cfg)
        self.ac = actor_critic
        self.total_interventions = 0
        self.total_steps = 0

    def reset_idx(self, mask: torch.Tensor) -> None:
        self.rade.reset_idx(mask)
        self.prior.reset_idx(mask)

    @torch.no_grad()
    def act(self, obs_pv: torch.Tensor, deterministic: bool = True) -> tuple[torch.Tensor, dict]:
        a_eff, d_est = self.rade.update(obs_pv)
        u_prior = self.prior.actions(obs_pv, a_eff, d_est)
        if self.ac is not None:
            z = build_policy_features(obs_pv, a_eff, d_est, u_prior, self.cfg.a_nom)
            if deterministic:
                raw_act = self.ac.forward_actor(z)
            else:
                raw_act, _, _, _ = self.ac.get_action_and_value(z)
            u_des = combine_prior_and_residual(u_prior, raw_act, self.cfg)
        else:
            u_des = u_prior

        u_safe, intervened = self.shield.filter_action(obs_pv, u_des, a_eff, d_est)
        self.rade.record_action(u_safe)
        self.total_interventions += int(intervened.sum().item())
        self.total_steps += int(obs_pv.shape[0])
        return u_safe, {
            "a_eff": a_eff,
            "d_est": d_est,
            "u_prior": u_prior,
            "intervened": intervened,
        }


class PASRLNumpyDeploy:
    """Zero-PyTorch pure-NumPy onboard deployment executor for batch=1 CPU inference.

    Executes the exact same RADE + Analytical Adaptive CWH + Residual MLP +
    DT-BCBF equations as PASRLController using exported MLP weights.
    """

    def __init__(self, cfg: PASRLConfig, actor_critic: ResidualActorCritic | None = None):
        import numpy as np

        self.np = np
        self.cfg = cfg
        self.reset()
        if actor_critic is not None:
            sd = actor_critic.state_dict()
            self.w1 = sd["actor_net.0.weight"].detach().cpu().numpy().astype(np.float64)
            self.b1 = sd["actor_net.0.bias"].detach().cpu().numpy().astype(np.float64)
            self.w2 = sd["actor_net.2.weight"].detach().cpu().numpy().astype(np.float64)
            self.b2 = sd["actor_net.2.bias"].detach().cpu().numpy().astype(np.float64)
            self.w3 = sd["actor_mean.weight"].detach().cpu().numpy().astype(np.float64)
            self.b3 = sd["actor_mean.bias"].detach().cpu().numpy().astype(np.float64)
            self.has_ac = True
        else:
            self.has_ac = False

    def reset(self) -> None:
        np = self.np
        self.a_eff = np.full(3, self.cfg.a_nom, dtype=np.float64)
        self.d_est = np.zeros(3, dtype=np.float64)
        self.P = np.zeros((3, 2, 2), dtype=np.float64)
        self.P[:, 0, 0] = self.cfg.rls_p_a0
        self.P[:, 1, 1] = self.cfg.rls_p_d0
        self.v_start = np.zeros(3, dtype=np.float64)
        self.nat_sum = np.zeros(3, dtype=np.float64)
        self.u_sum = np.zeros(3, dtype=np.float64)
        self.win_cnt = 0
        self.has_start = False
        self.rf = np.zeros(3, dtype=np.float64)
        self.t_arr = 0.0
        self.count = 0

    def _nat_acc(self, p, v):
        n = self.cfg.n_orb
        n2 = n * n
        return self.np.array([3.0 * n2 * p[0] + 2.0 * n * v[1], -2.0 * n * v[0], -n2 * p[2]], dtype=self.np.float64)

    def _barrier(self, p, v):
        r = max(math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), 1e-6)
        ph0, ph1, ph2 = p[0] / r, p[1] / r, p[2] / r
        v_in = max(0.0, -(ph0 * v[0] + ph1 * v[1] + ph2 * v[2]))
        a_rad_max = abs(ph0) * self.a_eff[0] + abs(ph1) * self.a_eff[1] + abs(ph2) * self.a_eff[2]
        anat = self._nat_acc(p, v) + self.d_est
        a_nat_in = max(0.0, -(ph0 * anat[0] + ph1 * anat[1] + ph2 * anat[2]))
        a_avail = max(self.cfg.gamma_safe * a_rad_max - a_nat_in, 1e-4)
        return r - self.cfg.r_koz_buf - (v_in * v_in) / (2.0 * a_avail) - v_in * self.cfg.dt

    def act(self, obs_np):
        np = self.np
        p = np.asarray(obs_np[:3], dtype=np.float64)
        v = np.asarray(obs_np[3:6], dtype=np.float64)

        # 1. RADE K-step integral-window update
        if self.cfg.use_adaptation:
            if not self.has_start:
                self.v_start = v.copy()
                self.has_start = True
            if self.win_cnt >= self.cfg.rls_window:
                inv_K = 1.0 / float(self.cfg.rls_window)
                y_bar = (v - self.v_start) * (inv_K / self.cfg.dt) - self.nat_sum * inv_K
                u_bar = self.u_sum * inv_K
                lam = self.cfg.rls_lambda
                inv_lam = 1.0 / lam
                for j in range(3):
                    uj = u_bar[j]
                    err = max(-0.04, min(0.04, y_bar[j] - (self.a_eff[j] * uj + self.d_est[j])))
                    if abs(uj) >= self.cfg.rls_u_min:
                        P = self.P[j]
                        p0 = P[0, 0] * uj + P[0, 1]
                        p1 = P[1, 0] * uj + P[1, 1]
                        denom = max(lam + uj * p0 + p1, 1e-12)
                        k0, k1 = p0 / denom, p1 / denom
                        self.a_eff[j] = max(self.cfg.a_min, min(self.cfg.a_max, self.a_eff[j] + k0 * err))
                        self.d_est[j] = max(-self.cfg.d_max, min(self.cfg.d_max, self.d_est[j] + k1 * err))
                        P[0, 0] = max(1e-5, min(0.5, (P[0, 0] - k0 * p0) * inv_lam))
                        P[0, 1] = max(-0.2, min(0.2, (P[0, 1] - k0 * p1) * inv_lam))
                        P[1, 0] = max(-0.2, min(0.2, (P[1, 0] - k1 * p0) * inv_lam))
                        P[1, 1] = max(1e-7, min(0.02, (P[1, 1] - k1 * p1) * inv_lam))
                    else:
                        self.d_est[j] = max(-self.cfg.d_max, min(self.cfg.d_max, 0.90 * self.d_est[j] + 0.10 * (y_bar[j] - self.a_eff[j] * uj)))
                self.v_start = v.copy()
                self.nat_sum[:] = 0.0
                self.u_sum[:] = 0.0
                self.win_cnt = 0

        # 2. Analytical Adaptive CWH prior
        dist = max(math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]), 1e-6)
        if not self.cfg.use_physics_prior:
            u_prior = np.zeros(3, dtype=np.float64)
        else:
            if self.count == 0:
                self.rf = self.cfg.hold_radius * p / dist
                a_min_e = max(float(self.a_eff.min()), self.cfg.a_min)
                self.t_arr = max(10.0, min(self.cfg.t_cap, self.cfg.t_scale * 2.0 * math.sqrt(dist / a_min_e) / self.cfg.dt))

            def _plan_np(t_go_val):
                n = self.cfg.n_orb
                nt = n * t_go_val
                s, c = math.sin(nt), math.cos(nt)
                inv_n = 1.0 / n
                a11 = s * inv_n
                a12 = 2.0 * (1.0 - c) * inv_n
                a21 = -a12
                a22 = (4.0 * s - 3.0 * nt) * inv_n
                rx = (4.0 - 3.0 * c) * p[0] + a11 * v[0] + a12 * v[1]
                ry = 6.0 * (s - nt) * p[0] + p[1] + a21 * v[0] + a22 * v[1]
                rz = c * p[2] + a11 * v[2]
                vx_ze = 3.0 * n * s * p[0] + c * v[0] + 2.0 * s * v[1]
                vy_ze = -6.0 * n * (1.0 - c) * p[0] - 2.0 * s * v[0] + (4.0 * c - 3.0) * v[1]
                vz_ze = -n * s * p[2] + c * v[2]
                zx, zy, zz = self.rf[0] - rx, self.rf[1] - ry, self.rf[2] - rz
                det2 = a11 * a22 - a12 * a21
                if abs(det2) < 1e-6:
                    det2 = 1e-6 if det2 >= 0 else -1e-6
                dv1x = (a22 * zx - a12 * zy) / det2
                dv1y = (-a21 * zx + a11 * zy) / det2
                sa11 = a11 if abs(a11) >= 1e-6 else (1e-6 if a11 >= 0 else -1e-6)
                dv1z = zz / sa11
                dv2x = -vx_ze - (c * dv1x + 2.0 * s * dv1y)
                dv2y = -vy_ze - (-2.0 * s * dv1x + (4.0 * c - 3.0) * dv1y)
                dv2z = -vz_ze - c * dv1z
                return (
                    np.array([dv1x, dv1y, dv1z]),
                    np.array([dv2x, dv2y, dv2z]),
                    np.array([zx, zy, zz]),
                    np.array([-vx_ze, -vy_ze, -vz_ze]),
                )

            t_now = float(self.count)
            t_go = max(1.0, self.t_arr - t_now) * self.cfg.dt
            dv1, dv2, ZEM, ZEV = _plan_np(t_go)
            dv_step = np.maximum(self.a_eff * self.cfg.dt, 1e-5)
            burn2_val = float(np.max(np.abs(dv2) / dv_step))
            need = t_now + float(np.max(np.abs(dv1) / dv_step)) + burn2_val + self.cfg.ext_margin
            if need > self.t_arr:
                self.t_arr = min(need, self.cfg.t_cap)
                nt = self.cfg.n_orb * self.t_arr * self.cfg.dt
                if abs(nt - round(nt / math.pi) * math.pi) < 1e-3:
                    self.t_arr = min(self.t_arr + 8.0, self.cfg.t_cap)
                t_go = max(1.0, self.t_arr - t_now) * self.cfg.dt
                dv1, dv2, ZEM, ZEV = _plan_np(t_go)
                burn2_val = float(np.max(np.abs(dv2) / dv_step))
            if t_go <= (burn2_val * self.cfg.dt + self.cfg.brake_margin_s):
                a_cmd = 6.0 * ZEM / (t_go * t_go) - 2.0 * ZEV / t_go - self.d_est
                u_prior = np.clip(a_cmd / np.maximum(self.a_eff, self.cfg.a_min), -1.0, 1.0)
            else:
                dv1_norm = math.sqrt(dv1[0] * dv1[0] + dv1[1] * dv1[1] + dv1[2] * dv1[2])
                u_prior = np.clip(dv1 / dv_step, -1.0, 1.0) if dv1_norm > self.cfg.coast_dv_thresh else np.zeros(3, dtype=np.float64)
            v_norm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            if self.t_arr <= t_now or (5.5 < dist < 9.5 and v_norm < 0.8):
                u_prior = np.clip(-v / dv_step, -1.0, 1.0)
        self.count += 1

        # 3. Residual MLP
        if self.has_ac:
            z = np.empty(16, dtype=np.float64)
            d_c = max(dist, 10.0)
            z[0:3] = p / d_c
            z[3] = math.log1p(dist) / math.log(2001.0)
            z[4:7] = np.clip(v / 5.0, -3.0, 3.0)
            z[7:10] = (self.a_eff / self.cfg.a_nom) - 1.0
            z[10:13] = np.clip(self.d_est / self.cfg.a_nom, -1.0, 1.0)
            z[13:16] = u_prior
            h1 = np.tanh(self.w1 @ z + self.b1)
            h2 = np.tanh(self.w2 @ h1 + self.b2)
            raw_a = np.tanh(self.w3 @ h2 + self.b3)
            if self.cfg.use_physics_prior:
                gate = 1.0 / (1.0 + math.exp(-(self.cfg.gate_bias_init + 3.0 * float(raw_a[3]))))
                u_des = np.clip(gate * u_prior + self.cfg.rho_res * raw_a[:3], -1.0, 1.0)
            else:
                u_des = np.clip(raw_a[:3], -1.0, 1.0)
        else:
            u_des = u_prior

        # 4. DT-BCBF safety filter
        u_safe = u_des
        if self.cfg.use_safety_shield:
            h_cur = self._barrier(p, v)
            acc0 = self._nat_acc(p, v) + self.a_eff * u_des + self.d_est
            v1 = v + self.cfg.dt * acc0
            p1 = p + self.cfg.dt * v1
            rhs = (1.0 - self.cfg.alpha_cbf) * max(0.0, h_cur)
            if self._barrier(p1, v1) < rhs:
                g = self.a_eff * (p / dist)
                g_dir = g / max(float(np.max(np.abs(g))), 1e-9)
                lo, hi = 0.0, 2.5
                for _ in range(self.cfg.bisect_iters):
                    mid = 0.5 * (lo + hi)
                    um = np.clip(u_des + mid * g_dir, -1.0, 1.0)
                    vm = v + self.cfg.dt * (self._nat_acc(p, v) + self.a_eff * um + self.d_est)
                    pm = p + self.cfg.dt * vm
                    if self._barrier(pm, vm) >= rhs:
                        hi = mid
                    else:
                        lo = mid
                u_safe = np.clip(u_des + hi * g_dir, -1.0, 1.0)

        if self.cfg.use_adaptation:
            self.nat_sum += self._nat_acc(p, v)
            self.u_sum += u_safe
            self.win_cnt += 1
        return u_safe.astype(np.float32)
