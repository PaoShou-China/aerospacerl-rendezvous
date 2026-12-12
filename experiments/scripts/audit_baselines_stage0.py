"""Stage 0 Baseline Failure-Mode Audit for SpaceRendezvousEnv.

Evaluates the four classical/optimization baselines without modifying the
upstream aerospace-rl-benchmark repository:
  1. cwh_two_impulse    (RendezvousTwoImpulseBaseline)
  2. cwh_compensated_pd (RendezvousCWHPDBaseline)
  3. glideslope         (RendezvousGlideslopeBaseline)
  4. convex_mpc         (RendezvousConvexMPC, CVXPY/OSQP)

Across five engineering regimes:
  R1. Nominal (CWH, no DR)
  R2. Standard DR (mass +/-10%, f_max +/-10%, isp +/-5%)
  R3. Nonlinear Two-Body + J2 (400 km circular LEO, inc=51.6 deg, RK4)
  R4. Thruster Degradation / Partial Fault (random single axis 30%-60% thrust loss)
  R5. Navigation Noise (additive Gaussian obs noise: sigma_p=0.5 m, sigma_v=0.05 m/s)

Outputs JSON + Markdown summary to:
  papers/rendezvous/experiments/results/STAGE0-AUDIT/audit_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

_PAPER_DIR = Path(__file__).resolve().parents[2]
_WS_ROOT = _PAPER_DIR.parents[1]
_BENCH_ROOT = _WS_ROOT / "aerospace-rl-benchmark"
sys.path.insert(0, str(_BENCH_ROOT))

from algorithms.baselines.baselines import build_baseline  # noqa: E402
from environments import ENV_REGISTRY  # noqa: E402
from scripts.mpc_reference import RendezvousConvexMPC  # noqa: E402
from scripts.sim2sim_audit import (  # noqa: E402
    MU_EARTH,
    R_EARTH,
    _lvlh_frame,
    _rk4_step_eci,
)


def _eval_vectorized_cwh(
    variant: str | None,
    regime: str,
    num_envs: int = 512,
    seed: int = 1011,
    device_str: str = "gpu",
    fault_loss_range: tuple[float, float] = (0.30, 0.60),
    sigma_p: float = 0.5,
    sigma_v: float = 0.05,
) -> dict:
    """Evaluate a vectorized PyTorch baseline on one of the CWH-based regimes."""
    domain_randomize = (regime == "standard_dr")
    env = ENV_REGISTRY["rendezvous"][0](
        num_envs=num_envs,
        backend=device_str,
        seed=seed,
        domain_randomize=domain_randomize,
    )
    ctrl = build_baseline("rendezvous", env, variant)
    dev = torch.device(env.device)
    gen = torch.Generator(device=dev).manual_seed(seed + 7919)

    # Per-episode single-axis thruster fault mask: scale in [1-hi, 1-lo] on 1 axis
    act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float32)
    if regime == "thruster_fault":
        fault_axis = torch.randint(0, 3, (num_envs,), generator=gen, device=dev)
        lo_eff = 1.0 - fault_loss_range[1]
        hi_eff = 1.0 - fault_loss_range[0]
        eff = lo_eff + (hi_eff - lo_eff) * torch.rand((num_envs,), generator=gen, device=dev)
        act_scale[torch.arange(num_envs, device=dev), fault_axis] = eff

    obs = env.get_observations()
    # Track first completed episode for each replica (paired across methods via seed)
    finished = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_success = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_koz = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_oob = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_fuel_out = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_hull = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_timeout = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_fuel = torch.zeros(num_envs, dtype=torch.float64, device=dev)
    ep_steps = torch.zeros(num_envs, dtype=torch.long, device=dev)
    ep_min_dist = torch.full((num_envs,), 1e9, dtype=torch.float64, device=dev)

    prev_succ = env.completed_successes.clone()
    g0 = float(env.g0)
    dt = float(env.dt)

    with torch.no_grad():
        for step in range(env.max_steps + 2):
            if finished.all():
                break
            o_raw = obs["policy"].clone()
            if regime == "nav_noise":
                noise = torch.empty_like(o_raw)
                noise[:, :3] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_p
                noise[:, 3:6] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_v
                o_in = {"policy": o_raw + noise}
            else:
                o_in = {"policy": o_raw}

            act = ctrl.actions(o_in).clamp(-1.0, 1.0)
            act_applied = act * act_scale

            # Pre-step per-env f_max and isp (before env.step resets done envs)
            f_max_t = (
                env.f_max.to(torch.float64)
                if torch.is_tensor(env.f_max)
                else torch.full((num_envs,), float(env.f_max), device=dev, dtype=torch.float64)
            )
            isp_t = (
                env.isp.to(torch.float64)
                if torch.is_tensor(env.isp)
                else torch.full((num_envs,), float(env.isp), device=dev, dtype=torch.float64)
            )
            df = (act_applied.to(torch.float64) * f_max_t[:, None]).norm(dim=-1) * dt / (isp_t * g0)

            obs, _, term, trunc, extras = env.step(act_applied)
            done = term | trunc
            newly_done = done & ~finished
            still_active = ~finished

            ep_fuel = torch.where(still_active, ep_fuel + df, ep_fuel)
            ep_steps = torch.where(still_active, ep_steps + 1, ep_steps)

            # Current or terminal position for min-dist and failure classification
            term_obs = extras["terminal_observations"]["policy"]
            cur_p = torch.where(done[:, None], term_obs[:, :3], obs["policy"][:, :3]).to(torch.float64)
            cur_dist = cur_p.norm(dim=-1)
            ep_min_dist = torch.where(still_active, torch.minimum(ep_min_dist, cur_dist), ep_min_dist)

            if newly_done.any():
                cur_succ = env.completed_successes
                is_succ = (cur_succ > prev_succ) & newly_done
                is_to = extras["time_outs"] & newly_done
                is_fail = term & newly_done

                t_dist = term_obs[:, :3].to(torch.float64).norm(dim=-1)
                is_koz = is_fail & (t_dist < 5.0)
                is_oob = is_fail & (t_dist > 2000.0) & ~is_koz
                is_dry = is_fail & (ep_fuel >= 4.0 - 1e-9) & ~is_koz & ~is_oob
                is_hull = is_fail & ~is_koz & ~is_oob & ~is_dry

                ep_success |= is_succ
                ep_timeout |= is_to
                ep_koz |= is_koz
                ep_oob |= is_oob
                ep_fuel_out |= is_dry
                ep_hull |= is_hull
                finished |= newly_done

            prev_succ = env.completed_successes.clone()
            if done.any():
                ctrl.reset_idx(done)

    succ_mask = ep_success
    mean_fuel_all = float(ep_fuel.mean().item())
    mean_fuel_succ = float(ep_fuel[succ_mask].mean().item()) if succ_mask.any() else float("nan")
    mean_steps_succ = float(ep_steps[succ_mask].float().mean().item()) if succ_mask.any() else float("nan")

    del env
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "episodes": int(num_envs),
        "success_rate_pct": round(100.0 * float(ep_success.float().mean().item()), 2),
        "koz_fail_pct": round(100.0 * float(ep_koz.float().mean().item()), 2),
        "oob_fail_pct": round(100.0 * float(ep_oob.float().mean().item()), 2),
        "fuel_fail_pct": round(100.0 * float(ep_fuel_out.float().mean().item()), 2),
        "hull_fail_pct": round(100.0 * float(ep_hull.float().mean().item()), 2),
        "timeout_pct": round(100.0 * float(ep_timeout.float().mean().item()), 2),
        "mean_fuel_all_kg": round(mean_fuel_all, 4),
        "mean_fuel_succ_kg": round(mean_fuel_succ, 4) if math.isfinite(mean_fuel_succ) else None,
        "mean_steps_succ": round(mean_steps_succ, 1) if math.isfinite(mean_steps_succ) else None,
    }


def _eval_vectorized_j2(
    variant: str | None,
    num_envs: int = 512,
    seed: int = 1011,
    device_str: str = "gpu",
) -> dict:
    """Zero-shot nonlinear ECI Two-Body + J2 evaluation with failure breakdown."""
    dummy_env = ENV_REGISTRY["rendezvous"][0](num_envs=num_envs, backend=device_str, seed=seed)
    ctrl = build_baseline("rendezvous", dummy_env, variant)
    dev = torch.device(dummy_env.device)
    del dummy_env

    gen = torch.Generator(device=dev).manual_seed(seed)
    max_steps = 1000
    mass = 500.0
    f_max = 10.0
    isp_g0 = 300.0 * 9.80665
    fuel_max = 4.0

    r0_orb = R_EARTH + 400e3
    v0_orb = math.sqrt(MU_EARTH / r0_orb)
    inc = math.radians(51.6)
    rt = torch.tensor([r0_orb, 0.0, 0.0], dtype=torch.float64, device=dev).expand(num_envs, 3).clone()
    vt = torch.tensor([0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)], dtype=torch.float64, device=dev).expand(num_envs, 3).clone()

    dir_p = torch.randn((num_envs, 3), generator=gen, device=dev, dtype=torch.float64)
    dir_p = dir_p / dir_p.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    rad_p = 1000.0 + 500.0 * torch.rand((num_envs, 1), generator=gen, device=dev, dtype=torch.float64)
    p_lvlh = dir_p * rad_p

    dir_v = torch.randn((num_envs, 3), generator=gen, device=dev, dtype=torch.float64)
    dir_v = dir_v / dir_v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    rad_v = 1.0 * torch.rand((num_envs, 1), generator=gen, device=dev, dtype=torch.float64)
    v_lvlh = dir_v * rad_v

    r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
    d_r = p_lvlh[:, 0:1] * r_hat + p_lvlh[:, 1:2] * t_hat + p_lvlh[:, 2:3] * h_hat
    d_v = v_lvlh[:, 0:1] * r_hat + v_lvlh[:, 1:2] * t_hat + v_lvlh[:, 2:3] * h_hat + torch.cross(omega, d_r, dim=-1)
    rc = rt + d_r
    vc = vt + d_v

    fuel = torch.zeros(num_envs, dtype=torch.float64, device=dev)
    steps = torch.zeros(num_envs, dtype=torch.long, device=dev)
    active = torch.ones(num_envs, dtype=torch.bool, device=dev)
    ep_success = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_koz = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_oob = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_fuel_out = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    zero_acc = torch.zeros_like(rt)

    with torch.no_grad():
        for _ in range(max_steps):
            if not active.any():
                break
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
            dr = rc - rt
            dv_rel = (vc - vt) - torch.cross(omega, dr, dim=-1)
            obs = torch.cat(
                [
                    (dr * r_hat).sum(-1, keepdim=True),
                    (dr * t_hat).sum(-1, keepdim=True),
                    (dr * h_hat).sum(-1, keepdim=True),
                    (dv_rel * r_hat).sum(-1, keepdim=True),
                    (dv_rel * t_hat).sum(-1, keepdim=True),
                    (dv_rel * h_hat).sum(-1, keepdim=True),
                ],
                dim=-1,
            ).to(torch.float32)

            act = ctrl.actions({"policy": obs}).clamp(-1.0, 1.0).to(torch.float64)
            f_lvlh = act * f_max
            a_lvlh = f_lvlh / mass
            a_eci = a_lvlh[:, 0:1] * r_hat + a_lvlh[:, 1:2] * t_hat + a_lvlh[:, 2:3] * h_hat

            for _sub in range(2):
                rt_n, vt_n = _rk4_step_eci(rt, vt, zero_acc, 0.5)
                rc_n, vc_n = _rk4_step_eci(rc, vc, a_eci, 0.5)
                rt = torch.where(active.unsqueeze(-1), rt_n, rt)
                vt = torch.where(active.unsqueeze(-1), vt_n, vt)
                rc = torch.where(active.unsqueeze(-1), rc_n, rc)
                vc = torch.where(active.unsqueeze(-1), vc_n, vc)

            df = (f_lvlh.norm(dim=-1) * 1.0) / isp_g0
            fuel = torch.where(active, fuel + df, fuel)
            steps = torch.where(active, steps + 1, steps)

            dist = (rc - rt).norm(dim=-1)
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
            vel = ((vc - vt) - torch.cross(omega, rc - rt, dim=-1)).norm(dim=-1)
            koz = active & (dist < 5.0)
            oob = active & (dist > 2000.0) & ~koz
            dry = active & (fuel >= fuel_max) & ~koz & ~oob
            viol = koz | oob | dry
            succ = active & ~viol & (dist >= 5.0) & (dist < 10.0) & (vel < 0.5)

            ep_koz |= koz
            ep_oob |= oob
            ep_fuel_out |= dry
            ep_success |= succ
            active = active & ~(viol | succ)

    ep_timeout = active
    mean_fuel_all = float(fuel.mean().item())
    mean_fuel_succ = float(fuel[ep_success].mean().item()) if ep_success.any() else float("nan")
    mean_steps_succ = float(steps[ep_success].float().mean().item()) if ep_success.any() else float("nan")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "episodes": int(num_envs),
        "success_rate_pct": round(100.0 * float(ep_success.float().mean().item()), 2),
        "koz_fail_pct": round(100.0 * float(ep_koz.float().mean().item()), 2),
        "oob_fail_pct": round(100.0 * float(ep_oob.float().mean().item()), 2),
        "fuel_fail_pct": round(100.0 * float(ep_fuel_out.float().mean().item()), 2),
        "hull_fail_pct": 0.0,
        "timeout_pct": round(100.0 * float(ep_timeout.float().mean().item()), 2),
        "mean_fuel_all_kg": round(mean_fuel_all, 4),
        "mean_fuel_succ_kg": round(mean_fuel_succ, 4) if math.isfinite(mean_fuel_succ) else None,
        "mean_steps_succ": round(mean_steps_succ, 1) if math.isfinite(mean_steps_succ) else None,
    }


def _eval_convex_mpc(
    regime: str,
    episodes: int = 32,
    seed: int = 1011,
    fault_loss_range: tuple[float, float] = (0.30, 0.60),
    sigma_p: float = 0.5,
    sigma_v: float = 0.05,
) -> tuple[dict, list[float]]:
    """Evaluate two-stage Convex-MPC (CVXPY/OSQP) across all five regimes."""
    mpc = RendezvousConvexMPC()
    rng = np.random.default_rng(seed + 7919)
    lats: list[float] = []
    succs, kozs, oobs, drys, hulls, tos = [], [], [], [], [], []
    fuels_all, fuels_succ, steps_succ = [], [], []

    if regime == "nonlinear_j2":
        dev = torch.device("cpu")
        gen = torch.Generator(device=dev).manual_seed(seed)
        r0_orb = R_EARTH + 400e3
        v0_orb = math.sqrt(MU_EARTH / r0_orb)
        inc = math.radians(51.6)
        zero_acc = torch.zeros((1, 3), dtype=torch.float64)
        for _ in range(episodes):
            rt = torch.tensor([[r0_orb, 0.0, 0.0]], dtype=torch.float64)
            vt = torch.tensor([[0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)]], dtype=torch.float64)
            dir_p = torch.randn((1, 3), generator=gen, dtype=torch.float64)
            dir_p = dir_p / dir_p.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            rad_p = 1000.0 + 500.0 * torch.rand((1, 1), generator=gen, dtype=torch.float64)
            p_lvlh = dir_p * rad_p
            dir_v = torch.randn((1, 3), generator=gen, dtype=torch.float64)
            dir_v = dir_v / dir_v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            rad_v = 1.0 * torch.rand((1, 1), generator=gen, dtype=torch.float64)
            v_lvlh = dir_v * rad_v
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
            d_r = p_lvlh[:, 0:1] * r_hat + p_lvlh[:, 1:2] * t_hat + p_lvlh[:, 2:3] * h_hat
            d_v = v_lvlh[:, 0:1] * r_hat + v_lvlh[:, 1:2] * t_hat + v_lvlh[:, 2:3] * h_hat + torch.cross(omega, d_r, dim=-1)
            rc, vc = rt + d_r, vt + d_v
            ep_fuel = 0.0
            last_act = np.zeros(3, dtype=np.float32)
            outcome = "timeout"
            ep_len = 1000
            for s in range(1000):
                r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
                dr = rc - rt
                dv_rel = (vc - vt) - torch.cross(omega, dr, dim=-1)
                o_np = np.array(
                    [
                        float((dr * r_hat).sum()),
                        float((dr * t_hat).sum()),
                        float((dr * h_hat).sum()),
                        float((dv_rel * r_hat).sum()),
                        float((dv_rel * t_hat).sum()),
                        float((dv_rel * h_hat).sum()),
                    ],
                    dtype=np.float32,
                )
                dist = float(np.linalg.norm(o_np[:3]))
                replan_every = 1 if dist < 45.0 else 5
                if s % replan_every == 0:
                    last_act, ms = mpc.solve_action(o_np)
                    lats.append(ms)
                f_lvlh = torch.tensor(last_act, dtype=torch.float64).unsqueeze(0) * 10.0
                a_lvlh = f_lvlh / 500.0
                a_eci = a_lvlh[:, 0:1] * r_hat + a_lvlh[:, 1:2] * t_hat + a_lvlh[:, 2:3] * h_hat
                for _sub in range(2):
                    rt, vt = _rk4_step_eci(rt, vt, zero_acc, 0.5)
                    rc, vc = _rk4_step_eci(rc, vc, a_eci, 0.5)
                ep_fuel += float(f_lvlh.norm().item() / (300.0 * 9.80665))
                dist_n = float((rc - rt).norm().item())
                r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
                vel_n = float(((vc - vt) - torch.cross(omega, rc - rt, dim=-1)).norm().item())
                if dist_n < 5.0:
                    outcome = "koz"
                    ep_len = s + 1
                    break
                if dist_n > 2000.0:
                    outcome = "oob"
                    ep_len = s + 1
                    break
                if ep_fuel >= 4.0:
                    outcome = "fuel"
                    ep_len = s + 1
                    break
                if dist_n < 10.0 and vel_n < 0.5:
                    outcome = "success"
                    ep_len = s + 1
                    break
            succs.append(outcome == "success")
            kozs.append(outcome == "koz")
            oobs.append(outcome == "oob")
            drys.append(outcome == "fuel")
            hulls.append(False)
            tos.append(outcome == "timeout")
            fuels_all.append(ep_fuel)
            if outcome == "success":
                fuels_succ.append(ep_fuel)
                steps_succ.append(ep_len)
    else:
        domain_randomize = (regime == "standard_dr")
        env = ENV_REGISTRY["rendezvous"][0](
            num_envs=1, backend="cpu", seed=seed, domain_randomize=domain_randomize
        )
        prev_ok = 0
        for _ in range(episodes):
            obs = env.get_observations()
            act_scale = np.ones(3, dtype=np.float32)
            if regime == "thruster_fault":
                ax = int(rng.integers(0, 3))
                eff = float(rng.uniform(1.0 - fault_loss_range[1], 1.0 - fault_loss_range[0]))
                act_scale[ax] = eff
            last_act = np.zeros(3, dtype=np.float32)
            ep_fuel = 0.0
            outcome = "timeout"
            ep_len = 1000
            for s in range(1000):
                o_np = obs["policy"][0].cpu().numpy().copy()
                if regime == "nav_noise":
                    o_np[:3] += rng.normal(0.0, sigma_p, size=3).astype(np.float32)
                    o_np[3:6] += rng.normal(0.0, sigma_v, size=3).astype(np.float32)
                dist = float(np.linalg.norm(o_np[:3]))
                replan_every = 1 if dist < 45.0 else 5
                if s % replan_every == 0:
                    last_act, ms = mpc.solve_action(o_np)
                    lats.append(ms)
                act_applied = last_act * act_scale
                f_max_v = float(env.f_max[0].item()) if torch.is_tensor(env.f_max) else float(env.f_max)
                isp_v = float(env.isp[0].item()) if torch.is_tensor(env.isp) else float(env.isp)
                ep_fuel += float(np.linalg.norm(act_applied) * f_max_v / (isp_v * float(env.g0)))
                obs, _, term, trunc, extras = env.step(torch.from_numpy(act_applied).unsqueeze(0))
                if bool((term | trunc)[0]):
                    ep_len = s + 1
                    cur_ok = int(env.completed_successes[0].item())
                    if cur_ok > prev_ok:
                        outcome = "success"
                    elif bool(extras["time_outs"][0]):
                        outcome = "timeout"
                    else:
                        t_p = extras["terminal_observations"]["policy"][0, :3].cpu().numpy()
                        t_d = float(np.linalg.norm(t_p))
                        if t_d < 5.0:
                            outcome = "koz"
                        elif t_d > 2000.0:
                            outcome = "oob"
                        elif ep_fuel >= 4.0 - 1e-9:
                            outcome = "fuel"
                        else:
                            outcome = "hull"
                    prev_ok = cur_ok
                    break
            succs.append(outcome == "success")
            kozs.append(outcome == "koz")
            oobs.append(outcome == "oob")
            drys.append(outcome == "fuel")
            hulls.append(outcome == "hull")
            tos.append(outcome == "timeout")
            fuels_all.append(ep_fuel)
            if outcome == "success":
                fuels_succ.append(ep_fuel)
                steps_succ.append(ep_len)

    res = {
        "episodes": int(episodes),
        "success_rate_pct": round(100.0 * float(np.mean(succs)), 2),
        "koz_fail_pct": round(100.0 * float(np.mean(kozs)), 2),
        "oob_fail_pct": round(100.0 * float(np.mean(oobs)), 2),
        "fuel_fail_pct": round(100.0 * float(np.mean(drys)), 2),
        "hull_fail_pct": round(100.0 * float(np.mean(hulls)), 2),
        "timeout_pct": round(100.0 * float(np.mean(tos)), 2),
        "mean_fuel_all_kg": round(float(np.mean(fuels_all)), 4),
        "mean_fuel_succ_kg": round(float(np.mean(fuels_succ)), 4) if fuels_succ else None,
        "mean_steps_succ": round(float(np.mean(steps_succ)), 1) if steps_succ else None,
    }
    return res, lats


def _benchmark_cpu_latency(variant: str | None, n_steps: int = 500) -> dict:
    """Measure single-environment (batch=1) CPU inference latency in ms/step."""
    env = ENV_REGISTRY["rendezvous"][0](num_envs=1, backend="cpu", seed=1011)
    ctrl = build_baseline("rendezvous", env, variant)
    obs = env.get_observations()
    # Warmup
    for _ in range(30):
        _ = ctrl.actions(obs)
    lats = []
    with torch.no_grad():
        for _ in range(n_steps):
            t0 = time.perf_counter()
            act = ctrl.actions(obs)
            lats.append(1000.0 * (time.perf_counter() - t0))
            obs, _, term, trunc, _ = env.step(act)
            if bool((term | trunc)[0]):
                ctrl.reset_idx(term | trunc)
    return {
        "mean_ms": round(float(np.mean(lats)), 4),
        "p95_ms": round(float(np.percentile(lats, 95)), 4),
        "n_steps": n_steps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--mpc-episodes", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1011)
    args = ap.parse_args()

    out_dir = _PAPER_DIR / "experiments" / "results" / "STAGE0-AUDIT"
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = ["nominal", "standard_dr", "nonlinear_j2", "thruster_fault", "nav_noise"]
    classical_methods = [
        ("cwh_two_impulse", None),
        ("cwh_compensated_pd", "cwh_pd"),
        ("glideslope", "glideslope"),
    ]

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "num_envs_vectorized": args.num_envs,
        "mpc_episodes": args.mpc_episodes,
        "fault_setting": "random_single_axis_loss_30_to_60_pct",
        "nav_noise_setting": "gaussian_sigma_p_0.5m_sigma_v_0.05mps",
        "latency_cpu_batch1": {},
        "results": {r: {} for r in regimes},
    }

    t_start = time.perf_counter()
    for name, var in classical_methods:
        print(f"[Latency] {name} ...", flush=True)
        report["latency_cpu_batch1"][name] = _benchmark_cpu_latency(var)
        for reg in regimes:
            print(f"[Eval] {name:20s} | {reg:15s} ...", flush=True)
            if reg == "nonlinear_j2":
                res = _eval_vectorized_j2(var, num_envs=args.num_envs, seed=args.seed)
            else:
                res = _eval_vectorized_cwh(var, reg, num_envs=args.num_envs, seed=args.seed)
            report["results"][reg][name] = res
            print(
                f"   -> succ={res['success_rate_pct']:6.2f}% | koz={res['koz_fail_pct']:5.2f}% "
                f"| oob={res['oob_fail_pct']:5.2f}% | fuel_fail={res['fuel_fail_pct']:5.2f}% "
                f"| to={res['timeout_pct']:5.2f}% | fuel={res['mean_fuel_all_kg']:.3f} kg",
                flush=True,
            )

    all_mpc_lats: list[float] = []
    for reg in regimes:
        print(f"[Eval] {'convex_mpc':20s} | {reg:15s} (n={args.mpc_episodes}) ...", flush=True)
        res, lats = _eval_convex_mpc(reg, episodes=args.mpc_episodes, seed=args.seed)
        report["results"][reg]["convex_mpc"] = res
        all_mpc_lats.extend(lats)
        print(
            f"   -> succ={res['success_rate_pct']:6.2f}% | koz={res['koz_fail_pct']:5.2f}% "
            f"| oob={res['oob_fail_pct']:5.2f}% | fuel_fail={res['fuel_fail_pct']:5.2f}% "
            f"| to={res['timeout_pct']:5.2f}% | fuel={res['mean_fuel_all_kg']:.3f} kg "
            f"| solve_mean={np.mean(lats):.2f} ms",
            flush=True,
        )

    report["latency_cpu_batch1"]["convex_mpc"] = {
        "mean_ms": round(float(np.mean(all_mpc_lats)), 3),
        "p95_ms": round(float(np.percentile(all_mpc_lats, 95)), 3),
        "n_steps": len(all_mpc_lats),
    }
    report["total_wall_s"] = round(time.perf_counter() - t_start, 1)

    json_path = out_dir / "audit_summary.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Stage 0 audit to {json_path} (wall={report['total_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
