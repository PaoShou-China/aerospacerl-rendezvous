"""Unified 6-Regime Paired Evaluation Suite for AERL-REND-2026.

Evaluates any policy/controller across 6 paired regimes (strictly disjoint test seed):
  1. nominal          : SpaceRendezvousEnv(domain_randomize=False)
  2. standard_dr      : SpaceRendezvousEnv(domain_randomize=True)
  3. nonlinear_j2     : Zero-shot ECI Two-Body + J2 RK4 (400 km, inc=51.6 deg)
  4. thruster_fault   : Random single-axis 30%-60% thrust loss
  5. nav_noise        : Additive Gaussian obs noise (sigma_p=0.5 m, sigma_v=0.05 m/s)
  6. compound_ood     : Zero-shot ECI Two-Body + J2 + Standard DR + 30%-60% Fault + Nav Noise

Returns both summary metrics and per-episode arrays (fuel, terminal range/speed,
outcome codes) for Raincloud plotting and paired Wilcoxon signed-rank tests.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PAPER_DIR = _SCRIPTS_DIR.parents[1]
_BENCH_ROOT = _PAPER_DIR.parents[1] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_BENCH_ROOT))

from algorithms.baselines.baselines import build_baseline  # noqa: E402
from environments import ENV_REGISTRY  # noqa: E402
from pas_rl import PASRLConfig, PASRLController, ResidualActorCritic  # noqa: E402
from scripts.sim2sim_audit import MU_EARTH, R_EARTH, _lvlh_frame, _rk4_step_eci  # noqa: E402


ALL_REGIMES = [
    "nominal",
    "standard_dr",
    "nonlinear_j2",
    "thruster_fault",
    "nav_noise",
    "compound_ood",
]


def _summarize_episodes(
    ep_success: np.ndarray,
    ep_koz: np.ndarray,
    ep_oob: np.ndarray,
    ep_dry: np.ndarray,
    ep_hull: np.ndarray,
    ep_to: np.ndarray,
    ep_fuel: np.ndarray,
    ep_steps: np.ndarray,
    ep_term_r: np.ndarray,
    ep_term_v: np.ndarray,
    shield_rate_pct: float = 0.0,
) -> dict:
    succ_m = ep_success.astype(bool)
    return {
        "episodes": int(len(ep_success)),
        "success_rate_pct": round(100.0 * float(ep_success.mean()), 2),
        "koz_fail_pct": round(100.0 * float(ep_koz.mean()), 2),
        "oob_fail_pct": round(100.0 * float(ep_oob.mean()), 2),
        "fuel_fail_pct": round(100.0 * float(ep_dry.mean()), 2),
        "hull_fail_pct": round(100.0 * float(ep_hull.mean()), 2),
        "timeout_pct": round(100.0 * float(ep_to.mean()), 2),
        "mean_fuel_all_kg": round(float(ep_fuel.mean()), 4),
        "std_fuel_all_kg": round(float(ep_fuel.std()), 4),
        "mean_fuel_succ_kg": round(float(ep_fuel[succ_m].mean()), 4) if succ_m.any() else None,
        "mean_steps_succ": round(float(ep_steps[succ_m].mean()), 1) if succ_m.any() else None,
        "mean_term_r_succ_m": round(float(ep_term_r[succ_m].mean()), 3) if succ_m.any() else None,
        "mean_term_v_succ_mps": round(float(ep_term_v[succ_m].mean()), 4) if succ_m.any() else None,
        "shield_intervention_pct": round(shield_rate_pct, 3),
    }


def eval_policy_on_regime(
    policy_builder,
    regime: str,
    num_envs: int = 512,
    seed: int = 2026,
    fault_loss_range: tuple[float, float] = (0.30, 0.60),
    sigma_p: float = 0.5,
    sigma_v: float = 0.05,
    return_arrays: bool = False,
) -> tuple[dict, dict | None]:
    """Evaluate any policy_builder(env_or_dev, num_envs) -> (act_fn(obs_pv), reset_fn(mask), stats_fn)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "gpu" if torch.cuda.is_available() else "cpu"

    if regime in ("nonlinear_j2", "compound_ood"):
        dummy_env = ENV_REGISTRY["rendezvous"][0](num_envs=num_envs, backend=backend, seed=seed)
        act_fn, reset_fn, stats_fn = policy_builder(dummy_env, num_envs)
        del dummy_env

        gen = torch.Generator(device=dev).manual_seed(seed + 1337)
        if regime == "compound_ood":
            mass = 500.0 * (0.90 + 0.20 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
            f_max = 10.0 * (0.90 + 0.20 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
            isp = 300.0 * (0.95 + 0.10 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
            act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float64)
            fault_axis = torch.randint(0, 3, (num_envs,), generator=gen, device=dev)
            lo_e, hi_e = 1.0 - fault_loss_range[1], 1.0 - fault_loss_range[0]
            eff = lo_e + (hi_e - lo_e) * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64)
            act_scale[torch.arange(num_envs, device=dev), fault_axis] = eff
            use_noise = True
        else:
            mass = torch.full((num_envs,), 500.0, device=dev, dtype=torch.float64)
            f_max = torch.full((num_envs,), 10.0, device=dev, dtype=torch.float64)
            isp = torch.full((num_envs,), 300.0, device=dev, dtype=torch.float64)
            act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float64)
            use_noise = False
        isp_g0 = isp * 9.80665

        r0_orb = R_EARTH + 400e3
        v0_orb = math.sqrt(MU_EARTH / r0_orb)
        inc = math.radians(51.6)
        rt = torch.tensor([r0_orb, 0.0, 0.0], dtype=torch.float64, device=dev).expand(num_envs, 3).clone()
        vt = torch.tensor([0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)], dtype=torch.float64, device=dev).expand(num_envs, 3).clone()

        dir_p = torch.randn((num_envs, 3), generator=gen, device=dev, dtype=torch.float64)
        dir_p = dir_p / dir_p.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        p_lvlh = dir_p * (1000.0 + 500.0 * torch.rand((num_envs, 1), generator=gen, device=dev, dtype=torch.float64))
        dir_v = torch.randn((num_envs, 3), generator=gen, device=dev, dtype=torch.float64)
        dir_v = dir_v / dir_v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        v_lvlh = dir_v * (1.0 * torch.rand((num_envs, 1), generator=gen, device=dev, dtype=torch.float64))

        r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
        d_r = p_lvlh[:, 0:1] * r_hat + p_lvlh[:, 1:2] * t_hat + p_lvlh[:, 2:3] * h_hat
        d_v = v_lvlh[:, 0:1] * r_hat + v_lvlh[:, 1:2] * t_hat + v_lvlh[:, 2:3] * h_hat + torch.cross(omega, d_r, dim=-1)
        rc, vc = rt + d_r, vt + d_v

        fuel = torch.zeros(num_envs, dtype=torch.float64, device=dev)
        steps = torch.zeros(num_envs, dtype=torch.long, device=dev)
        active = torch.ones(num_envs, dtype=torch.bool, device=dev)
        ep_success = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_koz = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_oob = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_dry = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_hull = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_term_r = torch.zeros(num_envs, dtype=torch.float64, device=dev)
        ep_term_v = torch.zeros(num_envs, dtype=torch.float64, device=dev)
        zero_acc = torch.zeros_like(rt)

        with torch.no_grad():
            for _ in range(1000):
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
                if use_noise:
                    noise = torch.empty_like(obs)
                    noise[:, :3] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_p
                    noise[:, 3:6] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_v
                    obs_in = obs + noise
                else:
                    obs_in = obs

                act = act_fn(obs_in).clamp(-1.0, 1.0).to(torch.float64)
                f_lvlh = (act * act_scale) * f_max[:, None]
                a_lvlh = f_lvlh / mass[:, None]
                a_eci = a_lvlh[:, 0:1] * r_hat + a_lvlh[:, 1:2] * t_hat + a_lvlh[:, 2:3] * h_hat
                for _sub in range(2):
                    rt_n, vt_n = _rk4_step_eci(rt, vt, zero_acc, 0.5)
                    rc_n, vc_n = _rk4_step_eci(rc, vc, a_eci, 0.5)
                    rt = torch.where(active.unsqueeze(-1), rt_n, rt)
                    vt = torch.where(active.unsqueeze(-1), vt_n, vt)
                    rc = torch.where(active.unsqueeze(-1), rc_n, rc)
                    vc = torch.where(active.unsqueeze(-1), vc_n, vc)

                fuel = torch.where(active, fuel + f_lvlh.norm(dim=-1) / isp_g0, fuel)
                steps = torch.where(active, steps + 1, steps)

                dist = (rc - rt).norm(dim=-1)
                r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
                vel = ((vc - vt) - torch.cross(omega, rc - rt, dim=-1)).norm(dim=-1)
                koz = active & (dist < 5.0)
                oob = active & (dist > 2000.0) & ~koz
                dry = active & (fuel >= 4.0) & ~koz & ~oob
                viol = koz | oob | dry
                succ = active & ~viol & (dist >= 5.0) & (dist < 10.0) & (vel < 0.5)
                ended = viol | succ

                ep_koz |= koz
                ep_oob |= oob
                ep_dry |= dry
                ep_success |= succ
                ep_term_r = torch.where(ended, dist, ep_term_r)
                ep_term_v = torch.where(ended, vel, ep_term_v)
                active = active & ~ended

        ep_to = active
        ep_term_r = torch.where(ep_to, (rc - rt).norm(dim=-1), ep_term_r)
        r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
        ep_term_v = torch.where(ep_to, ((vc - vt) - torch.cross(omega, rc - rt, dim=-1)).norm(dim=-1), ep_term_v)
        shield_pct = stats_fn()
    else:
        domain_randomize = (regime == "standard_dr")
        env = ENV_REGISTRY["rendezvous"][0](
            num_envs=num_envs, backend=backend, seed=seed, domain_randomize=domain_randomize
        )
        act_fn, reset_fn, stats_fn = policy_builder(env, num_envs)
        gen = torch.Generator(device=dev).manual_seed(seed + 7919)

        act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float32)
        if regime == "thruster_fault":
            fault_axis = torch.randint(0, 3, (num_envs,), generator=gen, device=dev)
            lo_e, hi_e = 1.0 - fault_loss_range[1], 1.0 - fault_loss_range[0]
            eff = lo_e + (hi_e - lo_e) * torch.rand((num_envs,), generator=gen, device=dev)
            act_scale[torch.arange(num_envs, device=dev), fault_axis] = eff

        obs = env.get_observations()
        finished = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_success = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_koz = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_oob = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_dry = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_hull = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        ep_to = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        fuel = torch.zeros(num_envs, dtype=torch.float64, device=dev)
        steps = torch.zeros(num_envs, dtype=torch.long, device=dev)
        ep_term_r = torch.zeros(num_envs, dtype=torch.float64, device=dev)
        ep_term_v = torch.zeros(num_envs, dtype=torch.float64, device=dev)

        prev_succ = env.completed_successes.clone()
        g0 = float(env.g0)
        dt = float(env.dt)

        with torch.no_grad():
            for _ in range(env.max_steps + 2):
                if finished.all():
                    break
                o_raw = obs["policy"].clone()
                if regime == "nav_noise":
                    noise = torch.empty_like(o_raw)
                    noise[:, :3] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_p
                    noise[:, 3:6] = torch.randn((num_envs, 3), generator=gen, device=dev) * sigma_v
                    o_in = o_raw + noise
                else:
                    o_in = o_raw

                act = act_fn(o_in).clamp(-1.0, 1.0)
                act_applied = act * act_scale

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

                fuel = torch.where(still_active, fuel + df, fuel)
                steps = torch.where(still_active, steps + 1, steps)

                if newly_done.any():
                    cur_succ = env.completed_successes
                    is_succ = (cur_succ > prev_succ) & newly_done
                    is_to = extras["time_outs"] & newly_done
                    is_fail = term & newly_done

                    term_obs = extras["terminal_observations"]["policy"].to(torch.float64)
                    t_dist = term_obs[:, :3].norm(dim=-1)
                    t_vel = term_obs[:, 3:6].norm(dim=-1)
                    is_koz = is_fail & (t_dist < 5.0)
                    is_oob = is_fail & (t_dist > 2000.0) & ~is_koz
                    is_dry = is_fail & (fuel >= 4.0 - 1e-9) & ~is_koz & ~is_oob
                    is_hull = is_fail & ~is_koz & ~is_oob & ~is_dry

                    ep_success |= is_succ
                    ep_to |= is_to
                    ep_koz |= is_koz
                    ep_oob |= is_oob
                    ep_dry |= is_dry
                    ep_hull |= is_hull
                    ep_term_r = torch.where(newly_done, t_dist, ep_term_r)
                    ep_term_v = torch.where(newly_done, t_vel, ep_term_v)
                    finished |= newly_done

                prev_succ = env.completed_successes.clone()
                if done.any():
                    reset_fn(done)

        shield_pct = stats_fn()
        del env

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    s_np = ep_success.cpu().numpy()
    k_np = ep_koz.cpu().numpy()
    o_np = ep_oob.cpu().numpy()
    d_np = ep_dry.cpu().numpy()
    h_np = ep_hull.cpu().numpy()
    t_np = ep_to.cpu().numpy()
    f_np = fuel.cpu().numpy()
    st_np = steps.cpu().numpy()
    tr_np = ep_term_r.cpu().numpy()
    tv_np = ep_term_v.cpu().numpy()

    summary = _summarize_episodes(s_np, k_np, o_np, d_np, h_np, t_np, f_np, st_np, tr_np, tv_np, shield_pct)
    arrays = (
        {
            "success": s_np.astype(np.uint8),
            "koz": k_np.astype(np.uint8),
            "fuel_kg": f_np.astype(np.float32),
            "steps": st_np.astype(np.int32),
            "term_r_m": tr_np.astype(np.float32),
            "term_v_mps": tv_np.astype(np.float32),
        }
        if return_arrays
        else None
    )
    return summary, arrays


def make_pas_builder(cfg: PASRLConfig, ac: ResidualActorCritic | None = None):
    def _builder(env, num_envs: int):
        dev = torch.device(env.device)
        ac_dev = ac.to(dev).eval() if ac is not None else None
        ctrl = PASRLController(num_envs, dev, cfg, ac_dev)
        return (
            lambda o: ctrl.act(o, deterministic=True)[0],
            ctrl.reset_idx,
            lambda: 100.0 * ctrl.total_interventions / max(ctrl.total_steps, 1),
        )
    return _builder


def make_classical_builder(variant: str | None):
    def _builder(env, num_envs: int):
        ctrl = build_baseline("rendezvous", env, variant)
        return (
            lambda o: ctrl.actions({"policy": o}),
            ctrl.reset_idx,
            lambda: 0.0,
        )
    return _builder


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="pas_no_rl", choices=["pas_no_rl", "cwh_two_impulse", "cwh_pd", "glideslope"])
    ap.add_argument("--num-envs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if args.mode == "pas_no_rl":
        builder = make_pas_builder(PASRLConfig(), ac=None)
    elif args.mode == "cwh_two_impulse":
        builder = make_classical_builder(None)
    else:
        builder = make_classical_builder(args.mode)

    out = {}
    for reg in ALL_REGIMES:
        s, _ = eval_policy_on_regime(builder, reg, num_envs=args.num_envs, seed=args.seed)
        out[reg] = s
        print(
            f"[{args.mode:15s} | {reg:15s}] succ={s['success_rate_pct']:6.2f}% | "
            f"koz={s['koz_fail_pct']:5.2f}% | to={s['timeout_pct']:5.2f}% | "
            f"fuel={s['mean_fuel_all_kg']:.4f} kg | shield={s['shield_intervention_pct']:.2f}%",
            flush=True,
        )
