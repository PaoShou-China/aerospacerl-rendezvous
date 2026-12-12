"""EXP-006 Supplemental Stress & Completeness Experiments for AERL-REND-2026.

Runs three reviewer-driven real experiments on disjoint test seed=2026:
  1. Mid-episode step thruster fault (50% single-axis loss injected at t=300 s and t=600 s,
     N=512 paired episodes) comparing CWH-2Impulse, CWH-PD, Glideslope, Nominal RTA-RL
     (5 seeds), and PAS-RL (5 seeds).
  2. Front-end causal 6-D CWH Kalman Filter + PAS-RL (5 seeds) under 2.0x and 3.0x extreme
     navigation noise (N=512 paired episodes).
  3. Convex-MPC on Compound OOD (20 episodes, matching Table II MPC protocol) to eliminate N/A.

Outputs:
  papers/rendezvous/experiments/results/EXP-006/exp006_summary.json
  papers/rendezvous/experiments/results/EXP-006/manifest.json
"""
from __future__ import annotations

import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PAPER_DIR = _SCRIPTS_DIR.parents[1]
_RES_DIR = _PAPER_DIR / "experiments" / "results"
_BENCH_ROOT = _PAPER_DIR.parents[1] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_BENCH_ROOT))

from environments import ENV_REGISTRY  # noqa: E402
from eval_suite import _summarize_episodes, eval_policy_on_regime, make_classical_builder, make_pas_builder  # noqa: E402
from pas_rl import PASRLConfig, ResidualActorCritic  # noqa: E402
from scripts.mpc_reference import RendezvousConvexMPC  # noqa: E402
from scripts.sim2sim_audit import MU_EARTH, R_EARTH, _lvlh_frame, _rk4_step_eci  # noqa: E402

EVAL_SEED = 2026
EVAL_ENVS = 512
SEEDS = [7, 13, 21, 42, 101]


def _load_ac(ckpt_path: Path, dev: torch.device) -> ResidualActorCritic:
    ac = ResidualActorCritic().to(dev)
    sd = torch.load(ckpt_path, map_location=dev, weights_only=False)
    ac.load_state_dict(sd["actor_critic"] if isinstance(sd, dict) and "actor_critic" in sd else sd)
    ac.eval()
    return ac


def eval_mid_episode_step_fault(
    policy_builder,
    fault_step: int,
    loss_frac: float = 0.50,
    num_envs: int = EVAL_ENVS,
    seed: int = EVAL_SEED,
) -> dict:
    """Evaluate policy when a 50% single-axis fault strikes abruptly at step `fault_step`."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "gpu" if torch.cuda.is_available() else "cpu"
    env = ENV_REGISTRY["rendezvous"][0](num_envs=num_envs, backend=backend, seed=seed, domain_randomize=True)
    act_fn, reset_fn, stats_fn = policy_builder(env, num_envs)
    gen = torch.Generator(device=dev).manual_seed(seed + 9001 + fault_step)
    fault_axis = torch.randint(0, 3, (num_envs,), generator=gen, device=dev)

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
        for step in range(env.max_steps + 2):
            if finished.all():
                break
            o_in = obs["policy"].clone()
            act = act_fn(o_in).clamp(-1.0, 1.0)
            act_applied = act.clone()
            if step >= fault_step:
                act_applied[torch.arange(num_envs, device=dev), fault_axis] *= (1.0 - loss_frac)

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
                prev_succ = cur_succ.clone()
                finished |= newly_done

    return _summarize_episodes(
        ep_success.cpu().numpy().astype(np.float64),
        ep_koz.cpu().numpy().astype(np.float64),
        ep_oob.cpu().numpy().astype(np.float64),
        ep_dry.cpu().numpy().astype(np.float64),
        ep_hull.cpu().numpy().astype(np.float64),
        ep_to.cpu().numpy().astype(np.float64),
        fuel.cpu().numpy(),
        steps.cpu().numpy().astype(np.float64),
        ep_term_r.cpu().numpy(),
        ep_term_v.cpu().numpy(),
        shield_rate_pct=stats_fn(),
    )


def make_kf_pas_builder(cfg: PASRLConfig, ac: ResidualActorCritic, sigma_p: float, sigma_v: float):
    """Causal 6-D discrete CWH Kalman filter front-end wrapping PAS-RL (uses nominal CWH only)."""
    base_builder = make_pas_builder(cfg, ac=ac)

    def _build(env, num_envs: int):
        act_base, reset_base, stats_base = base_builder(env, num_envs)
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        n = 1.1314e-3
        dt = 1.0
        # Discrete CWH state transition (1-step symplectic Euler)
        F = torch.eye(6, device=dev, dtype=torch.float32)
        F[3, 0] = 3.0 * n * n * dt
        F[3, 4] = 2.0 * n * dt
        F[4, 3] = -2.0 * n * dt
        F[5, 2] = -n * n * dt
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # B matrix for nominal a_nom = 0.02 m/s^2
        a_nom = 0.02
        B = torch.zeros((6, 3), device=dev, dtype=torch.float32)
        B[3, 0] = a_nom * dt
        B[4, 1] = a_nom * dt
        B[5, 2] = a_nom * dt
        B[0, 0] = a_nom * dt * dt
        B[1, 1] = a_nom * dt * dt
        B[2, 2] = a_nom * dt * dt

        Q = torch.diag(torch.tensor([1e-4, 1e-4, 1e-4, 4e-5, 4e-5, 4e-5], device=dev, dtype=torch.float32))
        R = torch.diag(torch.tensor([sigma_p**2]*3 + [sigma_v**2]*3, device=dev, dtype=torch.float32))
        I6 = torch.eye(6, device=dev, dtype=torch.float32)

        x_hat = torch.zeros((num_envs, 6), device=dev, dtype=torch.float32)
        P = torch.zeros((6, 6), device=dev, dtype=torch.float32)
        u_prev = torch.zeros((num_envs, 3), device=dev, dtype=torch.float32)
        inited = [False]

        def _reset(mask: torch.Tensor):
            reset_base(mask)
            P.copy_(R)
            u_prev.zero_()
            inited[0] = False

        def _act(obs_pv: torch.Tensor) -> torch.Tensor:
            nonlocal x_hat, P
            z = obs_pv[:, :6].to(dev, dtype=torch.float32)
            if not inited[0]:
                x_hat = z.clone()
                P = R.clone()
                inited[0] = True
            else:
                x_pred = x_hat @ F.T + u_prev @ B.T
                P_pred = F @ P @ F.T + Q
                S = P_pred + R
                K = torch.linalg.solve(S, P_pred).T
                x_hat = x_pred + (z - x_pred) @ K.T
                P = (I6 - K) @ P_pred
            u = act_base(x_hat)
            u_prev.copy_(u)
            return u

        return _act, _reset, stats_base

    return _build


def eval_convex_mpc_compound_ood(num_eps: int = 20, seed: int = EVAL_SEED) -> dict:
    """Evaluate benchmark Convex-MPC on Compound OOD (20 episodes, same seed protocol)."""
    dev = torch.device("cpu")
    mpc = RendezvousConvexMPC()
    gen = torch.Generator(device=dev).manual_seed(seed + 1337)
    mass = 500.0 * (0.90 + 0.20 * torch.rand((num_eps,), generator=gen, dtype=torch.float64))
    f_max = 10.0 * (0.90 + 0.20 * torch.rand((num_eps,), generator=gen, dtype=torch.float64))
    isp = 300.0 * (0.95 + 0.10 * torch.rand((num_eps,), generator=gen, dtype=torch.float64))
    act_scale = torch.ones((num_eps, 3), dtype=torch.float64)
    fault_axis = torch.randint(0, 3, (num_eps,), generator=gen)
    eff = 0.40 + 0.30 * torch.rand((num_eps,), generator=gen, dtype=torch.float64)
    act_scale[torch.arange(num_eps), fault_axis] = eff

    r0_orb = R_EARTH + 400e3
    v0_orb = math.sqrt(MU_EARTH / r0_orb)
    inc = math.radians(51.6)
    rt = torch.tensor([r0_orb, 0.0, 0.0], dtype=torch.float64).expand(num_eps, 3).clone()
    vt = torch.tensor([0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)], dtype=torch.float64).expand(num_eps, 3).clone()

    d0 = 1000.0 + 500.0 * torch.rand((num_eps,), generator=gen, dtype=torch.float64)
    u_dir = torch.randn((num_eps, 3), generator=gen, dtype=torch.float64)
    u_dir = u_dir / torch.linalg.norm(u_dir, dim=-1, keepdim=True).clamp(min=1e-9)
    p_init = u_dir * d0.unsqueeze(-1)
    v_mag = torch.rand((num_eps,), generator=gen, dtype=torch.float64)
    v_dir = torch.randn((num_eps, 3), generator=gen, dtype=torch.float64)
    v_dir = v_dir / torch.linalg.norm(v_dir, dim=-1, keepdim=True).clamp(min=1e-9)
    v_init = v_dir * v_mag.unsqueeze(-1)

    succ = np.zeros(num_eps)
    koz = np.zeros(num_eps)
    to = np.zeros(num_eps)
    fuel = np.zeros(num_eps)

    for i in range(num_eps):
        r_t = rt[i:i+1].clone()
        v_t = vt[i:i+1].clone()
        r_h, t_h, h_h, omega_i = _lvlh_frame(r_t, v_t)
        R_lvlh = torch.stack([r_h, t_h, h_h], dim=1)
        r_c = r_t + torch.einsum("bij,bj->bi", R_lvlh.transpose(-1, -2), p_init[i:i+1])
        v_rel_eci = torch.einsum("bij,bj->bi", R_lvlh.transpose(-1, -2), v_init[i:i+1]) + torch.cross(omega_i, r_c - r_t, dim=-1)
        v_c = v_t + v_rel_eci
        f_used = 0.0
        for step in range(1000):
            r_h, t_h, h_h, om = _lvlh_frame(r_t, v_t)
            R_l = torch.stack([r_h, t_h, h_h], dim=1)
            dp = r_c - r_t
            dv = v_c - v_t
            p_l = torch.einsum("bij,bj->bi", R_l, dp)
            v_l = torch.einsum("bij,bj->bi", R_l, dv - torch.cross(om, dp, dim=-1))
            obs_np = np.concatenate([
                p_l[0].numpy() + np.random.default_rng(seed + i * 1000 + step).normal(0, 0.5, 3),
                v_l[0].numpy() + np.random.default_rng(seed + i * 1000 + step + 500000).normal(0, 0.05, 3),
            ])
            u_np, _ = mpc.solve_action(obs_np)
            u_t = torch.tensor(u_np, dtype=torch.float64).unsqueeze(0).clamp(-1.0, 1.0)
            F_lvlh = f_max[i] * act_scale[i:i+1] * u_t
            a_eci = torch.einsum("bij,bj->bi", R_l.transpose(-1, -2), F_lvlh / mass[i])
            r_t, v_t = _rk4_step_eci(r_t, v_t, torch.zeros_like(a_eci), 1.0)
            r_c, v_c = _rk4_step_eci(r_c, v_c, a_eci, 1.0)
            f_used += float(torch.linalg.norm(F_lvlh)) / float(isp[i] * 9.80665)

            r_h2, t_h2, h_h2, om2 = _lvlh_frame(r_t, v_t)
            R_l2 = torch.stack([r_h2, t_h2, h_h2], dim=1)
            dp2 = r_c - r_t
            dv2 = v_c - v_t
            r_now = float(torch.linalg.norm(dp2))
            v_now = float(torch.linalg.norm(torch.einsum("bij,bj->bi", R_l2, dv2 - torch.cross(om2, dp2, dim=-1))))
            if r_now < 5.0:
                koz[i] = 1.0
                break
            if r_now > 5000.0 or f_used >= 4.0:
                break
            if r_now < 10.0 and v_now < 0.5:
                succ[i] = 1.0
                break
        else:
            to[i] = 1.0
        fuel[i] = f_used

    return {
        "episodes": num_eps,
        "success_rate_pct": round(100.0 * float(succ.mean()), 2),
        "koz_fail_pct": round(100.0 * float(koz.mean()), 2),
        "timeout_pct": round(100.0 * float(to.mean()), 2),
        "mean_fuel_all_kg": round(float(fuel.mean()), 4),
        "std_fuel_all_kg": round(float(fuel.std()), 4),
    }


def main():
    t0 = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = _RES_DIR / "EXP-006"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"mid_episode_step_fault": {}, "kf_extreme_noise": {}, "convex_mpc_compound_ood": {}}

    # 1. Mid-episode step faults (t=300 s and t=600 s, 50% single-axis loss)
    print("=== [1/3] Mid-Episode Step Fault (50% loss at t=300 s & t=600 s) ===", flush=True)
    for t_f in (300, 600):
        key = f"t{t_f}_50pct"
        summary["mid_episode_step_fault"][key] = {}
        for name, b in [
            ("cwh_two_impulse", make_classical_builder(None)),
            ("cwh_compensated_pd", make_classical_builder("cwh_pd")),
            ("glideslope", make_classical_builder("glideslope")),
        ]:
            s = eval_mid_episode_step_fault(b, fault_step=t_f, loss_frac=0.50)
            summary["mid_episode_step_fault"][key][name] = s
            print(f"  [{key} | {name:18s}] succ={s['success_rate_pct']:6.2f}% | koz={s['koz_fail_pct']:5.2f}% | fuel={s['mean_fuel_all_kg']:.3f}±{s['std_fuel_all_kg']:.3f}", flush=True)

        for vname, folder, cfg in [
            ("nominal_rta_rl", "EXP-003/no_adapt_seed", PASRLConfig(use_adaptation=False)),
            ("pas_rl", "EXP-002/full_seed", PASRLConfig()),
        ]:
            per_seed = []
            for sd in SEEDS:
                ac = _load_ac(_RES_DIR / f"{folder}{sd}" / "checkpoint.pt", dev)
                s = eval_mid_episode_step_fault(make_pas_builder(cfg, ac=ac), fault_step=t_f, loss_frac=0.50)
                per_seed.append(s)
            agg = {
                "success_mean": round(float(np.mean([x["success_rate_pct"] for x in per_seed])), 2),
                "success_std": round(float(np.std([x["success_rate_pct"] for x in per_seed])), 2),
                "koz_mean": round(float(np.mean([x["koz_fail_pct"] for x in per_seed])), 2),
                "fuel_mean": round(float(np.mean([x["mean_fuel_all_kg"] for x in per_seed])), 4),
                "fuel_std": round(float(np.mean([x["std_fuel_all_kg"] for x in per_seed])), 4),
            }
            summary["mid_episode_step_fault"][key][vname] = agg
            print(f"  [{key} | {vname:18s}] succ={agg['success_mean']:6.2f}±{agg['success_std']:.2f}% | koz={agg['koz_mean']:5.2f}% | fuel={agg['fuel_mean']:.3f}", flush=True)

    # 2. Front-end Linear CWH Kalman Filter + PAS-RL on 2.0x and 3.0x extreme noise
    print("\n=== [2/3] Front-End Kalman Filter + PAS-RL under 2.0x & 3.0x Noise ===", flush=True)
    for sc in (2.0, 3.0):
        sp, sv = 0.5 * sc, 0.05 * sc
        per_seed = []
        for sd in SEEDS:
            ac = _load_ac(_RES_DIR / f"EXP-002/full_seed{sd}" / "checkpoint.pt", dev)
            s, _ = eval_policy_on_regime(
                make_kf_pas_builder(PASRLConfig(), ac=ac, sigma_p=sp, sigma_v=sv),
                "nav_noise", num_envs=EVAL_ENVS, seed=EVAL_SEED, sigma_p=sp, sigma_v=sv,
            )
            per_seed.append(s)
        agg = {
            "success_mean": round(float(np.mean([x["success_rate_pct"] for x in per_seed])), 2),
            "success_std": round(float(np.std([x["success_rate_pct"] for x in per_seed])), 2),
            "koz_mean": round(float(np.mean([x["koz_fail_pct"] for x in per_seed])), 2),
            "fuel_mean": round(float(np.mean([x["mean_fuel_all_kg"] for x in per_seed])), 4),
            "fuel_std": round(float(np.mean([x["std_fuel_all_kg"] for x in per_seed])), 4),
        }
        summary["kf_extreme_noise"][f"scale_{sc:.1f}x"] = agg
        print(f"  [KF+PAS-RL | {sc:.1f}x noise] succ={agg['success_mean']:6.2f}±{agg['success_std']:.2f}% | koz={agg['koz_mean']:5.2f}% | fuel={agg['fuel_mean']:.3f}", flush=True)

    # 3. Convex-MPC on Compound OOD (20 episodes)
    print("\n=== [3/3] Convex-MPC on Compound OOD (20 episodes) ===", flush=True)
    mpc_s = eval_convex_mpc_compound_ood(num_eps=20, seed=EVAL_SEED)
    summary["convex_mpc_compound_ood"] = mpc_s
    print(f"  [Convex-MPC | compound_ood] succ={mpc_s['success_rate_pct']:.2f}% | koz={mpc_s['koz_fail_pct']:.2f}% | fuel={mpc_s['mean_fuel_all_kg']:.3f}±{mpc_s['std_fuel_all_kg']:.3f}", flush=True)

    (out_dir / "exp006_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps({
        "project_id": "AERL-REND-2026",
        "exp_id": "EXP-006",
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "eval_seed": EVAL_SEED,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }, indent=2), encoding="utf-8")
    print(f"\nEXP-006 completed in {time.perf_counter() - t0:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
