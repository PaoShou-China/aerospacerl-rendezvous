"""Fast Vectorized GPU PPO Trainer for PAS-RL and Ablations (AERL-REND-2026).

Supports:
  --variant full         : PAS-RL (RADE + Analytical Adaptive CWH + Residual PPO + DT-BCBF)
  --variant no_adapt     : w/o Online Adaptation
  --variant no_shield    : w/o Safety Shield
  --variant no_prior     : w/o Physics Prior (Scratch RL + DT-BCBF)
  --variant ppo_scratch  : Pure PPO-Scratch (no prior, no adaptation, no shield)

Saves immutable run artifacts under:
  papers/rendezvous/experiments/results/<exp_id>/<run_id>/
    - manifest.json
    - learning_curve.json
    - checkpoint.pt
    - eval_summary.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PAPER_DIR = _SCRIPTS_DIR.parents[1]
_BENCH_ROOT = _PAPER_DIR.parents[1] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_SCRIPTS_DIR))
sys.path.insert(0, str(_BENCH_ROOT))

from environments import ENV_REGISTRY  # noqa: E402
from eval_suite import ALL_REGIMES, eval_policy_on_regime, make_pas_builder  # noqa: E402
from pas_rl import (  # noqa: E402
    AnalyticalAdaptiveCWHPrior,
    DTBCBFSafetyFilter,
    OnlineAuthorityEstimator,
    PASRLConfig,
    ResidualActorCritic,
    build_policy_features,
    combine_prior_and_residual,
)


def make_variant_config(variant: str) -> PASRLConfig:
    if variant == "full":
        return PASRLConfig(use_adaptation=True, use_safety_shield=True, use_physics_prior=True)
    if variant == "no_adapt":
        return PASRLConfig(use_adaptation=False, use_safety_shield=True, use_physics_prior=True)
    if variant == "no_shield":
        return PASRLConfig(use_adaptation=True, use_safety_shield=False, use_physics_prior=True)
    if variant == "no_prior":
        return PASRLConfig(use_adaptation=True, use_safety_shield=True, use_physics_prior=False, rho_res=1.0)
    if variant == "ppo_scratch":
        return PASRLConfig(use_adaptation=False, use_safety_shield=False, use_physics_prior=False, rho_res=1.0)
    raise ValueError(f"Unknown variant: {variant}")


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backend = "gpu" if torch.cuda.is_available() else "cpu"

    cfg = make_variant_config(args.variant)
    num_envs = args.num_envs
    rollout_steps = args.rollout_steps
    total_updates = args.updates
    total_env_steps = num_envs * rollout_steps * total_updates

    run_id = f"{args.variant}_seed{args.seed}"
    run_dir = _PAPER_DIR / "experiments" / "results" / args.exp_id / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    env = ENV_REGISTRY["rendezvous"][0](
        num_envs=num_envs, backend=backend, seed=args.seed, domain_randomize=True
    )
    rade = OnlineAuthorityEstimator(num_envs, dev, cfg)
    prior = AnalyticalAdaptiveCWHPrior(num_envs, dev, cfg)
    shield = DTBCBFSafetyFilter(cfg)

    init_log_std = -1.6 if cfg.use_physics_prior else -0.5
    ac = ResidualActorCritic(obs_dim=16, act_dim=4, hidden_dim=cfg.hidden_dim, init_log_std=init_log_std).to(dev)
    if not cfg.use_physics_prior:
        # Standard orthogonal init for scratch RL policies
        nn.init.orthogonal_(ac.actor_mean.weight, gain=0.01)

    opt = torch.optim.AdamW(ac.parameters(), lr=args.lr, eps=1e-5, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_updates, eta_min=args.lr * 0.1)

    gen = torch.Generator(device=dev).manual_seed(args.seed + 99991)
    act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float32)
    noise_p_std = torch.zeros((num_envs, 1), device=dev, dtype=torch.float32)
    noise_v_std = torch.zeros((num_envs, 1), device=dev, dtype=torch.float32)

    def _resample_aug(mask: torch.Tensor):
        if not mask.any():
            return
        idx = torch.where(mask)[0]
        n_m = idx.shape[0]
        # Reset scales to 1
        act_scale[idx] = 1.0
        # 50% of training episodes receive single-axis 0%-55% thruster loss (held-out: 60%-65% + J2)
        has_fault = torch.rand((n_m,), generator=gen, device=dev) < 0.50
        if has_fault.any():
            f_idx = idx[has_fault]
            f_ax = torch.randint(0, 3, (f_idx.shape[0],), generator=gen, device=dev)
            eff = 0.45 + 0.55 * torch.rand((f_idx.shape[0],), generator=gen, device=dev)
            act_scale[f_idx, f_ax] = eff
        # 50% of training episodes receive Gaussian nav noise (up to 0.5 m, 0.05 m/s)
        has_noise = (torch.rand((n_m,), generator=gen, device=dev) < 0.50).float().unsqueeze(-1)
        noise_p_std[idx] = has_noise * (0.5 * torch.rand((n_m, 1), generator=gen, device=dev))
        noise_v_std[idx] = has_noise * (0.05 * torch.rand((n_m, 1), generator=gen, device=dev))

    _resample_aug(torch.ones(num_envs, dtype=torch.bool, device=dev))

    # Rollout storage (explicitly cloned tensors!)
    buf_z = torch.zeros((rollout_steps, num_envs, 16), device=dev, dtype=torch.float32)
    buf_act = torch.zeros((rollout_steps, num_envs, 4), device=dev, dtype=torch.float32)
    buf_logp = torch.zeros((rollout_steps, num_envs), device=dev, dtype=torch.float32)
    buf_rew = torch.zeros((rollout_steps, num_envs), device=dev, dtype=torch.float32)
    buf_done = torch.zeros((rollout_steps, num_envs), device=dev, dtype=torch.float32)
    buf_val = torch.zeros((rollout_steps, num_envs), device=dev, dtype=torch.float32)

    obs = env.get_observations()
    t0_wall = time.perf_counter()
    curve = []
    fuel_weight = args.fuel_weight if cfg.use_physics_prior else 0.0

    prev_ep_cnt = env.completed_episodes.sum().item()
    prev_succ_cnt = env.completed_successes.sum().item()

    for upd in range(1, total_updates + 1):
        ac.eval()
        ep_u_norm_sum = 0.0
        for step in range(rollout_steps):
            o_raw = obs["policy"].clone()
            n_p = torch.randn((num_envs, 3), generator=gen, device=dev) * noise_p_std
            n_v = torch.randn((num_envs, 3), generator=gen, device=dev) * noise_v_std
            o_in = o_raw + torch.cat([n_p, n_v], dim=-1)

            with torch.no_grad():
                a_eff, d_est = rade.update(o_in)
                u_prior = prior.actions(o_in, a_eff, d_est)
                z = build_policy_features(o_in, a_eff, d_est, u_prior, cfg.a_nom)
                raw_act, logp, _, val = ac.get_action_and_value(z)
                u_des = combine_prior_and_residual(u_prior, raw_act, cfg)
                u_safe, _ = shield.filter_action(o_in, u_des, a_eff, d_est)
                rade.record_action(u_safe)

            act_applied = u_safe * act_scale
            obs, rew_env, term, trunc, _ = env.step(act_applied)

            # True termination vs timeout truncation (critical bugfix: true_done = term & ~trunc)
            true_done = term & ~trunc
            done_any = term | trunc

            # Fuel-economy training reward shaping (benchmark eval uses untouched metrics)
            u_norm = u_safe.norm(dim=-1)
            r_train = rew_env - fuel_weight * u_norm
            ep_u_norm_sum += float(u_norm.mean().item())

            buf_z[step] = z.clone()
            buf_act[step] = raw_act.clone()
            buf_logp[step] = logp.clone()
            buf_rew[step] = r_train.clone()
            buf_done[step] = true_done.float()
            buf_val[step] = val.clone()

            if done_any.any():
                rade.reset_idx(done_any)
                prior.reset_idx(done_any)
                _resample_aug(done_any)

        # Bootstrap value at end of rollout
        with torch.no_grad():
            o_last = obs["policy"].clone()
            a_eff_l, d_est_l = rade.a_eff, rade.d_est
            u_prior_l = prior.actions(o_last, a_eff_l, d_est_l)
            prior.count -= 1  # undo peek increment
            z_last = build_policy_features(o_last, a_eff_l, d_est_l, u_prior_l, cfg.a_nom)
            next_val = ac.forward_critic(z_last)

        # GAE(lambda=0.95, gamma=0.999 -> effective horizon 1000s matching episode length!)
        adv = torch.zeros_like(buf_rew)
        last_gae = torch.zeros(num_envs, device=dev)
        gamma, gae_lam = 0.999, 0.95
        for t in reversed(range(rollout_steps)):
            nv = next_val if t == rollout_steps - 1 else buf_val[t + 1]
            not_done = 1.0 - buf_done[t]
            delta = buf_rew[t] + gamma * nv * not_done - buf_val[t]
            last_gae = delta + gamma * gae_lam * not_done * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # Flatten and PPO update
        b_z = buf_z.reshape(-1, 16)
        b_act = buf_act.reshape(-1, 4)
        b_logp = buf_logp.reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret.reshape(-1)
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        ac.train()
        batch_size = b_z.shape[0]
        mb_size = batch_size // args.minibatches
        for _ in range(args.epochs):
            perm = torch.randperm(batch_size, device=dev)
            for start in range(0, batch_size, mb_size):
                mb = perm[start : start + mb_size]
                _, new_logp, ent, new_val = ac.get_action_and_value(b_z[mb], b_act[mb])
                ratio = torch.exp((new_logp - b_logp[mb]).clamp(-5.0, 5.0))
                pg1 = -b_adv[mb] * ratio
                pg2 = -b_adv[mb] * ratio.clamp(1.0 - 0.2, 1.0 + 0.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - args.ent_coef * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                opt.step()
        sched.step()

        if upd % 10 == 0 or upd == 1 or upd == total_updates:
            cur_ep = env.completed_episodes.sum().item()
            cur_succ = env.completed_successes.sum().item()
            d_ep = max(1, cur_ep - prev_ep_cnt)
            train_sr = 100.0 * (cur_succ - prev_succ_cnt) / d_ep
            prev_ep_cnt, prev_succ_cnt = cur_ep, cur_succ
            env_steps = upd * num_envs * rollout_steps
            mean_u = ep_u_norm_sum / rollout_steps
            elapsed = time.perf_counter() - t0_wall
            curve.append({
                "update": upd,
                "env_steps": env_steps,
                "train_success_pct": round(train_sr, 2),
                "mean_u_norm": round(mean_u, 4),
                "mean_rew_step": round(float(buf_rew.mean().item()), 4),
                "wall_s": round(elapsed, 1),
            })
            print(
                f"[{run_id}] upd {upd:3d}/{total_updates} ({env_steps/1e6:.2f}M) | "
                f"train_SR={train_sr:5.1f}% | mean|u|={mean_u:.3f} | wall={elapsed:.1f}s",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t0_wall
    del env
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Save checkpoint & learning curve
    ckpt_path = run_dir / "checkpoint.pt"
    torch.save({"actor_critic": ac.state_dict(), "cfg": asdict(cfg), "seed": args.seed, "variant": args.variant}, ckpt_path)
    (run_dir / "learning_curve.json").write_text(json.dumps(curve, indent=2), encoding="utf-8")

    # Held-out evaluation on disjoint seed 2026 across all 6 regimes!
    ac.eval()
    eval_results = {}
    builder = make_pas_builder(cfg, ac)
    save_arrays = args.save_arrays
    for reg in ALL_REGIMES:
        s, arr = eval_policy_on_regime(builder, reg, num_envs=args.eval_envs, seed=args.eval_seed, return_arrays=save_arrays)
        eval_results[reg] = s
        if save_arrays and arr is not None:
            np.savez_compressed(run_dir / f"eval_{reg}.npz", **arr)
        print(
            f"  [EVAL {run_id} | {reg:15s}] succ={s['success_rate_pct']:6.2f}% | "
            f"koz={s['koz_fail_pct']:5.2f}% | to={s['timeout_pct']:5.2f}% | "
            f"fuel={s['mean_fuel_all_kg']:.4f} kg | shield={s['shield_intervention_pct']:.2f}%",
            flush=True,
        )

    (run_dir / "eval_summary.json").write_text(json.dumps(eval_results, indent=2), encoding="utf-8")
    manifest = {
        "project_id": "AERL-REND-2026",
        "exp_id": args.exp_id,
        "run_id": run_id,
        "status": "completed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_commit": "165388c",
        "variant": args.variant,
        "train_seed": args.seed,
        "eval_seed": args.eval_seed,
        "eval_episodes_per_regime": args.eval_envs,
        "total_env_steps": total_env_steps,
        "train_wall_s": round(train_wall_s, 1),
        "fuel_weight": fuel_weight,
        "cfg": asdict(cfg),
        "hardware": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed {run_id} in {train_wall_s:.1f}s -> {run_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", default="EXP-001")
    ap.add_argument("--variant", default="full", choices=["full", "no_adapt", "no_shield", "no_prior", "ppo_scratch"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--eval-seed", type=int, default=2026)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--rollout-steps", type=int, default=64)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent-coef", type=float, default=0.002)
    ap.add_argument("--fuel-weight", type=float, default=0.08)
    ap.add_argument("--eval-envs", type=int, default=512)
    ap.add_argument("--save-arrays", action="store_true")
    train(ap.parse_args())
