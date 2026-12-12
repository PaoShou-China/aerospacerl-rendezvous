"""Stage 0 Extended OOD Diagnostic for Classical Baselines (fast GPU sweep).

Probes additional realistic stress regimes to calibrate a non-degenerate T0->T1->T2
evaluation ladder before freezing EXPERIMENT_PROTOCOL.md:
  - severe_dr: mass in [0.80, 1.25], f_max in [0.75, 1.10], isp in [0.90, 1.05]
  - nav_noise_hi: sigma_p = 1.5 m, sigma_v = 0.10 m/s
  - fault_50: single-axis 50% thrust loss
  - compound_j2: Nonlinear Two-Body + J2 + Standard DR + single-axis 30-60% fault + nav noise (0.5m, 0.05m/s)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import torch

_PAPER_DIR = Path(__file__).resolve().parents[2]
_BENCH_ROOT = _PAPER_DIR.parents[1] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_BENCH_ROOT))

from algorithms.baselines.baselines import build_baseline  # noqa: E402
from environments import ENV_REGISTRY  # noqa: E402
from scripts.sim2sim_audit import MU_EARTH, R_EARTH, _lvlh_frame, _rk4_step_eci  # noqa: E402


def eval_compound_j2(variant: str | None, num_envs: int = 512, seed: int = 1011) -> dict:
    dummy_env = ENV_REGISTRY["rendezvous"][0](num_envs=num_envs, backend="gpu", seed=seed)
    ctrl = build_baseline("rendezvous", dummy_env, variant)
    dev = torch.device(dummy_env.device)
    del dummy_env

    gen = torch.Generator(device=dev).manual_seed(seed + 1337)
    mass = 500.0 * (0.90 + 0.20 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
    f_max = 10.0 * (0.90 + 0.20 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
    isp = 300.0 * (0.95 + 0.10 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64))
    isp_g0 = isp * 9.80665

    act_scale = torch.ones((num_envs, 3), device=dev, dtype=torch.float64)
    fault_axis = torch.randint(0, 3, (num_envs,), generator=gen, device=dev)
    eff = 0.40 + 0.30 * torch.rand((num_envs,), generator=gen, device=dev, dtype=torch.float64)
    act_scale[torch.arange(num_envs, device=dev), fault_axis] = eff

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
    active = torch.ones(num_envs, dtype=torch.bool, device=dev)
    ep_success = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_koz = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_oob = torch.zeros(num_envs, dtype=torch.bool, device=dev)
    ep_dry = torch.zeros(num_envs, dtype=torch.bool, device=dev)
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
            noise = torch.empty_like(obs)
            noise[:, :3] = torch.randn((num_envs, 3), generator=gen, device=dev) * 0.5
            noise[:, 3:6] = torch.randn((num_envs, 3), generator=gen, device=dev) * 0.05
            act = ctrl.actions({"policy": obs + noise}).clamp(-1.0, 1.0).to(torch.float64)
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
            dist = (rc - rt).norm(dim=-1)
            r_hat, t_hat, h_hat, omega = _lvlh_frame(rt, vt)
            vel = ((vc - vt) - torch.cross(omega, rc - rt, dim=-1)).norm(dim=-1)
            koz = active & (dist < 5.0)
            oob = active & (dist > 2000.0) & ~koz
            dry = active & (fuel >= 4.0) & ~koz & ~oob
            viol = koz | oob | dry
            succ = active & ~viol & (dist >= 5.0) & (dist < 10.0) & (vel < 0.5)
            ep_koz |= koz
            ep_oob |= oob
            ep_dry |= dry
            ep_success |= succ
            active = active & ~(viol | succ)

    return {
        "success_rate_pct": round(100.0 * float(ep_success.float().mean().item()), 2),
        "koz_fail_pct": round(100.0 * float(ep_koz.float().mean().item()), 2),
        "oob_fail_pct": round(100.0 * float(ep_oob.float().mean().item()), 2),
        "fuel_fail_pct": round(100.0 * float(ep_dry.float().mean().item()), 2),
        "timeout_pct": round(100.0 * float(active.float().mean().item()), 2),
        "mean_fuel_all_kg": round(float(fuel.mean().item()), 4),
    }


def main():
    out = {}
    for name, var in [("cwh_two_impulse", None), ("cwh_compensated_pd", "cwh_pd"), ("glideslope", "glideslope")]:
        res = eval_compound_j2(var, num_envs=512, seed=1011)
        out[name] = res
        print(f"[Compound J2+DR+Fault+Noise] {name:20s}: {res}", flush=True)
    out_path = _PAPER_DIR / "experiments" / "results" / "STAGE0-AUDIT" / "compound_ood_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
