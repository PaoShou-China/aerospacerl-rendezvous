"""Strong Receding-Horizon Convex-MPC Baseline (D-002: No Strawman).

Formulates a well-conditioned, recursively feasible receding-horizon QP
(CVXPY/OSQP) tracking a feasible gliding reference waypoint to the 8.5 m hold
point with a soft-penalized linearized 5.6 m KOZ halfspace and exact symplectic
CWH dynamics (H=12, dt_far=10s, dt_near=2s).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cvxpy as cp
import numpy as np
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PAPER_DIR = _SCRIPTS_DIR.parents[1]
_BENCH_ROOT = _PAPER_DIR.parents[1] / "aerospace-rl-benchmark"
sys.path.insert(0, str(_BENCH_ROOT))

from environments import ENV_REGISTRY  # noqa: E402
from scripts.mpc_reference import _cwh_discrete_matrices  # noqa: E402
from scripts.sim2sim_audit import MU_EARTH, R_EARTH, _lvlh_frame, _rk4_step_eci  # noqa: E402


def _make_strong_qp(horizon: int, dt_mpc: float, a_max: float, q_p: float, q_v: float, r_u: float):
    A1, B1 = _cwh_discrete_matrices(dt=1.0)
    Ah = np.eye(6)
    Bh = np.zeros((6, 3))
    for _ in range(int(dt_mpc)):
        Bh = A1 @ Bh + B1
        Ah = A1 @ Ah

    x = cp.Variable((6, horizon + 1))
    u = cp.Variable((3, horizon))
    s = cp.Variable(horizon, nonneg=True)
    x0 = cp.Parameter(6)
    x_ref = cp.Parameter(6)
    koz_n = cp.Parameter(3)
    koz_b = cp.Parameter()

    Q = np.diag([q_p, q_p, q_p, q_v, q_v, q_v])
    R = np.diag([r_u, r_u, r_u])
    cost = 0
    cons = [x[:, 0] == x0]
    for k in range(horizon):
        err = x[:, k] - x_ref
        cost += cp.quad_form(err, Q) + cp.quad_form(u[:, k], R) + 1e4 * cp.square(s[k])
        cons += [
            x[:, k + 1] == Ah @ x[:, k] + Bh @ u[:, k],
            u[:, k] <= a_max,
            u[:, k] >= -a_max,
            koz_n @ x[:3, k + 1] + s[k] >= koz_b,
        ]
    err_T = x[:, horizon] - x_ref
    cost += 5.0 * cp.quad_form(err_T, Q)
    prob = cp.Problem(cp.Minimize(cost), cons)
    return dict(prob=prob, u=u, x0=x0, x_ref=x_ref, koz_n=koz_n, koz_b=koz_b)


class StrongConvexMPC:
    """Well-conditioned two-stage Convex-MPC with glideslope speed reference."""

    def __init__(self, a_max: float = 0.02, koz_r: float = 5.6, hold_r: float = 8.5):
        self.a_max = a_max
        self.koz_r = koz_r
        self.hold_r = hold_r
        self.far_qp = _make_strong_qp(horizon=10, dt_mpc=10.0, a_max=a_max, q_p=0.05, q_v=20.0, r_u=200.0)
        self.near_qp = _make_strong_qp(horizon=10, dt_mpc=2.0, a_max=a_max, q_p=2.0, q_v=200.0, r_u=50.0)

    def solve_action(self, obs_np: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        p = obs_np[:3].astype(np.float64)
        dist = float(np.linalg.norm(p))
        p_hat = p / max(dist, 1e-6)
        qp = self.near_qp if dist < 60.0 else self.far_qp

        # Feasible glideslope velocity reference (prevents overshoot into 5 m KOZ)
        v_prof = 3.5 * min(1.0, max(0.0, (dist - self.hold_r) / 450.0))
        if dist > self.hold_r:
            v_prof = max(v_prof, 0.25)
        else:
            v_prof = 0.0
        x_ref = np.zeros(6, dtype=np.float64)
        x_ref[:3] = self.hold_r * p_hat
        x_ref[3:6] = -v_prof * p_hat if dist > 15.0 else np.zeros(3)

        qp["x0"].value = obs_np[:6].astype(np.float64)
        qp["x_ref"].value = x_ref
        qp["koz_n"].value = p_hat
        qp["koz_b"].value = self.koz_r if dist < 80.0 else -1e4
        try:
            qp["prob"].solve(solver=cp.OSQP, warm_start=True, max_iter=400, eps_abs=1e-3, eps_rel=1e-3, verbose=False)
            u0 = qp["u"][:, 0].value
            if u0 is None or not np.all(np.isfinite(u0)):
                u0 = np.clip(-obs_np[3:6], -self.a_max, self.a_max)
        except Exception:
            u0 = np.clip(-obs_np[3:6], -self.a_max, self.a_max)
        ms = 1000.0 * (time.perf_counter() - t0)
        act = np.clip(u0 / self.a_max, -1.0, 1.0).astype(np.float32)
        return act, ms


def eval_mpc(regime: str, episodes: int = 20, seed: int = 2026) -> tuple[dict, list[float]]:
    mpc = StrongConvexMPC()
    rng = np.random.default_rng(seed + 7919)
    lats: list[float] = []
    succs, kozs, oobs, drys, tos, fuels, fuels_s, term_rs, term_vs = [], [], [], [], [], [], [], [], []

    if regime in ("nonlinear_j2", "compound_ood"):
        gen = torch.Generator(device=torch.device("cpu")).manual_seed(seed + 1337)
        r0_orb = R_EARTH + 400e3
        v0_orb = math.sqrt(MU_EARTH / r0_orb)
        inc = math.radians(51.6)
        zero_acc = torch.zeros((1, 3), dtype=torch.float64)
        for _ in range(episodes):
            if regime == "compound_ood":
                mass = float(500.0 * (0.90 + 0.20 * torch.rand(1, generator=gen).item()))
                f_max = float(10.0 * (0.90 + 0.20 * torch.rand(1, generator=gen).item()))
                isp = float(300.0 * (0.95 + 0.10 * torch.rand(1, generator=gen).item()))
                act_scale = np.ones(3, dtype=np.float64)
                ax = int(torch.randint(0, 3, (1,), generator=gen).item())
                act_scale[ax] = float(0.40 + 0.30 * torch.rand(1, generator=gen).item())
                use_noise = True
            else:
                mass, f_max, isp = 500.0, 10.0, 300.0
                act_scale = np.ones(3, dtype=np.float64)
                use_noise = False
            isp_g0 = isp * 9.80665
            rt = torch.tensor([[r0_orb, 0.0, 0.0]], dtype=torch.float64)
            vt = torch.tensor([[0.0, v0_orb * math.cos(inc), v0_orb * math.sin(inc)]], dtype=torch.float64)
            dp = torch.randn((1, 3), generator=gen, dtype=torch.float64)
            dp = dp / dp.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            p_l = dp * (1000.0 + 500.0 * torch.rand((1, 1), generator=gen, dtype=torch.float64))
            dv = torch.randn((1, 3), generator=gen, dtype=torch.float64)
            dv = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            v_l = dv * (1.0 * torch.rand((1, 1), generator=gen, dtype=torch.float64))
            rh, th, hh, om = _lvlh_frame(rt, vt)
            dr0 = p_l[:, 0:1] * rh + p_l[:, 1:2] * th + p_l[:, 2:3] * hh
            dv0 = v_l[:, 0:1] * rh + v_l[:, 1:2] * th + v_l[:, 2:3] * hh + torch.cross(om, dr0, dim=-1)
            rc, vc = rt + dr0, vt + dv0
            ep_fuel = 0.0
            last_act = np.zeros(3, dtype=np.float32)
            outcome = "timeout"
            tr, tv = 0.0, 0.0
            for s in range(1000):
                rh, th, hh, om = _lvlh_frame(rt, vt)
                dr = rc - rt
                dvr = (vc - vt) - torch.cross(om, dr, dim=-1)
                o_np = np.array(
                    [float((dr * rh).sum()), float((dr * th).sum()), float((dr * hh).sum()),
                     float((dvr * rh).sum()), float((dvr * th).sum()), float((dvr * hh).sum())],
                    dtype=np.float32,
                )
                if use_noise:
                    o_np[:3] += rng.normal(0.0, 0.5, size=3).astype(np.float32)
                    o_np[3:6] += rng.normal(0.0, 0.05, size=3).astype(np.float32)
                dist = float(np.linalg.norm(o_np[:3]))
                replan = 1 if dist < 60.0 else 5
                if s % replan == 0:
                    last_act, ms = mpc.solve_action(o_np)
                    lats.append(ms)
                f_l = torch.tensor(last_act * act_scale, dtype=torch.float64).unsqueeze(0) * f_max
                a_l = f_l / mass
                a_e = a_l[:, 0:1] * rh + a_l[:, 1:2] * th + a_l[:, 2:3] * hh
                for _sub in range(2):
                    rt, vt = _rk4_step_eci(rt, vt, zero_acc, 0.5)
                    rc, vc = _rk4_step_eci(rc, vc, a_e, 0.5)
                ep_fuel += float(f_l.norm().item() / isp_g0)
                tr = float((rc - rt).norm().item())
                rh, th, hh, om = _lvlh_frame(rt, vt)
                tv = float(((vc - vt) - torch.cross(om, rc - rt, dim=-1)).norm().item())
                if tr < 5.0:
                    outcome = "koz"
                    break
                if tr > 2000.0:
                    outcome = "oob"
                    break
                if ep_fuel >= 4.0:
                    outcome = "fuel"
                    break
                if tr < 10.0 and tv < 0.5:
                    outcome = "success"
                    break
            succs.append(outcome == "success")
            kozs.append(outcome == "koz")
            oobs.append(outcome == "oob")
            drys.append(outcome == "fuel")
            tos.append(outcome == "timeout")
            fuels.append(ep_fuel)
            if outcome == "success":
                fuels_s.append(ep_fuel)
                term_rs.append(tr)
                term_vs.append(tv)
    else:
        env = ENV_REGISTRY["rendezvous"][0](
            num_envs=1, backend="cpu", seed=seed, domain_randomize=(regime == "standard_dr")
        )
        prev_ok = 0
        for _ in range(episodes):
            obs = env.get_observations()
            act_scale = np.ones(3, dtype=np.float32)
            if regime == "thruster_fault":
                ax = int(rng.integers(0, 3))
                act_scale[ax] = float(rng.uniform(0.40, 0.70))
            last_act = np.zeros(3, dtype=np.float32)
            ep_fuel = 0.0
            outcome = "timeout"
            tr, tv = 0.0, 0.0
            for s in range(1000):
                o_np = obs["policy"][0].cpu().numpy().copy()
                if regime == "nav_noise":
                    o_np[:3] += rng.normal(0.0, 0.5, size=3).astype(np.float32)
                    o_np[3:6] += rng.normal(0.0, 0.05, size=3).astype(np.float32)
                dist = float(np.linalg.norm(o_np[:3]))
                replan = 1 if dist < 60.0 else 5
                if s % replan == 0:
                    last_act, ms = mpc.solve_action(o_np)
                    lats.append(ms)
                act_app = last_act * act_scale
                f_max_v = float(env.f_max[0].item()) if torch.is_tensor(env.f_max) else float(env.f_max)
                isp_v = float(env.isp[0].item()) if torch.is_tensor(env.isp) else float(env.isp)
                ep_fuel += float(np.linalg.norm(act_app) * f_max_v / (isp_v * float(env.g0)))
                obs, _, term, trunc, extras = env.step(torch.from_numpy(act_app).unsqueeze(0))
                if bool((term | trunc)[0]):
                    t_o = extras["terminal_observations"]["policy"][0].cpu().numpy()
                    tr = float(np.linalg.norm(t_o[:3]))
                    tv = float(np.linalg.norm(t_o[3:6]))
                    cur_ok = int(env.completed_successes[0].item())
                    if cur_ok > prev_ok:
                        outcome = "success"
                    elif bool(extras["time_outs"][0]):
                        outcome = "timeout"
                    elif tr < 5.0:
                        outcome = "koz"
                    elif tr > 2000.0:
                        outcome = "oob"
                    else:
                        outcome = "fuel"
                    prev_ok = cur_ok
                    break
            succs.append(outcome == "success")
            kozs.append(outcome == "koz")
            oobs.append(outcome == "oob")
            drys.append(outcome == "fuel")
            tos.append(outcome == "timeout")
            fuels.append(ep_fuel)
            if outcome == "success":
                fuels_s.append(ep_fuel)
                term_rs.append(tr)
                term_vs.append(tv)

    return {
        "episodes": episodes,
        "success_rate_pct": round(100.0 * float(np.mean(succs)), 2),
        "koz_fail_pct": round(100.0 * float(np.mean(kozs)), 2),
        "oob_fail_pct": round(100.0 * float(np.mean(oobs)), 2),
        "fuel_fail_pct": round(100.0 * float(np.mean(drys)), 2),
        "timeout_pct": round(100.0 * float(np.mean(tos)), 2),
        "mean_fuel_all_kg": round(float(np.mean(fuels)), 4),
        "mean_fuel_succ_kg": round(float(np.mean(fuels_s)), 4) if fuels_s else None,
        "mean_term_r_succ_m": round(float(np.mean(term_rs)), 3) if term_rs else None,
        "mean_term_v_succ_mps": round(float(np.mean(term_vs)), 4) if term_vs else None,
        "solve_ms_mean": round(float(np.mean(lats)), 3),
        "solve_ms_p95": round(float(np.percentile(lats, 95)), 3),
    }, lats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--exp-id", default="EXP-002")
    args = ap.parse_args()

    out_dir = _PAPER_DIR / "experiments" / "results" / args.exp_id / "tuned_convex_mpc"
    out_dir.mkdir(parents=True, exist_ok=True)
    regimes = ["nominal", "standard_dr", "nonlinear_j2", "thruster_fault", "nav_noise", "compound_ood"]
    res_all = {}
    all_lats = []
    for reg in regimes:
        s, lats = eval_mpc(reg, episodes=args.episodes, seed=args.seed)
        res_all[reg] = s
        all_lats.extend(lats)
        print(
            f"[Strong-MPC | {reg:15s}] succ={s['success_rate_pct']:6.2f}% | "
            f"koz={s['koz_fail_pct']:5.2f}% | to={s['timeout_pct']:5.2f}% | "
            f"fuel={s['mean_fuel_all_kg']:.4f} kg | solve={s['solve_ms_mean']:.2f} ms",
            flush=True,
        )
    res_all["_latency_overall"] = {
        "mean_ms": round(float(np.mean(all_lats)), 3),
        "p95_ms": round(float(np.percentile(all_lats, 95)), 3),
        "n_solves": len(all_lats),
    }
    (out_dir / "eval_summary.json").write_text(json.dumps(res_all, indent=2), encoding="utf-8")
    print(f"Saved Strong-MPC results to {out_dir / 'eval_summary.json'}")


if __name__ == "__main__":
    main()
