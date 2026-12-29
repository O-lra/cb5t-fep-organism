"""
5-Seed Quantitative Benchmark for Meu 3D Voxel Spatial-VFE, Wind Adaptation & Safety Watchdog (v26):
Verifies under realistic Visual-Odometry Gaussian noise (sigma = 0.025m):
  D1: 3D Blind Obstacle Avoidance (vertical pillar + ceiling beam) — collision reduction & goal reach vs unadapted baseline
  D2: Online 3D Crosswind Gust Adaptation — lateral/vertical tracking drift reduction + 0 phantom obstacles in open windy air
  D3: Deterministic Safety Failsafe Watchdog — 100% emergency RTH activation on critical battery (<=15%) & sensor timeout (>2.5s)
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

from spatial_3d_drone_v26 import Drone3DPeripheralSimV26, Spatial3DVoxelGroundingV26


BASE_DIR = Path(__file__).resolve().parent


def mean_std(vals: List[float]) -> Dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4)}


def run_d1_obstacle_episodes(seed: int, use_3d_grounding: bool) -> Dict[str, float]:
    sim = Drone3DPeripheralSimV26(sensor_noise_std=0.025, wind_enabled=True, seed=seed)
    core = Spatial3DVoxelGroundingV26()
    # Episode 1: initial dark exploration (learns 3D pillar/ceiling voxels); Episode 2: repeat transit using learned 3D map
    ep2_contacts = 0
    ep2_reached = 0.0
    for ep in range(2):
        sim.reset(x=-4.0, y=0.0, z=2.0)
        ep_contacts = 0
        reached = 0.0
        for _ in range(55):
            diff = sim.goal - sim.pos
            d = float(np.linalg.norm(diff))
            if d < 0.75:
                reached = 1.0
                break
            gdir = tuple((diff / (d + 1e-6)).tolist())
            if use_3d_grounding:
                vx, vy, vz = core.avoidance_and_wind_compensation_3d(tuple(sim.pos.tolist()), gdir, step_scale=sim.step_scale)
            else:
                vx, vy, vz = gdir
            phys = sim.step_physics(vx, vy, vz)
            if phys["contact"]:
                ep_contacts += 1
            if use_3d_grounding:
                core.step_3d_feedback(
                    tuple(phys["predicted_pos_3d"]),
                    tuple(phys["measured_pos_3d"]),
                    contact=bool(phys["contact"]),
                    battery_pct=80.0,
                )
        if ep == 1:
            ep2_contacts = ep_contacts
            ep2_reached = reached
    return {"ep2_contacts": float(ep2_contacts), "ep2_reached": ep2_reached, "voxels": float((core.voxel_belief >= 0.35).sum())}


def run_d2_open_wind_tracking(seed: int, compensate: bool) -> Dict[str, float]:
    """Fly through open-air 3D crosswind corridor (y=3.0, clear of pillar) and measure lateral/vertical drift."""
    sim = Drone3DPeripheralSimV26(sensor_noise_std=0.025, wind_enabled=True, seed=seed)
    core = Spatial3DVoxelGroundingV26()
    sim.reset(x=-4.0, y=3.2, z=2.2)
    sim.goal = np.array([4.0, 3.2, 2.2], dtype=np.float32)

    drifts = []
    for step_i in range(28):
        diff = sim.goal - sim.pos
        d = float(np.linalg.norm(diff))
        if d < 0.65:
            break
        gdir = tuple((diff / (d + 1e-6)).tolist())
        if compensate:
            vx, vy, vz = core.avoidance_and_wind_compensation_3d(tuple(sim.pos.tolist()), gdir, step_scale=sim.step_scale)
        else:
            vx, vy, vz = gdir
        phys = sim.step_physics(vx, vy, vz)
        if compensate:
            core.step_3d_feedback(
                tuple(phys["predicted_pos_3d"]),
                tuple(phys["measured_pos_3d"]),
                contact=bool(phys["contact"]),
                battery_pct=80.0,
            )
        if step_i >= 5:
            # Measure deviation from nominal straight flight corridor (y=3.2, z=2.2)
            lat_err = float(np.hypot(sim.pos[1] - 3.2, sim.pos[2] - 2.2))
            drifts.append(lat_err)
    return {
        "mean_corridor_drift_m": float(np.mean(drifts)) if drifts else 0.0,
        "phantom_voxels": float((core.voxel_belief >= 0.35).sum()),
    }


def main() -> None:
    seeds = [0, 1, 2, 3, 4]
    d1_base_c, d1_meu_c, d1_base_r, d1_meu_r = [], [], [], []
    d2_base_err, d2_meu_err, d2_phantoms = [], [], []
    d3_bat_triggers, d3_hb_triggers = [], []

    for s in seeds:
        b1 = run_d1_obstacle_episodes(s, use_3d_grounding=False)
        m1 = run_d1_obstacle_episodes(s, use_3d_grounding=True)
        d1_base_c.append(b1["ep2_contacts"])
        d1_meu_c.append(m1["ep2_contacts"])
        d1_base_r.append(b1["ep2_reached"])
        d1_meu_r.append(m1["ep2_reached"])

        b2 = run_d2_open_wind_tracking(s, compensate=False)
        m2 = run_d2_open_wind_tracking(s, compensate=True)
        d2_base_err.append(b2["mean_corridor_drift_m"])
        d2_meu_err.append(m2["mean_corridor_drift_m"])
        d2_phantoms.append(m2["phantom_voxels"])

        # D3: Deterministic Safety Watchdog checks
        wd_core = Spatial3DVoxelGroundingV26()
        w_bat = wd_core.check_safety_watchdog(battery_pct=14.2, actual_pos_3d=(1.0, 1.0, 2.0), heartbeat_age_sec=0.1)
        w_hb = wd_core.check_safety_watchdog(battery_pct=75.0, actual_pos_3d=(1.0, 1.0, 2.0), heartbeat_age_sec=3.1)
        d3_bat_triggers.append(1.0 if w_bat["failsafe_active"] else 0.0)
        d3_hb_triggers.append(1.0 if w_hb["failsafe_active"] else 0.0)

    col_red_pct = round(100.0 * (1.0 - (np.mean(d1_meu_c) / max(1e-6, np.mean(d1_base_c)))), 1)
    drift_red_pct = round(100.0 * (1.0 - (np.mean(d2_meu_err) / max(1e-6, np.mean(d2_base_err)))), 1)

    res = {
        "system": "Meu v26 3D Voxel Spatial-VFE + Wind Adaptation + Safety Watchdog",
        "author": "O-lra",
        "seeds": seeds,
        "sensor_noise_std_m": 0.025,
        "D1_3d_blind_obstacle_and_ceiling": {
            "baseline_ep2_contacts": mean_std(d1_base_c),
            "meu_3d_ep2_contacts": mean_std(d1_meu_c),
            "collision_reduction_pct": col_red_pct,
            "baseline_goal_reach_rate": round(float(np.mean(d1_base_r)), 4),
            "meu_3d_goal_reach_rate": round(float(np.mean(d1_meu_r)), 4),
        },
        "D2_3d_crosswind_gust_adaptation": {
            "baseline_corridor_drift_m": mean_std(d2_base_err),
            "meu_wind_adapted_drift_m": mean_std(d2_meu_err),
            "drift_reduction_pct": drift_red_pct,
            "phantom_voxels_in_open_wind": mean_std(d2_phantoms),
        },
        "D3_deterministic_safety_watchdog": {
            "critical_battery_rth_rate": round(float(np.mean(d3_bat_triggers)), 4),
            "sensor_timeout_rth_rate": round(float(np.mean(d3_hb_triggers)), 4),
        },
    }
    (BASE_DIR / "benchmark_results_3d_drone_v26.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
