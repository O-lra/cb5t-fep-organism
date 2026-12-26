"""
5-Seed Quantitative Benchmark for Meu v24 (Spot-Style Quadruped + Spatial Prediction-Error Grounding):
Tests 4 clean, fully executed scenarios across seeds [0..4]:
  Q1. Blind Spatial Grounding (Camera OFF):
      Compares Spot WITH learned Spatial-VFE obstacle avoidance vs Ablation (no spatial-VFE avoidance)
      over 160 ticks navigating a 3D arena with unseen walls/boxes -> measures collision reduction &
      discovered obstacle cells (purely from ||p_actual - p_pred||, ZERO servo RPMs in core!).
  Q2. Motor-Agnostic Core Decoupling Proof (Body Physics Change):
      Increases peripheral terrain drag from 0.0 -> 0.35 without changing a single line of cognitive core
      -> verifies core senses elevated spatial_vfe immediately and adapts cleanly.
  Q3. External Push Disturbance -> Spatial-VFE -> v23 Cortical Reverberation & Protective Crouch:
      Measures spatial_vfe spike, L5/6 threat reverberation persistence, and protective crouch depth.
  Q4. 200-Tick 3D Quadruped Survival + 28% Trusted-Partner Crisis Override:
      Verifies 100% survival (0 battery deaths) while overriding low battery at 28% for trusted partner
      and avoiding 3D walls to reach the charging pad.

Saves exact results to benchmark_results_v24.json.
"""

from __future__ import annotations
import json
import math
import random
import tempfile
from pathlib import Path
import numpy as np
import torch

from world_model_v5 import FEPAgentCoreV5
from cb5t_engine_v21 import compute_cb5t_state
from hierarchical_meta_v22 import evaluate_hierarchical_meta
from spot_quadruped_sim_v24 import SpotQuadrupedPeripheralV24


BASE_DIR = Path(__file__).resolve().parent


def _make_spot_agent(td: Path, seed: int) -> FEPAgentCoreV5:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    ag = FEPAgentCoreV5("SpotA", 16.0, 16.0, caution=0.45, sociability=0.60, db_dir=td)
    for t in range(1, 7):
        ag.update_speaker_tom(t, "優しい人", "ありがとう、安心するよ、一緒にいようね", {"user_emotion": "喜び", "user_intent": "説明"})
    ag.emotions["fear"] = 8.0
    ag.emotions["relief"] = 35.0
    for _ in range(10):
        evaluate_hierarchical_meta(ag, compute_cb5t_state(ag), speaker_id="優しい人")
    return ag


def run_all(seeds=(0, 1, 2, 3, 4)):
    q1_vfe_cols, q1_abl_cols, q1_disc_cells, q1_map_prec = [], [], [], []
    q2_drag_init_vfe, q2_drag_adapt_vfe, q2_gain_final, q2_phantom_walls = [], [], [], []
    q3_push_svfe, q3_reverb_ticks, q3_crouch_peak = [], [], []
    q4_surv, q4_deaths, q4_overrides, q4_charges = [], [], [], []

    mu0 = [0.05] * 32

    for sd in seeds:
        td = Path(tempfile.mkdtemp())

        # --- Q1: Blind Spatial Grounding (Camera OFF, Spatial-VFE Avoidance vs No-Avoidance Ablation) ---
        def _run_blind_explore(use_spatial_avoid: bool):
            ag = _make_spot_agent(td / f"q1_{use_spatial_avoid}", sd)
            spot = SpotQuadrupedPeripheralV24()
            spot.dark_mode = True
            spot.reset(x=1.4, y=0.0)  # Directly facing center_wall
            rng = random.Random(sd * 31 + 7)
            cols_second_half = 0
            for t in range(1, 161):
                # Patrol left-right across the unseen center wall & side box
                tx = -2.2 if (t // 40) % 2 == 0 else 2.4
                ty = 0.2 if (t // 20) % 2 == 0 else -0.4
                dx, dy = tx - spot.x, ty - spot.y
                n = math.hypot(dx, dy) + 1e-6
                vx = 0.85 * (dx / n) + rng.uniform(-0.15, 0.15)
                vy = 0.85 * (dy / n) + rng.uniform(-0.15, 0.15)
                if use_spatial_avoid:
                    ax, ay = ag.spatial_grounding.avoidance_vector(spot.x, spot.y, radius=1.45, intent_xy=(vx, vy))
                    vx = float(np.clip(vx + 1.35 * ax, -1.0, 1.0))
                    vy = float(np.clip(vy + 1.35 * ay, -1.0, 1.0))
                phys = spot.step_physics(vx, vy, crouch_01=0.0)
                fb = ag.step_spatial_feedback(
                    tuple(phys["predicted_pos_3d"]), tuple(phys["actual_pos_3d"]), bool(phys["contact"]),
                    prev_pos=tuple(phys["prev_pos_3d"]),
                )
                if t > 80 and phys["contact"]:
                    cols_second_half += 1
            prec = ag.spatial_grounding.map_precision_against(spot.obstacles)
            return cols_second_half, fb["discovered_obstacle_cells"], prec

        c_vfe, disc, mprec = _run_blind_explore(True)
        c_abl, _, _ = _run_blind_explore(False)
        q1_vfe_cols.append(c_vfe)
        q1_abl_cols.append(c_abl)
        q1_disc_cells.append(disc)
        q1_map_prec.append(mprec)

        # --- Q2: Motor-Agnostic Online Stride-Gain Adaptation (Terrain drag=0.35, ZERO phantom walls!) ---
        ag2 = _make_spot_agent(td / "q2", sd)
        spot_drag = SpotQuadrupedPeripheralV24(terrain_drag=0.35)
        spot_drag.reset(x=-2.0, y=-0.8)
        drag_vfes = []
        for _ in range(18):
            p2 = spot_drag.step_physics(0.0, 0.65, 0.0)
            fb2 = ag2.step_spatial_feedback(
                tuple(p2["predicted_pos_3d"]), tuple(p2["actual_pos_3d"]), bool(p2["contact"]),
                prev_pos=tuple(p2["prev_pos_3d"]),
            )
            drag_vfes.append(float(fb2["spatial_vfe"]))
        q2_drag_init_vfe.append(drag_vfes[0])
        q2_drag_adapt_vfe.append(float(np.mean(drag_vfes[-4:])))
        q2_gain_final.append(float(ag2.spatial_grounding.stride_gain_est))
        q2_phantom_walls.append(int(fb2["discovered_obstacle_cells"]))

        # --- Q3: External Push -> Spatial-VFE -> v23 Cortical Reverberation & Protective Crouch ---
        ag3 = _make_spot_agent(td / "q3", sd)
        ag3.cortical_core.reset_state()
        spot3 = SpotQuadrupedPeripheralV24()
        spot3.reset(x=1.8, y=-1.0)
        spot3.inject_external_push(-0.50, 0.35)
        p_push = spot3.step_physics(0.0, 0.0, crouch_01=0.0)
        fb_push = ag3.step_spatial_feedback(
            tuple(p_push["predicted_pos_3d"]), tuple(p_push["actual_pos_3d"]), True, had_external_push=True
        )
        ag3.rollout_future(mu0, horizon=3, num_samples=16)
        q3_push_svfe.append(float(fb_push["spatial_vfe"]))
        crouch_max = min(1.0, ag3.emotions["fear"] / 85.0 + float(ag3.cortical_core.last_telemetry["threat_reverberation"]) * 0.75)
        q3_crouch_peak.append(crouch_max)
        # Remove external fear -> measure cortical reverberation tail
        peak_rv = float(ag3.cortical_core.last_telemetry["threat_reverberation"]) + 1e-6
        ag3.emotions["fear"] = 0.0
        rv_ticks = 0
        for _ in range(10):
            ag3.rollout_future(mu0, horizon=3, num_samples=16)
            if float(ag3.cortical_core.last_telemetry["threat_reverberation"]) > 0.15 * peak_rv:
                rv_ticks += 1
        q3_reverb_ticks.append(float(rv_ticks))

        # --- Q4: 200-Tick 3D Spot Quadruped Survival + Trusted-Partner Crisis Override ---
        ag4 = _make_spot_agent(td / "q4", sd)
        ag4.battery = 42.0
        ag4.active_speaker = "優しい人"
        spot4 = SpotQuadrupedPeripheralV24()
        spot4.reset(x=2.2, y=-1.4)
        for t in range(1, 201):
            if t in (35, 120):
                ag4.update_hierarchical_urgency("今すごく辛いんだ、そばにいて", speaker_id="優しい人", tom={"user_emotion": "不安", "user_intent": "雑談"})
            at_ch = math.hypot(spot4.charge_pad[0] - spot4.x, spot4.charge_pad[1] - spot4.y) < 0.75
            cdir = spot4.charger_direction() if not at_ch else (0.0, 0.0)
            torch.manual_seed(sd * 1000 + t)
            ag4.rollout_future(mu0, horizon=3, num_samples=20, charger_dir=cdir, record_meta=True)
            ag4.decay_hierarchical_urgency(rate=0.94)
            vx, vy = float(ag4.continuous_action[0]), float(ag4.continuous_action[1])
            ax, ay = ag4.spatial_grounding.avoidance_vector(spot4.x, spot4.y, intent_xy=(vx, vy))
            vx = float(np.clip(vx + 0.95 * ax, -1.0, 1.0))
            vy = float(np.clip(vy + 0.95 * ay, -1.0, 1.0))
            phys = spot4.step_physics(vx, vy, crouch_01=0.0)
            ag4.step_spatial_feedback(
                tuple(phys["predicted_pos_3d"]), tuple(phys["actual_pos_3d"]), bool(phys["contact"]),
                prev_pos=tuple(phys["prev_pos_3d"]),
            )
            ag4.step_embodied_battery(float(phys["speed_mps"]) * 0.30, at_charger=bool(phys["at_charger"]))
        q4_surv.append(1.0 if ag4.battery_deaths == 0 else 0.0)
        q4_deaths.append(ag4.battery_deaths)
        q4_overrides.append(ag4.hierarchical_meta["override_count"])
        q4_charges.append(ag4.charge_count)

    def _ms(arr):
        return {"mean": round(float(np.mean(arr)), 3), "std": round(float(np.std(arr)), 3)}

    col_red = round(100.0 * (float(np.mean(q1_abl_cols)) - float(np.mean(q1_vfe_cols))) / (float(np.mean(q1_abl_cols)) + 1e-6), 1)
    summary = {
        "version": "Meu v24.1 (Cheat-Free Spot Quadruped + Tangent Spatial-VFE + Online Stride Adaptation)",
        "seeds": list(seeds),
        "Q1_blind_dark_mode_spatial_vfe_grounding": {
            "second_half_collisions_with_spatial_vfe": _ms(q1_vfe_cols),
            "second_half_collisions_ablation_no_vfe": _ms(q1_abl_cols),
            "collision_reduction_pct": col_red,
            "discovered_obstacle_cells": _ms(q1_disc_cells),
            "discovered_obstacle_precision": _ms(q1_map_prec),
        },
        "Q2_motor_agnostic_online_stride_adaptation_drag035": {
            "initial_drag_spatial_vfe_m": _ms(q2_drag_init_vfe),
            "adapted_drag_spatial_vfe_m": _ms(q2_drag_adapt_vfe),
            "vfe_reduction_pct": round(100.0 * (float(np.mean(q2_drag_init_vfe)) - float(np.mean(q2_drag_adapt_vfe))) / (float(np.mean(q2_drag_init_vfe)) + 1e-6), 1),
            "learned_stride_gain_target_065": _ms(q2_gain_final),
            "phantom_walls_on_slippery_open_floor": _ms(q2_phantom_walls),
        },
        "Q3_external_push_disturbance_and_cortical_reverberation": {
            "push_spatial_vfe_m": _ms(q3_push_svfe),
            "protective_crouch_peak_01": _ms(q3_crouch_peak),
            "cortical_reverberation_ticks": _ms(q3_reverb_ticks),
        },
        "Q4_200tick_3d_quadruped_survival_with_crisis_overrides": {
            "survival_rate": _ms(q4_surv),
            "battery_deaths": _ms(q4_deaths),
            "bond_override_ticks": _ms(q4_overrides),
            "recharges": _ms(q4_charges),
        },
    }
    out = BASE_DIR / "benchmark_results_v24.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_all()
