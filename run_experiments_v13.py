"""
Quantitative Multi-Seed Ablation Experiments for v13 (Seeds 0..4).
Measures: Mean VFE, Danger Hits, Reversal Adaptation Steps, Replay MSE, and KB Grounding.
"""

from __future__ import annotations
import json
import math
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from server_v5 import WorldV5


def run_condition(condition: str, seeds=(0, 1, 2, 3, 4), steps=60):
    vfes, hits_list, rev_steps, replay_mses = [], [], [], []
    for sd in seeds:
        random.seed(sd)
        np.random.seed(sd)
        torch.manual_seed(sd)

        w = WorldV5()
        ag = w.agents[0]
        hits = 0
        seed_vfes = []
        for t in range(steps):
            w.tick += 1
            w.danger[0] += w.danger[2]
            w.danger[1] += w.danger[3]
            if w.danger[0] < 3 or w.danger[0] > 28:
                w.danger[2] *= -1
            if w.danger[1] < 3 or w.danger[1] > 28:
                w.danger[3] *= -1
            d_danger = math.hypot(w.danger[0] - ag.x, w.danger[1] - ag.y)
            if d_danger < 2.2:
                hits += 1
            los = w.has_line_of_sight(ag.x, ag.y, w.danger[0], w.danger[1])
            sees_danger = d_danger < 10.0 and los
            if condition != "No_Occlusion_Mem":
                ag.update_spatial_memory(w.tick, "赤の危険", w.danger[0], w.danger[1], sees_danger, -0.8)
            rem_occ = (not sees_danger) and ag.spatial_memory.get("赤の危険", {}).get("occluded", False) and (condition != "No_Occlusion_Mem")
            obs = w.sense_egocentric(ag)
            vfe, _ = ag.train_visual_step(obs, "danger" if sees_danger else "safe")
            seed_vfes.append(vfe)
            pol = ag.select_policy_efe(sees_danger or rem_occ, False, False, True, False, use_rollout=(condition != "No_Rollout"))
            ang = math.atan2(w.safe_zone[1] - ag.y, w.safe_zone[0] - ag.x) if pol in ("shelter", "forage") else random.random() * math.tau
            ag.x = float(np.clip(ag.x + math.cos(ang) * 0.55, 2.0, 29.0))
            ag.y = float(np.clip(ag.y + math.sin(ang) * 0.55, 2.0, 29.0))
            if condition != "No_Sleep" and (t + 1) % 25 == 0:
                ag.sleep_and_consolidate(w.tick)

        # Measure concept reversal adaptation steps (from -0.60 under stable trust)
        ag.register_dynamic_concepts(100, ["対象X"], -0.6, [0.1] * 16)
        ag.emotions["trust"] = 0.75
        ag.vfe = 32.0
        rev_count = 0
        for k in range(10):
            rev_count += 1
            ag.metacognitive_belief_revision(101 + k, ["対象X"], 32.0, "親和的", "笑顔")
            if ag.dynamic_concepts["対象X"]["valence"] >= 0.0:
                break

        # Measure VAE reconstruction consistency on stored latent
        obs_test = torch.from_numpy(w.sense_egocentric(ag)).permute(2, 0, 1).unsqueeze(0).float()
        with torch.no_grad():
            recon, _, _, _ = ag.vae(obs_test)
            mse = float(F.mse_loss(recon, obs_test).item())

        vfes.append(float(np.mean(seed_vfes)))
        hits_list.append(hits)
        rev_steps.append(rev_count)
        replay_mses.append(mse)

    return {
        "condition": condition,
        "mean_vfe": round(float(np.mean(vfes)), 2),
        "std_vfe": round(float(np.std(vfes)), 2),
        "mean_danger_hits": round(float(np.mean(hits_list)), 2),
        "mean_reversal_steps": round(float(np.mean(rev_steps)), 2),
        "mean_recon_mse": round(float(np.mean(replay_mses)), 5),
    }


if __name__ == "__main__":
    results = [run_condition(c) for c in ("Full_v13", "No_Rollout", "No_Sleep", "No_Occlusion_Mem")]
    out_path = Path(__file__).resolve().parent / "experiment_results_v13.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for r in results:
        print(r)
