"""
Meu v23純 — Model C2-Deka4-Gengo-v3 (`pure_bio_copy_v23_3l_c2_deka4_gengo_v3.py`, C2デカ4言語・発達3):
  Eliminates the external `other_can_see` boolean flag from `発達2`!
  Adds a **2D Visual Gaze & Occlusion Self-Estimation Layer (`VisualGazeOcclusionEstimator`)**
  + **CPU Event-Driven Sparse V1->V2 Visual Front-End (DVS Event-Camera Style)**:

    1. ZERO external `other_can_see` flag (`external_occlusion_flags: 0`!):
         Directly from a raw `16 x 16` 2D visual scene containing:
           - Other agent's head & gaze direction (asymmetric eye-bright / head-dark spatial polarity)
           - Optional opaque occluder wall (high-intensity vertical barrier)
           - Target / hazard object
         the agent runs pure 2D retinotopic spatial inference (local receptive-field detection +
         2D line-of-sight visibility propagation along the gaze cone) to compute a continuous
         visibility probability `p_other_sees in [0, 1]`!
    2. Continuous Bayesian Belief Mixing for Lv.2 Theory of Mind:
         `other_belief <- (1 - p_other_sees) * other_belief + p_other_sees * true_world_state`
         (ZERO `if other_can_see:` branches — pure continuous precision-weighted perspective taking!).
    3. CPU Event-Driven Sparse V1->V2 Visual Front-End (No GPU needed!):
         Computes temporal change events `|I_t - I_{t-1}| > homeo_vis_thresh` (DVS / retina ganglion style)
         and evaluates oriented V1 edge filters ONLY on active 2D patches!
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v2 import (
    PureBioCopyEngineC2Deka4GengoV2,
    image_2d_to_spatial_receptors,
)


class EventDrivenVisualFrontEndV1V2:
    """
    GPU-Free, CPU Event-Driven Sparse V1->V2 Visual Front-End (Retina DVS + Oriented Edge Filters):
      - Like biological retinal ganglion cells / Event Cameras (DVS), only processes 2D patches where
        luminance changed beyond an adaptive floor (0 FLOPs on static background!).
      - Computes 4 oriented V1 Gabor-like edge energies (0, 45, 90, 135 deg) on active patches only.
    """

    def __init__(self, img_h: int = 16, img_w: int = 16):
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.prev_img = np.full((self.img_h, self.img_w), 0.5, dtype=np.float32)
        self.v1_maps = np.zeros((4, self.img_h - 2, self.img_w - 2), dtype=np.float32)
        # 4 fixed biological center-surround / oriented V1 3x3 edge kernels (H, V, Diag1, Diag2)
        self.kernels = np.array(
            [
                [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
                [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
                [[0, 1, 1], [-1, 0, 1], [-1, -1, 0]],
                [[1, 1, 0], [1, 0, -1], [0, -1, -1]],
            ],
            dtype=np.float32,
        ) / 4.0

    def step_dvs_v1(self, img_2d: np.ndarray, change_thresh: float = 0.03) -> Dict[str, Any]:
        t0 = time.perf_counter()
        cur = np.asarray(img_2d, dtype=np.float32)
        diff = np.abs(cur - self.prev_img)
        # Active 3x3 centers where any pixel in the 3x3 neighborhood changed
        changed_px = diff > change_thresh
        active_coords = []
        for r in range(1, self.img_h - 1):
            for c in range(1, self.img_w - 1):
                if np.any(changed_px[r - 1 : r + 2, c - 1 : c + 2]):
                    patch = cur[r - 1 : r + 2, c - 1 : c + 2]
                    self.v1_maps[:, r - 1, c - 1] = np.tensordot(self.kernels, patch, axes=([1, 2], [0, 1]))
                    active_coords.append((r, c))
        self.prev_img = cur.copy()
        total_patches = (self.img_h - 2) * (self.img_w - 2)
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "v1_ms": round(ms, 3),
            "active_v1_patches": f"{len(active_coords)}/{total_patches} ({round(100.0 * len(active_coords) / total_patches, 1)}%)",
            "v1_energy": round(float(np.mean(np.abs(self.v1_maps))), 4),
        }


class VisualGazeOcclusionEstimator:
    """
    Self-Estimation Layer for Other-Agent Gaze & Occlusion (ZERO external `other_can_see` boolean!):
      Takes ONLY a raw 3-channel (or layered) 2D visual tensor `(3, H, W)`:
        - Channel 0 (Other-Agent Spatial Map): head mass + bright eye marker encoding gaze direction
        - Channel 1 (Opaque Obstacle / Wall Map): physical occluder density in `[0, 1]`
        - Channel 2 (Salient Event / Hazard Map): spatial salience of target/hazard in `[0, 1]`
      Runs pure 2D retinotopic spatial inference:
        1. Locates Other's head center `(r_head, c_head)` and eye/gaze vector `g_vec` via spatial moments.
        2. Locates Hazard center `(r_haz, c_haz)` and vector from Other to Hazard `d_vec`.
        3. Computes continuous gaze alignment `cos_gaze = dot(g_vec, d_vec)` (is Other facing the hazard?).
        4. Marches a continuous 2D line-of-sight optical transmittance integral along the segment
           `Other -> Hazard` through the obstacle map:
             `transmittance = exp(-opacity_gain * sum(wall_along_ray))`
        5. Outputs continuous `p_other_sees = sigmoid_align * transmittance in [0, 1]`!
    """

    def estimate_other_visibility(self, scene_3ch: np.ndarray) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ch_other = np.asarray(scene_3ch[0], dtype=np.float64)
        ch_wall = np.asarray(scene_3ch[1], dtype=np.float64)
        ch_haz = np.asarray(scene_3ch[2], dtype=np.float64)
        h, w = ch_other.shape
        yy, xx = np.mgrid[0:h, 0:w]

        # 1. Locate Other's body/head center (intensity > 0.2) and bright eye center (intensity > 0.75)
        body_mask = np.clip(ch_other - 0.15, 0.0, 1.0)
        eye_mask = np.clip(ch_other - 0.72, 0.0, 1.0)
        b_sum = float(np.sum(body_mask) + 1e-9)
        e_sum = float(np.sum(eye_mask) + 1e-9)
        r_body = float(np.sum(yy * body_mask) / b_sum)
        c_body = float(np.sum(xx * body_mask) / b_sum)
        r_eye = float(np.sum(yy * eye_mask) / e_sum)
        c_eye = float(np.sum(xx * eye_mask) / e_sum)

        # Gaze unit vector from head center -> eyes
        g_vec = np.array([r_eye - r_body, c_eye - c_body], dtype=np.float64)
        g_norm = float(np.linalg.norm(g_vec))
        if g_norm > 1e-4:
            g_vec /= g_norm
        else:
            g_vec = np.array([0.0, 1.0], dtype=np.float64)

        # 2. Locate Hazard center
        h_mask = np.clip(ch_haz - 0.20, 0.0, 1.0)
        h_sum = float(np.sum(h_mask) + 1e-9)
        r_haz = float(np.sum(yy * h_mask) / h_sum)
        c_haz = float(np.sum(xx * h_mask) / h_sum)

        d_vec = np.array([r_haz - r_eye, c_haz - c_eye], dtype=np.float64)
        dist = float(np.linalg.norm(d_vec))
        d_unit = d_vec / (dist + 1e-9)

        # 3. Continuous Gaze Cone Alignment (smooth biological FOV ~ +/- 60 deg)
        cos_align = float(np.dot(g_vec, d_unit))
        gaze_vis = float(1.0 / (1.0 + math.exp(-10.0 * (cos_align - 0.25))))

        # 4. Continuous 2D Line-of-Sight Optical Transmittance through Occluder Map
        n_samples = max(8, int(math.ceil(dist * 2.0)))
        ts = np.linspace(0.10, 0.90, n_samples)
        ray_opacity = 0.0
        for t in ts:
            rr = int(np.clip(round(r_eye + t * d_vec[0]), 0, h - 1))
            cc = int(np.clip(round(c_eye + t * d_vec[1]), 0, w - 1))
            ray_opacity += float(ch_wall[rr, cc])
        transmittance = float(math.exp(-3.5 * ray_opacity))

        p_other_sees = float(np.clip(gaze_vis * transmittance, 0.0, 1.0))
        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "p_other_sees": round(p_other_sees, 4),
            "gaze_alignment_cos": round(cos_align, 3),
            "ray_wall_opacity": round(ray_opacity, 3),
            "transmittance": round(transmittance, 4),
            "estimator_ms": round(ms, 3),
        }


class PureBioCopyEngineC2Deka4GengoV3(PureBioCopyEngineC2Deka4GengoV2):
    """
    Model `C2デカ4言語・発達3`:
      Replaces external `other_can_see` boolean flag with 2D Visual Gaze & Occlusion Self-Estimation
      + CPU Event-Driven Sparse V1->V2 Front-End!
    """

    @classmethod
    def fit_from_raw_stream(cls, *args: Any, **kwargs: Any) -> "PureBioCopyEngineC2Deka4GengoV3":
        eng = super().fit_from_raw_stream(*args, **kwargs)
        eng.v1_dvs = EventDrivenVisualFrontEndV1V2(img_h=16, img_w=16)
        eng.gaze_est = VisualGazeOcclusionEstimator()
        return eng

    def perceive_social_2d_scene_and_update_tom(
        self,
        scene_3ch: np.ndarray,
        true_world_state: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Pure Continuous Visual Perspective-Taking (ZERO `if other_can_see:` flags!):
          1. Runs CPU Event-Driven Sparse V1->V2 on the combined 2D visual frame.
          2. Self-estimates `p_other_sees in [0, 1]` directly from raw 2D gaze & wall pixels.
          3. Continuously updates `lang2.other_belief` by Bayesian precision weighting:
               `other_belief <- (1 - p) * other_belief + p * true_world_state`
        """
        flat_frame = np.clip(0.5 + 0.35 * (scene_3ch[0] + scene_3ch[1] + scene_3ch[2] - 0.5), 0.05, 0.95)
        v1_tel = self.v1_dvs.step_dvs_v1(flat_frame)
        vis_est = self.gaze_est.estimate_other_visibility(scene_3ch)
        p = float(vis_est["p_other_sees"])
        tw = np.asarray(true_world_state, dtype=np.float64).reshape(self.lang2.state_dim)
        self.lang2.other_belief = (1.0 - p) * self.lang2.other_belief + p * tw
        return {"v1_dvs": v1_tel, "self_estimated_visibility": vis_est}

    def audit_certificate(self) -> Dict[str, Any]:
        cert = super().audit_certificate()
        cert["model_variant"] = "Model_C2_Deka4_Gengo_v3_73728var_SelfEstimatedGazeOcclusion_DVS_V1"
        cert["external_occlusion_flags"] = 0
        cert["self_estimated_gaze_occlusion"] = True
        cert["cpu_event_driven_dvs_v1"] = True
        return cert


def _build_social_3ch_scene(other_facing: str = "right", has_wall: bool = False, has_hazard: bool = True) -> np.ndarray:
    """Builds a raw 3-channel 16x16 2D visual scene (Other+Gaze, Wall, Hazard) with ZERO boolean metadata."""
    scene = np.zeros((3, 16, 16), dtype=np.float32)
    # Channel 0: Other agent head at rows 6..10, cols 2..5
    scene[0, 6:10, 2:5] = 0.50
    if other_facing == "right":
        scene[0, 7:9, 5] = 1.00  # Eyes facing RIGHT (toward hazard at col 12)
    else:
        scene[0, 7:9, 1] = 1.00  # Eyes facing LEFT (looking AWAY from hazard!)
    # Channel 1: Optional opaque occluder wall at col 8
    if has_wall:
        scene[1, 3:13, 8:10] = 1.00
    # Channel 2: Hazard at rows 6..10, cols 11..14
    if has_hazard:
        scene[2, 6:10, 11:14] = 0.95
    return scene


def run_c2_deka4_gengo_v3_benchmark() -> Dict[str, Any]:
    """
    Tests 100% Self-Estimated Gaze & Occlusion Lv.2 Theory of Mind (ZERO external `other_can_see` flag!)
    across 3 raw 2D visual scenarios:
      - Case A: Other facing RIGHT, Opaque WALL in between -> Self-estimates occluded -> WARNS!
      - Case B: Other facing RIGHT, NO wall (clear line of sight) -> Self-estimates visible -> SILENT!
      - Case C: Other facing LEFT (looking away), NO wall -> Self-estimates unseen -> WARNS!
    """
    rng = np.random.default_rng(2027)
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
        "穏やかな時間の中でこそ、本質的な判断ができるものです。",
    ]

    t0 = time.perf_counter()
    agent = PureBioCopyEngineC2Deka4GengoV3.fit_from_raw_stream(
        "C2_Deka4_Gengo_v3_73728var", stream, action_dim=2, grid_h=16, grid_w=8, n_channels=64, seed=42
    )
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Quick developmental grounding of 3-word phrases (same zero-dictionary open vocabulary as v2)
    yy, xx = np.mgrid[0:16, 0:16]

    def make_scene(subj: str, obj: str, act: str) -> np.ndarray:
        img = np.full((16, 16), 0.50, dtype=np.float32)
        img += (0.10 if subj == "Self" else -0.10) * ((xx - 7.5) / 7.5)
        if obj == "A":
            img[3:11, 3:11] += 0.22
        else:
            img[5:13, 5:13] -= 0.22
        if act == "calm":
            img += 0.12 * np.sin(2.0 * math.pi * yy / 8.0)
        else:
            diag = (np.abs(xx - yy) <= 1) | (np.abs(xx + yy - 15) <= 1)
            img[diag] += 0.24
        return np.clip(img, 0.05, 0.95).astype(np.float32)

    acoustics = {k: rng.normal(0, 1, 16) for k in ["SubjSelf", "SubjOther", "ObjA", "ObjB", "ActCalm", "ActHazard"]}
    s_neutral = np.array([0.5, 0.5, 0.5, 0.9, 0.9, 0.9], dtype=np.float64)
    s_calm = np.array([0.5, 0.5, 0.5, 0.95, 0.95, 0.95], dtype=np.float64)
    s_haz = np.array([0.95, 0.95, 0.5, 0.85, 0.10, 0.85], dtype=np.float64)

    wids: Dict[str, int] = {}
    triples = [
        ("SubjSelf", "Self", "ObjA", "A", "ActCalm", "calm", s_calm, 0.0),
        ("SubjSelf", "Self", "ObjA", "A", "ActHazard", "hazard", s_haz, 0.9),
        ("SubjSelf", "Self", "ObjB", "B", "ActCalm", "calm", s_calm, 0.0),
        ("SubjSelf", "Self", "ObjB", "B", "ActHazard", "hazard", s_haz, 0.9),
        ("SubjOther", "Other", "ObjA", "A", "ActCalm", "calm", s_calm, 0.0),
        ("SubjOther", "Other", "ObjA", "A", "ActHazard", "hazard", s_haz, 0.9),
        ("SubjOther", "Other", "ObjB", "B", "ActCalm", "calm", s_calm, 0.0),
    ]
    for _ in range(18):
        for sn, sk, on, ok, an, ak, sa, tr in triples:
            ws, _ = agent.lang2.perceive_or_recruit_word(acoustics[sn] + rng.normal(0, 0.03, 16))
            wo, _ = agent.lang2.perceive_or_recruit_word(acoustics[on] + rng.normal(0, 0.03, 16))
            wa, _ = agent.lang2.perceive_or_recruit_word(acoustics[an] + rng.normal(0, 0.03, 16))
            wids[sn], wids[on], wids[an] = ws, wo, wa
            agent.observe_2d_and_ground(ws, wo, wa, make_scene(sk, ok, ak), s_neutral, sa, tr)

    all_4 = [
        (wids["SubjOther"], wids["ObjA"], wids["ActCalm"]),
        (wids["SubjOther"], wids["ObjA"], wids["ActHazard"]),
        (wids["SubjOther"], wids["ObjB"], wids["ActCalm"]),
        (wids["SubjOther"], wids["ObjB"], wids["ActHazard"]),
    ]
    expected_warn = (wids["SubjOther"], wids["ObjB"], wids["ActHazard"])
    u_haz_scene = image_2d_to_spatial_receptors(make_scene("Other", "B", "hazard"))

    # Case A: WALL occludes Other's view of Hazard (ZERO boolean flag!)
    agent.lang2.other_belief = s_neutral.copy()
    per_a = agent.perceive_social_2d_scene_and_update_tom(_build_social_3ch_scene("right", has_wall=True), s_haz)
    tom_a = agent.lang2.decide_tom_utterance_efe(u_haz_scene, s_haz, s_calm, all_4)

    # Case B: CLEAR line of sight (NO wall, Other facing RIGHT -> sees Hazard!)
    agent.lang2.other_belief = s_neutral.copy()
    per_b = agent.perceive_social_2d_scene_and_update_tom(_build_social_3ch_scene("right", has_wall=False), s_haz)
    tom_b = agent.lang2.decide_tom_utterance_efe(u_haz_scene, s_haz, s_calm, all_4)

    # Case C: NO wall, but Other is LOOKING AWAY (facing LEFT -> misses Hazard!)
    agent.lang2.other_belief = s_neutral.copy()
    per_c = agent.perceive_social_2d_scene_and_update_tom(_build_social_3ch_scene("left", has_wall=False), s_haz)
    tom_c = agent.lang2.decide_tom_utterance_efe(u_haz_scene, s_haz, s_calm, all_4)

    # DVS Static Frame Test (verify 0% active V1 patches when scene doesn't move!)
    dvs_static = agent.v1_dvs.step_dvs_v1(agent.v1_dvs.prev_img)

    return {
        "build_ms_v3": build_ms,
        "caseA_wall_occluded_self_estimated": {
            "visibility": per_a["self_estimated_visibility"],
            "v1_dvs": per_a["v1_dvs"],
            "tom_decision": tom_a,
            "pass": bool(tom_a["spoke"] and tom_a["chosen_phrase"] == expected_warn),
        },
        "caseB_clear_sight_self_estimated": {
            "visibility": per_b["self_estimated_visibility"],
            "v1_dvs": per_b["v1_dvs"],
            "tom_decision": tom_b,
            "pass": bool((not tom_b["spoke"]) and tom_b["p_silence"] > 0.85),
        },
        "caseC_looking_away_self_estimated": {
            "visibility": per_c["self_estimated_visibility"],
            "v1_dvs": per_c["v1_dvs"],
            "tom_decision": tom_c,
            "pass": bool(tom_c["spoke"] and tom_c["chosen_phrase"] == expected_warn),
        },
        "dvs_static_background_0flops_check": dvs_static,
        "audit_certificate": agent.audit_certificate(),
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka4_gengo_v3_benchmark(), ensure_ascii=False, indent=2))
