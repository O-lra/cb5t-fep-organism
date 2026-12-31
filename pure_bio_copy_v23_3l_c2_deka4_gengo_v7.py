"""
Meu v23純 — Model C2-Deka4-Gengo-v7 (`pure_bio_copy_v23_3l_c2_deka4_gengo_v7.py`, C2デカ4言語・発達7):
  Adds **Challenge-Driven Self-Curriculum Learning (`課題学習`) + Multi-View IT Sub-Prototypes
  + Biological RGB Color-Opponent Channels (Lum, R-G, B-Y)** on top of `発達6` (`32x32 / 64x64 / 128x128`):

    1. **Active Epistemic Challenge-Driven Curriculum (`ActiveChallengeCurriculum`)**:
         Tracks the agent's own error rate across 4 difficulty axes (`shift`, `lighting`, `occlusion`,
         `combined_4way`) and allocates developmental practice via softmax over its own deficit
         (`ZERO` hardcoded schedules — focuses practice where prediction error is highest!).
    2. **Multi-View IT Sub-Prototypes (Logothetis-style View-Tuned IT Neurons, ZERO backprop!)**:
         Instead of blurring all views into 1 average vector per object, IT recruits a new view-tuned
         sub-prototype neuron whenever a hard/challenging view causes a misclassification or low margin
         (capped at `max_views_per_obj=6`), and refines existing sub-prototypes via local Hebbian/Oja!
    3. **Biological RGB Color-Opponent Processing (`Lum`, `R-G`, `B-Y`)**:
         Supports BOTH grayscale and 3-channel RGB scenes (`32x32`, `64x64`, `128x128`) on single CPU!
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v3 import PureBioCopyEngineC2Deka4GengoV3
from pure_bio_copy_v23_3l_c2_deka4_gengo_v4 import VSARecursiveSyntaxEngine
from pure_bio_copy_v23_3l_c2_deka4_gengo_v6 import (
    MultiResVentralStreamV1V2V4IT,
    draw_object_multires,
)


class ChallengeLearningVentralStream(MultiResVentralStreamV1V2V4IT):
    """
    Upgrades `MultiResVentralStreamV1V2V4IT` with:
      - Multi-View IT Sub-Prototypes (recruited on high-error / challenging views — ZERO backprop!)
      - Biological RGB Color-Opponent signature (`R-G`, `B-Y` foreground chromaticity appended to IT)
    """

    def __init__(
        self,
        img_size: int = 32,
        n_v2: int = 48,
        n_v4: int = 64,
        out_cortex_ch: int = 64,
        max_views_per_obj: int = 6,
        seed: int = 42,
    ):
        super().__init__(img_size=img_size, n_v2=n_v2, n_v4=n_v4, out_cortex_ch=out_cortex_ch, seed=seed)
        self.max_views_per_obj = int(max_views_per_obj)
        # Multi-view IT memory: obj_id -> list of view-tuned sub-prototype vectors
        self.it_views: Dict[str, List[np.ndarray]] = {}
        self.it_view_counts: Dict[str, List[float]] = {}
        # Expand IT dim by +4 for biological RGB color-opponent channels (Lum, R-G, B-Y, Saturation)
        self.color_dim = 4
        self.full_it_dim = self.it_dim + self.color_dim
        self.it_running_mean = np.zeros(self.full_it_dim, dtype=np.float32)
        self.W_full_it_to_cortex = self.rng.normal(
            0.0, 1.0 / math.sqrt(self.full_it_dim), size=(self.full_it_dim, self.out_cortex_ch)
        ).astype(np.float32)

    def _extract_lum_and_color(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Handles both `(H, W)` grayscale and `(H, W, 3)` RGB via biological opponent channels (Lum, R-G, B-Y)."""
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 2:
            return arr, np.zeros(self.color_dim, dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        rg = r - g
        by = 0.5 * (r + g) - b
        # Focus chromaticity on salient foreground pixels (deviation from median luminance)
        bg = float(np.median(lum))
        fg_w = np.clip(np.abs(lum - bg) * 4.0, 0.0, 1.0)
        w_sum = float(np.sum(fg_w) + 1e-6)
        c_vec = np.array(
            [
                float(np.sum(fg_w * (lum - bg)) / w_sum),
                float(np.sum(fg_w * rg) / w_sum),
                float(np.sum(fg_w * by) / w_sum),
                float(np.sum(fg_w * np.sqrt(rg * rg + by * by + 1e-6)) / w_sum),
            ],
            dtype=np.float32,
        )
        return lum, c_vec

    def encode_to_it(self, img: np.ndarray, plastic: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        lum, color_vec = self._extract_lum_and_color(img)
        shape_it, _, _ = super().encode_to_it(lum, plastic=plastic)
        full_it = np.concatenate([shape_it, 0.65 * color_vec]).astype(np.float32)
        full_it /= float(np.linalg.norm(full_it) + 1e-8)
        cortex_u = np.clip(0.5 + 0.45 * np.tanh(full_it @ self.W_full_it_to_cortex), 0.05, 0.95).astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return full_it, cortex_u, round(ms, 3)

    def recognize_it(self, it_feat: np.ndarray) -> Tuple[str, float]:
        """Max-similarity across multi-view IT sub-prototypes (biological view-tuned IT cortex!)."""
        q = it_feat - self.it_running_mean
        qn = float(np.linalg.norm(q) + 1e-8)
        best_id, best_sim = "", -1.0
        for oid, views in self.it_views.items():
            for proto in views:
                p = proto - self.it_running_mean
                sim = float(np.dot(q, p) / (qn * (float(np.linalg.norm(p)) + 1e-8)))
                if sim > best_sim:
                    best_sim = sim
                    best_id = oid
        return best_id, round(best_sim, 4)

    def ground_it_challenge(self, obj_id: str, it_feat: np.ndarray, recruit_sim_thresh: float = 0.78) -> bool:
        """
        Challenge-Driven Multi-View IT Plasticity (ZERO backprop!):
          - If this view is misclassified OR far from existing sub-prototypes of `obj_id`,
            recruits a brand-new view-tuned IT neuron (up to `max_views_per_obj`)!
          - Otherwise refines the closest matching sub-prototype via local Hebbian/Oja.
        Returns True if a new view sub-prototype was recruited.
        """
        self.it_total_seen += 1.0
        self.it_running_mean += (it_feat - self.it_running_mean) / self.it_total_seen
        if obj_id not in self.it_views:
            self.it_views[obj_id] = [it_feat.copy()]
            self.it_view_counts[obj_id] = [1.0]
            return True

        pred, _ = self.recognize_it(it_feat)
        views = self.it_views[obj_id]
        q = it_feat - self.it_running_mean
        qn = float(np.linalg.norm(q) + 1e-8)
        sims = [
            float(np.dot(q, v - self.it_running_mean) / (qn * (float(np.linalg.norm(v - self.it_running_mean)) + 1e-8)))
            for v in views
        ]
        best_k = int(np.argmax(sims))
        if (pred != obj_id or sims[best_k] < recruit_sim_thresh) and len(views) < self.max_views_per_obj:
            views.append(it_feat.copy())
            self.it_view_counts[obj_id].append(1.0)
            return True

        # Local Hebbian refinement of the closest sub-prototype
        self.it_view_counts[obj_id][best_k] += 1.0
        lr = max(0.08, 0.8 / self.it_view_counts[obj_id][best_k])
        views[best_k] = (1.0 - lr) * views[best_k] + lr * it_feat
        return False


def _draw_rgb_cluttered_object(obj_class: str, size: int = 64, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Renders a colored RGB object on a noisy colored background (real-camera color test!)."""
    if rng is None:
        rng = np.random.default_rng(0)
    mask_img = draw_object_multires(
        obj_class,
        size=size,
        dx_frac=float(rng.uniform(-0.22, 0.22)),
        dy_frac=float(rng.uniform(-0.22, 0.22)),
        occlude_bar=bool(rng.uniform() < 0.35),
        noise_std=0.0,
    )
    fg = np.clip((mask_img - 0.15) / 0.70, 0.0, 1.0)[:, :, None]
    # Cluttered noisy warm/cool background
    bg_rgb = np.array([0.22, 0.24, 0.26], dtype=np.float32)[None, None, :] + rng.normal(
        0.0, 0.04, size=(size, size, 3)
    ).astype(np.float32)
    palette = {
        "cup": np.array([0.20, 0.55, 0.90], dtype=np.float32),      # Blue cup
        "cross": np.array([0.92, 0.18, 0.15], dtype=np.float32),    # Red hazard cross
        "ring": np.array([0.20, 0.82, 0.35], dtype=np.float32),     # Green wheel/ring
        "triangle": np.array([0.92, 0.80, 0.18], dtype=np.float32), # Yellow roof/triangle
    }
    rgb = bg_rgb * (1.0 - fg) + palette[obj_class][None, None, :] * fg
    return np.clip(rgb, 0.02, 0.98)


def run_challenge_curriculum_for_resolution(size: int, seed: int = 42) -> Dict[str, Any]:
    """
    Runs Active Epistemic Challenge-Driven Learning (`課題学習`) at `size x size`:
      - Phase 1: Unsupervised V2/V4 development (15 epochs)
      - Phase 2: Self-Directed Challenge Curriculum (40 rounds):
          Agent samples its weakest challenge axis (`shift`, `lighting`, `occlusion`, `combined_4way`)
          via softmax over its own live error deficit and recruits multi-view IT neurons where it fails!
      - Phase 3: Unseen Held-Out Evaluation on all 4 hard conditions + extreme double-stress cross!
    """
    rng = np.random.default_rng(seed + size)
    classes = ["cup", "cross", "ring", "triangle"]
    vis = ChallengeLearningVentralStream(img_size=size, n_v2=48, n_v4=64, out_cortex_ch=64, max_views_per_obj=6, seed=seed)

    def gen_axis(axis: str, cls_name: str) -> np.ndarray:
        if axis == "shift":
            return draw_object_multires(
                cls_name, size=size,
                dx_frac=float(rng.choice([-0.32, -0.26, 0.26, 0.32])),
                dy_frac=float(rng.choice([-0.32, 0.32])),
            )
        if axis == "lighting":
            return draw_object_multires(
                cls_name, size=size,
                dx_frac=float(rng.uniform(-0.15, 0.15)), dy_frac=float(rng.uniform(-0.15, 0.15)),
                brightness=float(rng.choice([-0.25, 0.25])), contrast=float(rng.uniform(0.35, 0.55)),
            )
        if axis == "occlusion":
            return draw_object_multires(
                cls_name, size=size,
                dx_frac=float(rng.uniform(-0.15, 0.15)), dy_frac=float(rng.uniform(-0.15, 0.15)),
                occlude_bar=True,
            )
        # combined_4way (shift + occlusion + dim lighting + sensor noise!)
        return draw_object_multires(
            cls_name, size=size,
            dx_frac=float(rng.choice([-0.25, 0.25])), dy_frac=float(rng.choice([-0.22, 0.22])),
            brightness=-0.15, contrast=0.55, occlude_bar=True, noise_std=0.06, rng=rng,
        )

    t0 = time.perf_counter()
    # Phase 1: Unsupervised V2/V4 maturation
    for _ in range(14):
        for cls_name in classes:
            im = draw_object_multires(
                cls_name, size=size,
                dx_frac=float(rng.uniform(-0.22, 0.22)), dy_frac=float(rng.uniform(-0.22, 0.22)),
                brightness=float(rng.uniform(-0.12, 0.12)), contrast=float(rng.uniform(0.65, 1.1)),
                noise_std=0.02, rng=rng,
            )
            vis.encode_to_it(im, plastic=True)

    # Phase 2: Active Epistemic Challenge-Driven Curriculum (self-focuses on weakest axes!)
    axes = ["shift", "lighting", "occlusion", "combined_4way"]
    err_ema = np.full(len(axes), 0.75, dtype=np.float64)
    axis_practice_counts = {a: 0 for a in axes}
    recruited_total = 0

    for _ in range(44):
        logits = err_ema / 0.25
        logits -= float(np.max(logits))
        p_ax = np.exp(logits)
        p_ax /= float(np.sum(p_ax))
        ax_i = int(rng.choice(len(axes), p=p_ax))
        ax_name = axes[ax_i]
        axis_practice_counts[ax_name] += 1

        errs_this_round = 0
        for cls_name in classes:
            im = gen_axis(ax_name, cls_name)
            it_f, _, _ = vis.encode_to_it(im, plastic=False)
            pred, _ = vis.recognize_it(it_f)
            if pred != cls_name:
                errs_this_round += 1
            if vis.ground_it_challenge(cls_name, it_f):
                recruited_total += 1
        err_ema[ax_i] = 0.75 * err_ema[ax_i] + 0.25 * (errs_this_round / len(classes))
    train_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # Phase 3: Fresh Unseen Test Evaluation
    results = {}
    ms_all = []
    for ax in axes:
        ok, tot = 0, 0
        for cls_name in classes:
            for _ in range(8):
                im = gen_axis(ax, cls_name)
                it_f, _, ms = vis.encode_to_it(im, plastic=False)
                ms_all.append(ms)
                pred, _ = vis.recognize_it(it_f)
                ok += int(pred == cls_name)
                tot += 1
        results[f"acc_{ax}_pct"] = round(100.0 * ok / tot, 1)

    stress_im = draw_object_multires("cross", size=size, dx_frac=0.28, dy_frac=-0.24, occlude_bar=True)
    it_s, cortex_u_s, stress_ms = vis.encode_to_it(stress_im, plastic=False)
    rec_s, sim_s = vis.recognize_it(it_s)

    return {
        "resolution": f"{size}x{size}",
        "challenge_train_ms": train_ms,
        "avg_ms_per_frame_cpu": round(float(np.mean(ms_all)), 2),
        "self_allocated_practice_counts": axis_practice_counts,
        "it_view_subprototypes_recruited": recruited_total,
        **results,
        "extreme_stress_shifted_occluded_cross": {
            "recognized": rec_s,
            "correct": (rec_s == "cross"),
            "similarity": sim_s,
            "ms": stress_ms,
        },
        "cortex_u_sample": cortex_u_s,
    }


def run_c2_deka4_gengo_v7_benchmark() -> Dict[str, Any]:
    """Benchmarks Challenge-Driven Learning across 32x32, 64x64, 128x128 + RGB Cluttered Color Test!"""
    t0 = time.perf_counter()
    r32 = run_challenge_curriculum_for_resolution(32, seed=42)
    r64 = run_challenge_curriculum_for_resolution(64, seed=42)
    r128 = run_challenge_curriculum_for_resolution(128, seed=42)

    # Bonus: RGB Color-Opponent Test on 64x64 noisy cluttered colored backgrounds (32 test frames)
    rng = np.random.default_rng(777)
    classes = ["cup", "cross", "ring", "triangle"]
    vis_rgb = ChallengeLearningVentralStream(img_size=64, n_v2=32, n_v4=48, max_views_per_obj=4, seed=77)
    for ep in range(10):
        for c in classes:
            im = _draw_rgb_cluttered_object(c, size=64, rng=rng)
            it_f, _, _ = vis_rgb.encode_to_it(im, plastic=(ep < 5))
            if ep >= 5:
                vis_rgb.ground_it_challenge(c, it_f)
    rgb_ok, rgb_ms = 0, []
    for c in classes:
        for _ in range(8):
            im = _draw_rgb_cluttered_object(c, size=64, rng=rng)
            it_f, _, ms = vis_rgb.encode_to_it(im, plastic=False)
            rgb_ms.append(ms)
            pred, _ = vis_rgb.recognize_it(it_f)
            rgb_ok += int(pred == c)

    # E2E into 73,728-var cortex + VSA
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
    ]
    eng = PureBioCopyEngineC2Deka4GengoV3.fit_from_raw_stream(
        "C2_Deka4_Gengo_v7_ChallengeLearning", stream, action_dim=2, grid_h=16, grid_w=8, n_channels=64, seed=42
    )
    vsa = VSARecursiveSyntaxEngine(dim=1024, seed=42)
    cort_tel = eng.cortex.step_event_driven(r128.pop("cortex_u_sample"))
    r32.pop("cortex_u_sample")
    r64.pop("cortex_u_sample")
    rec_128 = r128["extreme_stress_shifted_occluded_cross"]["recognized"]
    nested = vsa.encode_clause("self", "sees", embedded_clause=vsa.encode_clause(rec_128, "is", obj_id="hazard"))

    return {
        "total_benchmark_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "res_32x32": r32,
        "res_64x64": r64,
        "res_128x128": r128,
        "rgb_cluttered_color_64x64": {
            "acc_pct": round(100.0 * rgb_ok / 32.0, 1),
            "avg_ms_per_frame_cpu": round(float(np.mean(rgb_ms)), 2),
        },
        "e2e_128x128_to_73728var_cortex_and_vsa": {
            "total_ode_vars": eng.cortex.total_ode_vars,
            "active_columns": f"{cort_tel['active_columns']}/{eng.cortex.n_columns} ({cort_tel['active_ratio_pct']}%)",
            "vsa_unpacked": vsa.unpack_recursive(nested, max_depth=3),
        },
        "audit": {
            "challenge_driven_self_curriculum": True,
            "multi_view_it_subprototypes": True,
            "rgb_color_opponent_channels": True,
            "backprop_used": False,
            "external_pretrained_weights": False,
            "gpu_used": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka4_gengo_v7_benchmark(), ensure_ascii=False, indent=2))
