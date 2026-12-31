"""
Meu v23純 — Model C2-Deka4-Gengo-v6 (`pure_bio_copy_v23_3l_c2_deka4_gengo_v6.py`, C2デカ4言語・発達6):
  Upgrades `発達5` (`V1->V2->V4->IT`) with 3 major breakthroughs — ZERO backprop, ZERO external weights, single CPU:

    1. **Figure-Ground / Occluder Suppression Layer (`FigureGroundLayer`, placed before V1)**:
         Biological end-stopping / border-ownership surround suppression detects frame-spanning
         low-variance occluder bands (vertical/horizontal bars) purely from local 2D column/row
         statistics (ZERO hardcoded bar coords, ZERO labels!) and masks out their artificial edges
         before V1 Gabor filtering!
    2. **Repeated Multi-Epoch Visual Development (`train_repeated_experience`)**:
         Repeated developmental exposure across shifts, lighting, noise, and partial occlusions lets
         V2 (32 motifs), V4 (48 parts), and IT prototypes mature stably via local Hebbian + Oja +
         Homeostatic Conscience (ZERO backprop!).
    3. **Unified Multi-Resolution Support (`32x32`, `64x64`, AND `128x128`) on Single CPU**:
         Scales resolution-adaptive Gabor stride & complex-cell pooling so `32x32`, `64x64`, and
         `128x128` images all feed cleanly into the same `V1 -> V2 -> V4 -> IT -> 73,728-var Cortex + VSA`
         pipeline in real-time on a single CPU!
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from pure_bio_copy_v23_3l_c2_deka4_gengo_v3 import PureBioCopyEngineC2Deka4GengoV3
from pure_bio_copy_v23_3l_c2_deka4_gengo_v4 import VSARecursiveSyntaxEngine
from pure_bio_copy_v23_3l_c2_deka4_gengo_v5 import _build_gabor_bank, _max_pool_2d


class FigureGroundOccluderLayer:
    """
    Biological Border-Ownership / End-Stopping Figure-Ground Layer (ZERO labels, ZERO backprop!):
      - Distinguishes bounded foreground objects from background and frame-spanning opaque occluders:
        1. Estimates global background intensity via median (robust to foreground & occluders).
        2. Detects frame-spanning uniform occluder columns/rows (where variance along the full axis is
           abnormally low while deviating from background, or solid dark/bright bars crossing the entire frame)
           and smoothly masks their artificial border edges before V1!
    """

    def segment_foreground(self, img_2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(img_2d, dtype=np.float32)
        bg = float(np.median(arr))
        global_sd = float(np.std(arr)) + 1e-4

        # Foreground energy relative to background
        fg = arr - bg
        # Noise-adaptive occluder bar detection:
        #   Quiet background columns define the sensor noise floor `bg_col_std`.
        #   Object columns contain BOTH background + bright foreground -> HIGH col_std.
        #   A frame-spanning solid occluder bar has LOW col_std (~noise floor) AND coherent shift from `bg`!
        col_std = np.std(arr, axis=0)
        col_mean = np.mean(arr, axis=0)
        bg_col_std = float(np.percentile(col_std, 20)) + 0.012
        col_is_bar = (col_std < 1.45 * bg_col_std) & (np.abs(col_mean - bg) > max(0.035, 0.9 * bg_col_std))
        pad = max(1, arr.shape[1] // 32)
        mask = np.ones_like(arr, dtype=np.float32)
        if np.any(col_is_bar):
            bar_idx = np.flatnonzero(col_is_bar)
            for c in bar_idx:
                c0, c1 = max(0, int(c) - pad), min(arr.shape[1], int(c) + pad + 1)
                mask[:, c0:c1] = 0.0

        row_std = np.std(arr, axis=1)
        row_mean = np.mean(arr, axis=1)
        bg_row_std = float(np.percentile(row_std, 20)) + 0.012
        row_is_bar = (row_std < 1.45 * bg_row_std) & (np.abs(row_mean - bg) > max(0.035, 0.9 * bg_row_std))
        if np.any(row_is_bar):
            bar_idx = np.flatnonzero(row_is_bar)
            for r in bar_idx:
                r0, r1 = max(0, int(r) - pad), min(arr.shape[0], int(r) + pad + 1)
                mask[r0:r1, :] = 0.0

        cleaned = fg * mask
        norm_sd = float(np.std(cleaned)) + 1e-4
        return (cleaned / norm_sd).astype(np.float32), mask


class MultiResVentralStreamV1V2V4IT:
    """
    Multi-Resolution (`32x32`, `64x64`, `128x128`) Backprop-Free Visual Stream:
      Retina/LGN -> FigureGround -> V1 (8-Gabor + Max) -> V2 (32 Hebbian/Oja) -> V4 (48 Hebbian/Oja) -> IT!
    """

    def __init__(self, img_size: int = 32, n_v2: int = 32, n_v4: int = 48, out_cortex_ch: int = 64, seed: int = 42):
        assert img_size in (32, 64, 128), "Supported resolutions: 32, 64, 128"
        self.img_size = int(img_size)
        self.n_v2 = int(n_v2)
        self.n_v4 = int(n_v4)
        self.out_cortex_ch = int(out_cortex_ch)
        self.rng = np.random.default_rng(seed + 6160 + img_size)

        self.fg_layer = FigureGroundOccluderLayer()
        # Scale-matched Retinal Ganglion pooling (`32->1x`, `64->2x`, `128->4x`) after native-res Figure-Ground!
        self.v1_filters = _build_gabor_bank(n_orient=8, ksize=5)
        self.retinal_pool = self.img_size // 32
        self.v1_pool = 2

        self.W_v2 = np.zeros((self.n_v2, 72), dtype=np.float32)
        self.v2_imprinted = 0
        self.v2_usage = np.full(self.n_v2, 1.0 / self.n_v2, dtype=np.float32)

        self.W_v4 = np.zeros((self.n_v4, 4 * self.n_v2), dtype=np.float32)
        self.v4_imprinted = 0
        self.v4_usage = np.full(self.n_v4, 1.0 / self.n_v4, dtype=np.float32)

        self.it_dim = 8 + 2 * self.n_v2 + 2 * self.n_v4
        self.it_prototypes: Dict[str, np.ndarray] = {}
        self.it_counts: Dict[str, float] = {}
        self.it_running_mean = np.zeros(self.it_dim, dtype=np.float32)
        self.it_total_seen = 0.0

        self.W_it_to_cortex = self.rng.normal(
            0.0, 1.0 / math.sqrt(self.it_dim), size=(self.it_dim, self.out_cortex_ch)
        ).astype(np.float32)

    def forward_v1(self, fg_norm: np.ndarray) -> np.ndarray:
        """Retinal Ganglion Receptive-Field Pooling (cancels high-freq noise!) -> Scale-Matched V1 Gabor + Max."""
        if self.retinal_pool > 1:
            p = self.retinal_pool
            h, w = fg_norm.shape
            ganglion = fg_norm.reshape(h // p, p, w // p, p).mean(axis=(1, 3))
            ganglion = ganglion / (float(np.std(ganglion)) + 1e-4)
        else:
            ganglion = fg_norm
        patches = sliding_window_view(ganglion, (5, 5))
        simple = np.abs(np.tensordot(patches, self.v1_filters, axes=([2, 3], [1, 2])))
        simple = simple / (np.linalg.norm(simple, axis=2, keepdims=True) + 0.40)
        simple = np.maximum(0.0, simple - 0.55 * float(np.mean(simple)))
        return _max_pool_2d(simple, pool=self.v1_pool)  # (14, 14, 8)

    def _imprint_or_hebbian_layer(
        self,
        flat_n: np.ndarray,
        active: np.ndarray,
        W: np.ndarray,
        n_imprinted: int,
        usage: np.ndarray,
        plastic: bool,
        lr: float,
        sigma: float,
    ) -> Tuple[np.ndarray, int, np.ndarray]:
        K = W.shape[0]
        if plastic and np.any(active):
            act_x = flat_n[active]
            order = self.rng.permutation(act_x.shape[0])
            for idx in order:
                if n_imprinted >= K:
                    break
                x = act_x[idx]
                if n_imprinted == 0 or float(np.max(W[:n_imprinted] @ x)) < 0.78:
                    W[n_imprinted] = x
                    n_imprinted += 1
            if n_imprinted > 0:
                sim_act = act_x @ W[:n_imprinted].T
                scores = sim_act - 0.8 * (usage[:n_imprinted][None, :] - 1.0 / n_imprinted)
                winners = np.argmax(scores, axis=1)
                counts = np.bincount(winners, minlength=K).astype(np.float32)
                usage = 0.90 * usage + 0.10 * (counts / max(1.0, float(np.sum(counts))))
                for k in np.unique(winners):
                    mean_x = np.mean(act_x[winners == k], axis=0)
                    W[k] += lr * (mean_x - W[k])
                    W[k] = np.maximum(W[k], 0.0)
                    W[k] /= float(np.linalg.norm(W[k]) + 1e-8)

        resp = np.zeros((flat_n.shape[0], K), dtype=np.float32)
        if n_imprinted > 0:
            sim = flat_n @ W[:n_imprinted].T
            dist2 = np.maximum(0.0, 2.0 - 2.0 * sim)
            resp[:, :n_imprinted] = np.exp(-dist2 / (2.0 * sigma * sigma)) * active[:, None].astype(np.float32)
        return resp, n_imprinted, usage

    def encode_to_it(self, img_2d: np.ndarray, plastic: bool = False) -> Tuple[np.ndarray, np.ndarray, float]:
        t0 = time.perf_counter()
        fg_norm, _ = self.fg_layer.segment_foreground(img_2d)
        v1 = self.forward_v1(fg_norm)

        # V2
        win2 = sliding_window_view(v1, (3, 3), axis=(0, 1))
        h2, w2 = win2.shape[0], win2.shape[1]
        flat2 = win2.transpose(0, 1, 3, 4, 2).reshape(h2 * w2, -1)
        n2 = np.linalg.norm(flat2, axis=1, keepdims=True)
        act2 = n2[:, 0] > max(0.22, 0.80 * float(np.mean(n2)))
        resp2, self.v2_imprinted, self.v2_usage = self._imprint_or_hebbian_layer(
            flat2 / (n2 + 1e-6), act2, self.W_v2, self.v2_imprinted, self.v2_usage, plastic, lr=0.08, sigma=0.48
        )
        v2 = _max_pool_2d(resp2.reshape(h2, w2, self.n_v2), pool=2)

        # V4
        win4 = sliding_window_view(v2, (2, 2), axis=(0, 1))
        h4, w4 = win4.shape[0], win4.shape[1]
        flat4 = win4.transpose(0, 1, 3, 4, 2).reshape(h4 * w4, -1)
        n4 = np.linalg.norm(flat4, axis=1, keepdims=True)
        act4 = n4[:, 0] > max(0.14, 0.70 * float(np.mean(n4)))
        resp4, self.v4_imprinted, self.v4_usage = self._imprint_or_hebbian_layer(
            flat4 / (n4 + 1e-6), act4, self.W_v4, self.v4_imprinted, self.v4_usage, plastic, lr=0.08, sigma=0.58
        )
        v4 = resp4.reshape(h4, w4, self.n_v4)

        def _u(v: np.ndarray) -> np.ndarray:
            return v / (float(np.linalg.norm(v)) + 1e-8)

        feat = np.concatenate(
            [
                0.20 * _u(v1.mean(axis=(0, 1))),
                1.8 * _u(v2.max(axis=(0, 1))),
                0.30 * _u(v2.mean(axis=(0, 1))),
                1.8 * _u(v4.max(axis=(0, 1))),
                0.30 * _u(v4.mean(axis=(0, 1))),
            ]
        ).astype(np.float32)
        it_feat = _u(feat)
        cortex_u = np.clip(0.5 + 0.45 * np.tanh(it_feat @ self.W_it_to_cortex), 0.05, 0.95).astype(np.float32)
        ms = (time.perf_counter() - t0) * 1000.0
        return it_feat, cortex_u, round(ms, 3)

    def ground_it_object(self, obj_id: str, it_feat: np.ndarray) -> None:
        self.it_total_seen += 1.0
        self.it_running_mean += (it_feat - self.it_running_mean) / self.it_total_seen
        if obj_id not in self.it_prototypes:
            self.it_prototypes[obj_id] = it_feat.copy()
            self.it_counts[obj_id] = 1.0
        else:
            self.it_counts[obj_id] += 1.0
            lr = max(0.06, 1.0 / self.it_counts[obj_id])
            self.it_prototypes[obj_id] = (1.0 - lr) * self.it_prototypes[obj_id] + lr * it_feat

    def recognize_it(self, it_feat: np.ndarray) -> Tuple[str, float]:
        q = it_feat - self.it_running_mean
        qn = float(np.linalg.norm(q) + 1e-8)
        best_id, best_sim = "", -1.0
        for oid, proto in self.it_prototypes.items():
            p = proto - self.it_running_mean
            sim = float(np.dot(q, p) / (qn * (float(np.linalg.norm(p)) + 1e-8)))
            if sim > best_sim:
                best_sim = sim
                best_id = oid
        return best_id, round(best_sim, 4)


def draw_object_multires(
    obj_class: str,
    size: int = 32,
    dx_frac: float = 0.0,
    dy_frac: float = 0.0,
    brightness: float = 0.0,
    contrast: float = 1.0,
    occlude_bar: bool = False,
    noise_std: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Resolution-independent 2D object renderer (`32x32`, `64x64`, `128x128`) in normalized coordinates."""
    img = np.full((size, size), 0.15, dtype=np.float32)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    # Normalize coordinates to [-1, 1]
    nx = (xx - (size - 1) / 2.0) / (size / 2.0) - dx_frac
    ny = (yy - (size - 1) / 2.0) / (size / 2.0) - dy_frac

    if obj_class == "cup":
        body = (np.abs(nx) <= 0.28) & (ny >= -0.25) & (ny <= 0.31)
        hollow = (np.abs(nx) <= 0.14) & (ny >= -0.25) & (ny <= 0.17)
        handle = (nx >= 0.28) & (nx <= 0.47) & (np.abs(ny) <= 0.16)
        img[body & (~hollow)] = 0.85
        img[handle] = 0.85
    elif obj_class == "cross":
        d1 = np.abs(nx - ny) <= 0.085
        d2 = np.abs(nx + ny) <= 0.085
        box = (np.abs(nx) <= 0.40) & (np.abs(ny) <= 0.40)
        img[(d1 | d2) & box] = 0.88
    elif obj_class == "ring":
        r2 = nx * nx + ny * ny
        img[(r2 >= 0.07) & (r2 <= 0.17)] = 0.86
    elif obj_class == "triangle":
        rel_y = ny + 0.34
        tri = (rel_y >= 0.0) & (rel_y <= 0.68) & (np.abs(nx) <= 0.65 * rel_y + 0.05)
        img[tri] = 0.87

    img = (img - 0.5) * contrast + 0.5 + brightness
    if occlude_bar:
        # Opaque vertical occluder bar (~12% width across full height, covering ~30% of the object!)
        cx_px = int(round((size - 1) / 2.0 + dx_frac * (size / 2.0)))
        bar_w = max(3, int(round(size * 0.12)))
        c0 = int(np.clip(cx_px - bar_w // 4, 2, size - bar_w - 2))
        img[:, c0 : c0 + bar_w] = 0.08
    if noise_std > 0.0 and rng is not None:
        img += rng.normal(0.0, noise_std, size=(size, size)).astype(np.float32)
    return np.clip(img, 0.02, 0.98)


def benchmark_single_resolution(size: int, n_train_epochs: int = 20, seed: int = 42) -> Dict[str, Any]:
    """Runs repeated multi-epoch developmental learning & 4 hard invariance tests at `size x size`."""
    rng = np.random.default_rng(seed + size)
    classes = ["cup", "cross", "ring", "triangle"]
    vis = MultiResVentralStreamV1V2V4IT(img_size=size, n_v2=48, n_v4=64, out_cortex_ch=64, seed=seed)

    t_tr = time.perf_counter()
    # Repeated developmental exposure (Phase 1A: clean unsupervised V2/V4 part development across shifts & lighting)
    for ep in range(n_train_epochs):
        for cls_name in classes:
            im = draw_object_multires(
                cls_name,
                size=size,
                dx_frac=float(rng.uniform(-0.18, 0.18)),
                dy_frac=float(rng.uniform(-0.18, 0.18)),
                brightness=float(rng.uniform(-0.12, 0.12)),
                contrast=float(rng.uniform(0.65, 1.1)),
                occlude_bar=False,
                noise_std=0.02,
                rng=rng,
            )
            vis.encode_to_it(im, plastic=True)

    # Phase 1B: Repeated IT grounding across views (10 epochs)
    for ep in range(10):
        for cls_name in classes:
            im = draw_object_multires(
                cls_name,
                size=size,
                dx_frac=float(rng.uniform(-0.18, 0.18)),
                dy_frac=float(rng.uniform(-0.18, 0.18)),
                brightness=float(rng.uniform(-0.12, 0.12)),
                contrast=float(rng.uniform(0.65, 1.1)),
                occlude_bar=(ep % 3 == 2),
                noise_std=0.03,
                rng=rng,
            )
            it_f, _, _ = vis.encode_to_it(im, plastic=False)
            vis.ground_it_object(cls_name, it_f)
    train_ms = round((time.perf_counter() - t_tr) * 1000.0, 1)

    def eval_cond(fn, n_per_cls: int = 8) -> Tuple[float, float]:
        ok, tot = 0, 0
        ms_list = []
        for cls_name in classes:
            for _ in range(n_per_cls):
                im = fn(cls_name)
                it_f, _, ms = vis.encode_to_it(im, plastic=False)
                ms_list.append(ms)
                pred, _ = vis.recognize_it(it_f)
                ok += int(pred == cls_name)
                tot += 1
        return round(100.0 * ok / tot, 1), round(float(np.mean(ms_list)), 2)

    acc_shift, ms_shift = eval_cond(
        lambda c: draw_object_multires(
            c, size=size, dx_frac=float(rng.choice([-0.32, -0.26, 0.26, 0.32])), dy_frac=float(rng.choice([-0.32, 0.32]))
        )
    )
    acc_light, ms_light = eval_cond(
        lambda c: draw_object_multires(
            c, size=size, dx_frac=float(rng.uniform(-0.15, 0.15)), dy_frac=float(rng.uniform(-0.15, 0.15)),
            brightness=float(rng.choice([-0.25, 0.25])), contrast=float(rng.uniform(0.35, 0.55)),
        )
    )
    acc_occ, ms_occ = eval_cond(
        lambda c: draw_object_multires(
            c, size=size, dx_frac=float(rng.uniform(-0.15, 0.15)), dy_frac=float(rng.uniform(-0.15, 0.15)), occlude_bar=True
        )
    )
    acc_combo, ms_combo = eval_cond(
        lambda c: draw_object_multires(
            c, size=size, dx_frac=float(rng.choice([-0.25, 0.25])), dy_frac=float(rng.choice([-0.22, 0.22])),
            brightness=-0.15, contrast=0.55, occlude_bar=True, noise_std=0.06, rng=rng,
        )
    )

    # Extreme double-stress E2E check: shifted + occluded cross!
    stress_im = draw_object_multires("cross", size=size, dx_frac=0.28, dy_frac=-0.24, occlude_bar=True)
    it_s, cortex_u_s, stress_ms = vis.encode_to_it(stress_im, plastic=False)
    rec_s, sim_s = vis.recognize_it(it_s)

    return {
        "resolution": f"{size}x{size}",
        "train_repeated_30epochs_ms": train_ms,
        "avg_ms_per_frame_cpu": round(float(np.mean([ms_shift, ms_light, ms_occ, ms_combo])), 2),
        "acc_large_shift_pct": acc_shift,
        "acc_lighting_contrast_pct": acc_light,
        "acc_partial_occlusion_30pct": acc_occ,
        "acc_combined_shift_occ_noise_dim_pct": acc_combo,
        "extreme_stress_shifted_occluded_cross": {
            "recognized": rec_s,
            "correct": (rec_s == "cross"),
            "similarity": sim_s,
            "ms": stress_ms,
        },
        "cortex_u_sample": cortex_u_s,
    }


def run_c2_deka4_gengo_v6_benchmark() -> Dict[str, Any]:
    """Benchmarks `32x32`, `64x64`, AND `128x128` with Figure-Ground Layer + Repeated Learning + 73,728-var Cortex!"""
    t0 = time.perf_counter()
    r32 = benchmark_single_resolution(32, n_train_epochs=20, seed=42)
    r64 = benchmark_single_resolution(64, n_train_epochs=20, seed=42)
    r128 = benchmark_single_resolution(128, n_train_epochs=20, seed=42)

    # E2E integration: feed 128x128 shifted+occluded cross IT representation into 73,728-var cortex + VSA!
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
    ]
    eng = PureBioCopyEngineC2Deka4GengoV3.fit_from_raw_stream(
        "C2_Deka4_Gengo_v6_128x128_73728var", stream, action_dim=2, grid_h=16, grid_w=8, n_channels=64, seed=42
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
        "e2e_128x128_to_73728var_cortex_and_vsa": {
            "total_ode_vars": eng.cortex.total_ode_vars,
            "active_columns": f"{cort_tel['active_columns']}/{eng.cortex.n_columns} ({cort_tel['active_ratio_pct']}%)",
            "vsa_unpacked": vsa.unpack_recursive(nested, max_depth=3),
        },
        "audit": {
            "visual_hierarchy": "Retina -> FigureGround(OccluderSuppress) -> V1(8-Gabor) -> V2(48-Hebbian) -> V4(64-Hebbian) -> IT",
            "supported_resolutions": ["32x32", "64x64", "128x128"],
            "repeated_developmental_epochs": 30,
            "backprop_used": False,
            "external_pretrained_weights": False,
            "gpu_used": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka4_gengo_v6_benchmark(), ensure_ascii=False, indent=2))
