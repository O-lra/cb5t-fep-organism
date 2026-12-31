"""
Meu v23純 — Model C2-Deka-NoShiki (`pure_bio_copy_v23_3l_c2_deka_noshiki.py`, C2デカ・しきいなし):
  The purest scaled-up version of C2-Deka — eliminating BOTH remaining approximations:
    1. ZERO Fixed Interoceptive Crisis Thresholds (`energy < 0.25`, `thermal > 0.82`, `integrity < 0.85` ALL REMOVED!):
         `HomeostaticZDetector` learns the subject's OWN normal interoceptive baseline (online mean & variance
         of ANY unknown body vector) and detects crises purely as a dimensionless Homeostatic Surprise Z-score!
         Works identically on ANY unknown body (drone voltage, rover temp, human heart-rate, animal physiology).
    2. Bio-Realistic E/I 80:20 Distance-Decaying Thin-Slice Cortical Topology (`BioThinSliceMultiColumnCortex`):
         Replaces uniform random 25% sparsity with canonical mammalian cortical microcircuit statistics:
         distance-decaying inter-column connection probability + 80% Excitatory / 20% Inhibitory balance!
    3. Retains ALL C2-Deka capabilities:
         2,304 ODE vars (4 columns), 10-gene metaplasticity, VFE-driven neurogenesis/pruning,
         continuous MPPI-EFE, zero-if softmax hippocampal subgoal competition, 2-step experience-learned CBF,
         and multi-stage backprop-free deep sleep.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from cortical_microcircuit_v23_jun import LevelBiophysicsV23Jun
from cortical_microcircuit_v23_jun_3l import PureColorlessPredictiveCoreV23Jun3L
from pure_bio_copy_v23_3l import raw_stream_to_receptors
from pure_bio_copy_v23_3l_b import EvolvedBioGenomeB, infer_body_channels
from pure_bio_copy_v23_3l_c2_deka import (
    ContinuousActionCLSWorldModel,
    PureBioCopyEngineCDeka,
    ThinSliceMultiColumnCortex,
)


class BioThinSliceMultiColumnCortex(ThinSliceMultiColumnCortex):
    """
    Mammalian Cortical Thin-Slice Topology (Billeh/Allen-inspired):
      - Distance-decaying inter-column connectivity: p(i, j) = 0.34 * exp(-|i - j| / 1.4)
      - Canonical 80% Excitatory (+1) / 20% Inhibitory (-1) inter-column synaptic balance (Dale-like E/I ratio).
    """

    def __init__(
        self,
        n_columns: int,
        n_units: int,
        level_specs: List[LevelBiophysicsV23Jun],
        c_self: np.ndarray,
        seed: int = 0,
    ):
        super().__init__(n_columns=n_columns, n_units=n_units, level_specs=level_specs, c_self=c_self, sparsity=0.25, seed=seed)
        rng = np.random.default_rng(seed + 2027)
        self.slice_masks = {}
        active_e, active_i, total = 0, 0, 0
        for i in range(self.n_columns):
            for j in range(self.n_columns):
                if i == j:
                    continue
                dist = abs(i - j)
                p_conn = 0.34 * math.exp(-dist / 1.4)
                connected = rng.uniform(0.0, 1.0, size=self.n_units) < p_conn
                # 80% Excitatory (+1.0), 20% Inhibitory (-1.0)
                ei_sign = np.where(rng.uniform(0.0, 1.0, size=self.n_units) < 0.80, 1.0, -1.0)
                gain = (0.12 / max(1, self.n_columns - 1)) * math.exp(-0.35 * (dist - 1))
                mask = (connected.astype(np.float64) * ei_sign * gain).astype(np.float32)
                self.slice_masks[(i, j)] = mask
                active_e += int(np.sum(mask > 0))
                active_i += int(np.sum(mask < 0))
                total += self.n_units
        self.actual_sparsity = round((active_e + active_i) / max(1, total), 3)
        self.actual_excitatory_ratio = round(active_e / max(1, active_e + active_i), 3)


class HomeostaticZDetector:
    """
    ZERO Hardcoded Body-Threshold Interoceptive Surprise Detector:
      - Learns the body's own resting homeostatic mean & variance online from ANY arbitrary interoceptive vector.
      - Outputs a dimensionless Homeostatic Surprise Z-score -> smooth trauma intensity with ZERO fixed
        `energy < 0.25` / `thermal > 0.82` / `integrity < 0.85` rules!
    """

    def __init__(self):
        self.mean: Optional[np.ndarray] = None
        self.var: Optional[np.ndarray] = None
        self.count = 0

    def observe_and_score(self, intero_vec: np.ndarray) -> Tuple[float, float]:
        """Returns `(homeostatic_z_score, continuous_trauma_intensity)`."""
        v = np.asarray(intero_vec, dtype=np.float64).ravel()
        if self.mean is None or self.mean.shape != v.shape:
            self.mean = v.copy()
            self.var = np.full_like(v, 0.01)
            self.count = 1
            return 0.0, 0.0

        self.count += 1
        std = np.sqrt(np.maximum(self.var, 1e-4))
        z_vec = np.abs(v - self.mean) / std
        z_rms = float(np.sqrt(np.mean(z_vec * z_vec)))

        # Only adapt normal resting baseline when within calm range so crises don't shift homeostasis!
        adapt_rate = 0.20 / (1.0 + 0.5 * z_rms * z_rms)
        diff = v - self.mean
        self.mean = (1.0 - adapt_rate) * self.mean + adapt_rate * v
        self.var = (1.0 - adapt_rate) * self.var + adapt_rate * (diff * diff)

        # Smooth, dimensionless trauma intensity driven purely by self-normalized Z-deviation
        trauma = float(max(0.0, math.tanh((z_rms - 2.2) * 0.7))) if self.count >= 3 else 0.0
        return round(z_rms, 3), round(trauma, 4)


class PureBioCopyEngineC2DekaNoShiki(PureBioCopyEngineCDeka):
    """
    Model C2-Deka-NoShiki (`C2デカ・しきいなし`):
      - ZERO hardcoded interoceptive crisis thresholds (pure online Homeostatic Z-score!)
      - Bio-realistic E/I 80:20 distance-decaying Thin-Slice Multi-Column Cortex (2,304 ODE vars)
      - All C2-Deka features (10-gene metaplasticity, continuous MPPI-EFE, zero-if softmax subgoals, 2-step CBF, deep sleep)
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.homeo_z = HomeostaticZDetector()

    @classmethod
    def fit_from_raw_stream(
        cls,
        subject_id: str,
        raw_stream: Sequence[Any],
        action_dim: int = 2,
        n_columns: int = 4,
        n_channels: Optional[int] = None,
        n_generations: int = 6,
        pop_size: int = 10,
        seed: int = 42,
    ) -> "PureBioCopyEngineC2DekaNoShiki":
        base = PureBioCopyEngineCDeka.fit_from_raw_stream(
            subject_id=subject_id,
            raw_stream=raw_stream,
            action_dim=action_dim,
            n_columns=n_columns,
            n_channels=n_channels,
            n_generations=n_generations,
            pop_size=pop_size,
            seed=seed,
        )
        # Upgrade cortex to Bio-Realistic E/I 80:20 Distance-Decaying Thin-Slice Topology
        specs = [
            LevelBiophysicsV23Jun(tau_e=1.2, tau_mu=base.genome.tau_l0, tau_inh=2.0, ei_ratio=1.0, g_inh=0.45, rec_gain=base.genome.rec_l0, td_gain=0.35),
            LevelBiophysicsV23Jun(tau_e=2.0, tau_mu=base.genome.tau_l1, tau_inh=3.2, ei_ratio=1.0, g_inh=0.45, rec_gain=base.genome.rec_l1, td_gain=0.40),
            LevelBiophysicsV23Jun(tau_e=4.0, tau_mu=base.genome.tau_l2, tau_inh=6.0, ei_ratio=1.0, g_inh=0.42, rec_gain=base.genome.rec_l2, td_gain=0.0),
        ]
        bio_cortex = BioThinSliceMultiColumnCortex(
            n_columns=n_columns, n_units=base.n_channels, level_specs=specs, c_self=base.c_self, seed=seed
        )
        return cls(
            subject_id=base.subject_id,
            genome=base.genome,
            c_self=base.c_self,
            cortex=bio_cortex,
            cls_wm=base.cls_wm,
            n_channels=base.n_channels,
            action_dim=base.action_dim,
            seed=seed,
        )

    def step(
        self,
        modality_inputs: Dict[str, Any],
        interoception: Optional[Dict[str, float]] = None,
        external_trauma: float = 0.0,
        goal_obs: Optional[np.ndarray] = None,
        use_cbf: bool = True,
    ) -> Dict[str, Any]:
        """Step with ZERO fixed interoceptive thresholds — pure online Homeostatic Z-score crisis detection."""
        t0 = time.perf_counter()
        u_fused, col_vecs, mod_weights, cross_pe = self.fuse_modalities_bayesian(modality_inputs, interoception)

        homeo_z = 0.0
        auto_trauma = float(external_trauma)
        if interoception is not None:
            z_val, z_trauma = self.homeo_z.observe_and_score(np.asarray(list(interoception.values()), dtype=np.float64))
            homeo_z = z_val
            auto_trauma = max(auto_trauma, z_trauma)

        tel = {}
        for _ in range(2):
            tel = self.cortex.step(col_vecs)
        vfe = float(tel["total_vfe"])
        l0, l1, l2 = [float(x) for x in tel["level_reverb"]]

        s8 = u_fused.astype(np.float64).reshape(8, -1).mean(axis=1)
        hazard_learned = self.cbf.observe(self.last_state_8d, s8, vfe=vfe, trauma=auto_trauma)

        c_final = goal_obs.astype(np.float32) if goal_obs is not None else self.c_long
        c_eff, hip_mass = self.chainer.compute_effective_target(s8, c_final, self.cls_wm, self.cbf)
        self.cortex.set_priors(c_eff, c_final)

        probe_unc = float(np.mean([self.cls_wm.predict_continuous(s8, self.rng.uniform(-1, 1, self.action_dim))[2] for _ in range(4)]))
        adaptive_h = int(np.clip(round(5.0 - 2.2 * min(1.8, probe_unc)), 1, 5))

        a_cont, best_g = self._plan_continuous_mppi_efe(s8, c_eff.astype(np.float64), horizon=adaptive_h, use_cbf=use_cbf)
        self.cls_wm.awake_encode_continuous(self.last_state_8d, a_cont, s8, u_fused.astype(np.float64))
        self.last_state_8d = s8
        step_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "subject_id": self.subject_id,
            "step_ms": round(step_ms, 2),
            "continuous_action": [round(float(x), 4) for x in a_cont],
            "vfe": round(vfe, 5),
            "homeostatic_z": homeo_z,
            "auto_interoceptive_trauma": auto_trauma,
            "cross_modal_pe": cross_pe,
            "modality_precision_weights": mod_weights,
            "adaptive_horizon": adaptive_h,
            "hippocampal_subgoal_mass": hip_mass,
            "cbf_hazards_learned": len(self.cbf.hazards),
            "hazard_detected_now": hazard_learned,
            "best_mppi_efe_g": round(best_g, 5),
            "n_hidden_neocortex": self.cls_wm.n_hidden,
        }

    def audit_certificate(self) -> Dict[str, Any]:
        cert = super().audit_certificate()
        cert["model_variant"] = "Model_C2_Deka_NoShiki_ZeroThreshold_BioThinSlice"
        cert["fixed_interoceptive_thresholds"] = 0
        cert["thin_slice_topology"] = "Bio_DistanceDecay_EI_80_20"
        cert["actual_excitatory_ratio"] = getattr(self.cortex, "actual_excitatory_ratio", 0.8)
        return cert


def run_noshiki_benchmark() -> Dict[str, Any]:
    rng = np.random.default_rng(2027)
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
        "穏やかな時間の中でこそ、本質的な判断ができるものです。",
    ]
    t0 = time.perf_counter()
    eng = PureBioCopyEngineC2DekaNoShiki.fit_from_raw_stream(
        "C2_Deka_NoShiki_2304var", stream, action_dim=2, n_columns=4, n_channels=64, seed=42
    )
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 3 calm baseline steps so HomeostaticZDetector learns this body's OWN normal range (ZERO hardcoded thresholds!)
    calm_steps = []
    for k in range(3):
        calm_steps.append(
            eng.step(
                {"primary": stream[k % len(stream)], "aux_audio": np.sin(np.linspace(0, 10, 128))},
                interoception={"v0": 0.88 + 0.01 * k, "v1": 0.30 - 0.01 * k, "v2": 0.99},
            )
        )

    # Sudden unknown body anomaly (no fixed labels like "energy" or "thermal" needed!)
    s_shock = eng.step(
        {"primary": np.ones(128) * 4.0 + rng.normal(0, 0.05, 128), "aux_audio": np.ones(128) * 3.0},
        interoception={"v0": 0.14, "v1": 0.92, "v2": 0.65},
    )
    sleep_res = eng.deep_sleep_consolidate(n_replay_cycles=40, seed=99)
    return {
        "build_ms_noshiki": build_ms,
        "calm_step_last": calm_steps[-1],
        "zero_threshold_shock_step": s_shock,
        "deep_sleep": sleep_res,
        "audit_certificate": eng.audit_certificate(),
    }


if __name__ == "__main__":
    print(json.dumps(run_noshiki_benchmark(), ensure_ascii=False, indent=2))
