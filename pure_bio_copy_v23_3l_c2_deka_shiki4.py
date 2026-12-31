"""
Meu v23純 — Model C2-Deka-Shiki4 (`pure_bio_copy_v23_3l_c2_deka_shiki4.py`, C2デカ・しきい4):
  Model `C2デカ` (しきいあり: explicit hardware-spec interoceptive limits for energy / thermal / integrity)
  SCALED UP 32x with Approach #4 (Event-Driven Sparse Brain-Style Execution, SpiNNaker/NEST-style):
    - **73,728 continuous ODE variables** (`128 columns x 64ch x 3L x 3 vars`) in contiguous float32 cache-resident tensors
    - Autonomous homeostatic event-driven firing (**ZERO fixed Top-K %**)
    - Exact analytical lazy exponential decay `exp(-dt / tau)` (0 FLOPs for sleeping columns)
    - Bio-realistic E/I 80:20 distance-decaying thin-slice sparse event packets
    - Explicit interoceptive thresholds (`energy < 0.25`, `thermal > 0.82`, `integrity < 0.85`): triggers
      immediate hardware-safe CBF trauma on step 1 with zero warm-up (ideal for physical drones/robots
      with known battery/thermal operating limits)
    - 10-gene metaplasticity, self-growing backprop-free CLS, continuous MPPI-EFE, zero-if softmax subgoals, deep sleep.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, Optional

import numpy as np

from pure_bio_copy_v23_3l_c2_deka_i4 import PureBioCopyEngineC2DekaI4


class PureBioCopyEngineC2DekaShiki4(PureBioCopyEngineC2DekaI4):
    """
    Model C2-Deka-Shiki4 (`C2デカ・しきい4`):
      73,728-var Event-Driven Sparse Cortex (Approach #4) + Explicit Interoceptive Safety Thresholds (`C2デカ` lineage).
    """

    def step(
        self,
        modality_inputs: Dict[str, Any],
        interoception: Optional[Dict[str, float]] = None,
        external_trauma: float = 0.0,
        goal_obs: Optional[np.ndarray] = None,
        use_cbf: bool = True,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        u_fused, mod_weights, cross_pe = self.fuse_modalities_bayesian(modality_inputs, interoception)

        # Explicit interoceptive hardware safety thresholds (inherited from Model C2-Deka / しきいあり)
        int_trauma = float(external_trauma)
        if interoception is not None:
            int_trauma = max(int_trauma, max(0.0, 0.25 - float(interoception.get("energy", 1.0))) * 4.0)
            int_trauma = max(int_trauma, max(0.0, float(interoception.get("thermal", 0.0)) - 0.82) * 4.0)
            int_trauma = max(int_trauma, max(0.0, 0.85 - float(interoception.get("integrity", 1.0))) * 2.5)

        tel = self.cortex.step_event_driven(u_fused)
        vfe = float(tel["total_vfe"])

        s8 = u_fused.astype(np.float64).reshape(8, -1).mean(axis=1)
        hazard_learned = self.cbf.observe(self.last_state_8d, s8, vfe=vfe, trauma=int_trauma)

        c_final = goal_obs.astype(np.float32) if goal_obs is not None else self.c_long
        c_eff, hip_mass = self.chainer.compute_effective_target(s8, c_final, self.cls_wm, self.cbf)
        self.cortex.set_priors(c_eff, c_final)

        probe_unc = float(
            np.mean([self.cls_wm.predict_continuous(s8, self.rng.uniform(-1, 1, self.action_dim))[2] for _ in range(4)])
        )
        adaptive_h = int(np.clip(round(5.0 - 2.2 * min(1.8, probe_unc)), 1, 5))

        a_cont, best_g = self._plan_continuous_mppi_efe(s8, c_eff.astype(np.float64), horizon=adaptive_h, use_cbf=use_cbf)
        self.cls_wm.awake_encode_continuous(self.last_state_8d, a_cont, s8, u_fused.astype(np.float64))
        self.last_state_8d = s8
        step_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "subject_id": self.subject_id,
            "step_ms": round(step_ms, 2),
            "active_columns": f"{tel['active_columns']}/{self.cortex.n_columns} ({tel['active_ratio_pct']}%)",
            "continuous_action": [round(float(x), 4) for x in a_cont],
            "vfe": round(vfe, 5),
            "interoceptive_trauma": round(int_trauma, 4),
            "adaptive_horizon": adaptive_h,
            "hippocampal_subgoal_mass": hip_mass,
            "cbf_hazards_learned": len(self.cbf.hazards),
            "hazard_detected_now": hazard_learned,
            "n_hidden_neocortex": self.cls_wm.n_hidden,
        }

    def audit_certificate(self) -> Dict[str, Any]:
        cert = super().audit_certificate()
        cert["model_variant"] = "Model_C2_Deka_Shiki4_EventDriven_Sparse_73728var"
        cert["fixed_interoceptive_thresholds"] = 3
        cert["interoceptive_mode"] = "explicit_hardware_limits (energy<0.25, thermal>0.82, integrity<0.85)"
        return cert


def run_c2_deka_shiki4_benchmark() -> Dict[str, Any]:
    """Benchmarks 128-column = 73,728 ODE-var Model C2-Deka-Shiki4 (`C2デカ・しきい4`) on single CPU!"""
    rng = np.random.default_rng(2027)
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
        "穏やかな時間の中でこそ、本質的な判断ができるものです。",
    ]

    t0 = time.perf_counter()
    s4 = PureBioCopyEngineC2DekaShiki4.fit_from_raw_stream(
        "C2_Deka_Shiki4_73728var", stream, action_dim=2, n_columns=128, n_channels=64, seed=42
    )
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    # 6 calm adaptation steps (watch autonomous homeostatic firing settle into sparse mode!)
    calm_outs = []
    for k in range(6):
        calm_outs.append(
            s4.step(
                {"primary": stream[k % len(stream)], "aux_audio": np.sin(np.linspace(0, 10, 128))},
                interoception={"energy": 0.88, "thermal": 0.30, "integrity": 1.0},
            )
        )

    # Sudden hardware-spec overheat/battery shock (immediate explicit-threshold trauma + cortical arousal!)
    shock_out = s4.step(
        {"primary": np.ones(128) * 4.5 + rng.normal(0, 0.05, 128), "aux_audio": np.ones(128) * 3.5},
        interoception={"energy": 0.14, "thermal": 0.92, "integrity": 0.65},
    )
    sleep_out = s4.deep_sleep_consolidate(n_replay_cycles=40, seed=99)

    return {
        "build_ms_73728var_128col": build_ms,
        "calm_settled_step": calm_outs[-1],
        "crisis_arousal_step": shock_out,
        "deep_sleep": sleep_out,
        "audit_certificate": s4.audit_certificate(),
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka_shiki4_benchmark(), ensure_ascii=False, indent=2))
