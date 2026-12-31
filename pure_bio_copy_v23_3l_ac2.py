"""
Meu v23純 — Model AC2 (`pure_bio_copy_v23_3l_ac2.py`):
  Model A's Stable Fixed-Container Baseline (`n_channels=64`, fixed `n_hidden=16`, stable LRs `0.14/0.05/0.015`)
  SCALED UP with C2-Deka's Full Architecture:
    - 4-Column Thin-Slice Cortical Network (2,304 ODE vars, 0 labels, 0 if-elif)
    - Continuous Action-Space MPPI-EFE Planning + Uncertainty-Adaptive Horizon
    - Zero-If Continuous Softmax Hippocampal Subgoal Competition
    - Experience-Learned 2-Step CBF Safety Barrier (Zero Hardcoded Coords)
    - Native Interoceptive Body-State Channel + Multi-Stage Backprop-Free Deep Sleep

  Purpose: Industrial/stable fixed-memory counterpart to self-growing `C2-Deka` (deterministic RAM footprint,
  no dynamic neuron reallocation, ideal for embedded/RTOS/FPGA deployment).
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from cortical_microcircuit_v23_jun import LevelBiophysicsV23Jun
from cortical_microcircuit_v23_jun_3l import PureColorlessPredictiveCoreV23Jun3L
from pure_bio_copy_v23_3l import raw_stream_to_receptors
from pure_bio_copy_v23_3l_b import EvolvedBioGenomeB
from pure_bio_copy_v23_3l_c2_deka import (
    ContinuousActionCLSWorldModel,
    PureBioCopyEngineCDeka,
    ThinSliceMultiColumnCortex,
)


class FixedContainerContinuousCLS(ContinuousActionCLSWorldModel):
    """Model-A style fixed-size (n_hidden=16) backprop-free continuous-action CLS (zero dynamic reallocation)."""

    def __init__(self, state_dim: int = 8, obs_dim: int = 64, action_dim: int = 2, seed: int = 0):
        super().__init__(
            state_dim=state_dim,
            obs_dim=obs_dim,
            action_dim=action_dim,
            lr_readout=0.14,
            lr_basis=0.05,
            oja_decay=0.015,
            init_hidden=16,
            max_hidden=16,
            seed=seed,
        )

    def _grow_neurons(self, k_new: int = 0) -> int:
        return 0  # Strictly fixed container (Model A determinism)

    def _prune_inactive_neurons(self, min_hidden: int = 16) -> int:
        return 0  # Strictly fixed container


class PureBioCopyEngineAC2(PureBioCopyEngineCDeka):
    """
    Model AC2 = Model A (stable fixed container: 64ch, fixed 16 hidden, fixed stable LRs)
                x C2-Deka (4-column 2,304-var thin-slice, continuous MPPI-EFE, interoception, zero-if softmax subgoal, 2-step CBF).
    """

    @classmethod
    def fit_from_raw_stream(
        cls,
        subject_id: str,
        raw_stream: Sequence[Any],
        action_dim: int = 2,
        n_columns: int = 4,
        n_channels: int = 64,
        n_generations: int = 6,
        pop_size: int = 10,
        seed: int = 42,
    ) -> "PureBioCopyEngineAC2":
        assert len(raw_stream) >= 4
        u_list = [raw_stream_to_receptors(x, n_channels=n_channels) for x in raw_stream]
        c_self = np.clip(np.mean(np.stack(u_list, axis=0), axis=0), 0.05, 0.95).astype(np.float32)

        rng = np.random.default_rng(seed)
        # Model A 7-gene evolution (timescales + epistemic + recurrent gains; LRs fixed at stable 0.14/0.05/0.015)
        mean_z = np.array([0.8, 1.8, 3.2, -1.4, 0.5, 1.2, 1.8], dtype=np.float64)
        sigma_z = np.array([0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.5], dtype=np.float64)

        def decode_z(z: np.ndarray) -> EvolvedBioGenomeB:
            t0 = float(math.exp(np.clip(z[0], -1.0, 3.0)))
            t1 = t0 + float(math.exp(np.clip(z[1], -0.5, 4.0)))
            t2 = t1 + float(math.exp(np.clip(z[2], 0.0, 5.0)))
            epi = float(math.exp(np.clip(z[3], -4.0, 1.5)))
            sig = lambda v: float(0.20 + 0.75 / (1.0 + math.exp(-float(np.clip(v, -6.0, 6.0)))))
            return EvolvedBioGenomeB(
                tau_l0=round(t0, 3),
                tau_l1=round(t1, 3),
                tau_l2=round(t2, 3),
                epistemic_weight=round(epi, 4),
                rec_l0=round(sig(z[4]), 3),
                rec_l1=round(sig(z[5]), 3),
                rec_l2=round(sig(z[6]), 3),
                lr_readout=0.14,
                lr_basis=0.05,
                oja_decay=0.015,
            )

        best_fit = float("inf")
        best_genome: Optional[EvolvedBioGenomeB] = None
        for gen in range(n_generations):
            cands = [mean_z + sigma_z * rng.normal(0.0, 1.0, size=7) for _ in range(pop_size)]
            scored = []
            for idx, z in enumerate(cands):
                g = decode_z(z)
                specs = [
                    LevelBiophysicsV23Jun(tau_e=1.2, tau_mu=g.tau_l0, tau_inh=2.0, ei_ratio=1.0, g_inh=0.45, rec_gain=g.rec_l0, td_gain=0.35),
                    LevelBiophysicsV23Jun(tau_e=2.0, tau_mu=g.tau_l1, tau_inh=3.2, ei_ratio=1.0, g_inh=0.45, rec_gain=g.rec_l1, td_gain=0.40),
                    LevelBiophysicsV23Jun(tau_e=4.0, tau_mu=g.tau_l2, tau_inh=6.0, ei_ratio=1.0, g_inh=0.42, rec_gain=g.rec_l2, td_gain=0.0),
                ]
                probe = PureColorlessPredictiveCoreV23Jun3L(n_units=n_channels, level_specs=specs, seed=seed + gen * 50 + idx)
                probe.set_external_priors([np.zeros(n_channels, dtype=np.float32), c_self, c_self])
                vfes, l0s, l2s = [], [], []
                for u in u_list:
                    tel = probe.step(u)
                    vfes.append(float(tel["total_vfe"]))
                    l0s.append(float(tel["level_reverb"][0]))
                    l2s.append(float(tel["level_reverb"][2]))
                fit = float(np.mean(vfes)) + 0.15 * float(np.std(l2s)) + 0.05 * max(0.0, float(np.mean(l2s)) - float(np.mean(l0s)))
                scored.append((fit, z, g))
                if fit < best_fit:
                    best_fit = fit
                    best_genome = g
            scored.sort(key=lambda x: x[0])
            elites = np.stack([x[1] for x in scored[: max(3, pop_size // 3)]], axis=0)
            mean_z = np.mean(elites, axis=0)
            sigma_z = 0.75 * sigma_z + 0.25 * (np.std(elites, axis=0) + 0.05)

        assert best_genome is not None
        final_specs = [
            LevelBiophysicsV23Jun(tau_e=1.2, tau_mu=best_genome.tau_l0, tau_inh=2.0, ei_ratio=1.0, g_inh=0.45, rec_gain=best_genome.rec_l0, td_gain=0.35),
            LevelBiophysicsV23Jun(tau_e=2.0, tau_mu=best_genome.tau_l1, tau_inh=3.2, ei_ratio=1.0, g_inh=0.45, rec_gain=best_genome.rec_l1, td_gain=0.40),
            LevelBiophysicsV23Jun(tau_e=4.0, tau_mu=best_genome.tau_l2, tau_inh=6.0, ei_ratio=1.0, g_inh=0.42, rec_gain=best_genome.rec_l2, td_gain=0.0),
        ]
        cortex = ThinSliceMultiColumnCortex(
            n_columns=n_columns, n_units=n_channels, level_specs=final_specs, c_self=c_self, sparsity=0.25, seed=seed
        )
        cls_wm = FixedContainerContinuousCLS(state_dim=8, obs_dim=n_channels, action_dim=action_dim, seed=seed + 77)
        s_prev = np.full(8, 0.5, dtype=np.float64)
        for u in u_list:
            cortex.step([u] * n_columns)
            s_cur = u.astype(np.float64).reshape(8, -1).mean(axis=1)
            cls_wm.awake_encode_continuous(s_prev, np.zeros(action_dim), s_cur, u.astype(np.float64))
            s_prev = s_cur
        cls_wm.sleep_consolidate_bio(n_replay_cycles=35, prune_ratio=0.6, seed=seed + 88)

        return cls(
            subject_id=subject_id,
            genome=best_genome,
            c_self=c_self,
            cortex=cortex,
            cls_wm=cls_wm,
            n_channels=n_channels,
            action_dim=action_dim,
            seed=seed,
        )

    def audit_certificate(self) -> Dict[str, Any]:
        cert = super().audit_certificate()
        cert["model_variant"] = "Model_AC2_StableFixedContainer_2304var_ContinuousMPPI_CBF"
        cert["fixed_hidden_size"] = True
        cert["hand_written_learning_rates"] = 3
        cert["deterministic_memory_footprint"] = True
        return cert


def run_ac2_benchmark() -> Dict[str, Any]:
    rng = np.random.default_rng(2027)
    stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
        "穏やかな時間の中でこそ、本質的な判断ができるものです。",
    ]
    t0 = time.perf_counter()
    ac2 = PureBioCopyEngineAC2.fit_from_raw_stream("AC2_2304var", stream, action_dim=2, n_columns=4, n_channels=64, seed=42)
    build_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    s_norm = ac2.step(
        {"primary": stream[0], "aux_audio": np.sin(np.linspace(0, 10, 128))},
        interoception={"energy": 0.88, "thermal": 0.30, "integrity": 1.0},
    )
    s_shock = ac2.step(
        {"primary": np.ones(128) * 4.0 + rng.normal(0, 0.05, 128), "aux_audio": np.ones(128) * 3.0},
        interoception={"energy": 0.14, "thermal": 0.92, "integrity": 0.65},
    )
    sleep_res = ac2.deep_sleep_consolidate(n_replay_cycles=40, seed=99)
    return {
        "build_ms_ac2": build_ms,
        "normal_step": s_norm,
        "shock_step": s_shock,
        "deep_sleep": sleep_res,
        "audit_certificate": ac2.audit_certificate(),
    }


if __name__ == "__main__":
    print(json.dumps(run_ac2_benchmark(), ensure_ascii=False, indent=2))
