"""
Meu v23純・三階層 — Complementary Learning Systems (Hippocampus <-> Neocortex) + Offline Sleep Consolidation
  Directly replaces the frozen RFF basis with a neuroscience-faithful 2-system memory architecture
  while keeping `cortical_microcircuit_v23_jun_3l.py` 100% pure and untouched:

    1. Fast Hippocampus (`HippocampalEpisodicBuffer`):
       - Rapidly stores high-surprise (high-VFE) continuous experience traces (s, a, s', o', surprise)
         in one shot (CA3/CA1 analog).
    2. Plastic Neocortex (`PlasticNeocorticalBasisWM`):
       - Replaces fixed random RFF with a LEARNABLE, self-organizing continuous feature basis
         `(W_basis, b_basis)` + slow consolidated neocortical dynamics/observation weights `(W_s, W_o)`.
    3. Offline Sleep Consolidation (`sleep_consolidate()`):
       - Sharp-Wave Ripple (SWR) Replay: replays interleaved high-surprise & past hippocampal traces
         offline to train both the neocortical feature basis `(W_basis, b_basis)` AND slow weights
         `(W_s, W_o)` — preventing catastrophic forgetting across shifting environments!
       - Synaptic Homeostasis & Pruning: prunes redundant low-surprise hippocampal traces after
         consolidation (freeing fast memory while preserving skill in slow neocortex!).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from cortical_microcircuit_v23_jun_3l import PureColorlessPredictiveCoreV23Jun3L
from continuous_world_model_subgoal_v23_3l import (
    ContinuousNoisyWindWorld,
    LearnedSafetyBarrierCBF,
)


@dataclass
class HippocampalTrace:
    s: np.ndarray
    a: int
    s_next: np.ndarray
    o_next: np.ndarray
    surprise: float
    regime_tag: int
    replay_count: int = 0


class HippocampalEpisodicBuffer:
    """Fast one-shot hippocampal episodic store with surprise-prioritized SWR replay & sleep pruning."""

    def __init__(self, max_traces: int = 400):
        self.max_traces = int(max_traces)
        self.traces: List[HippocampalTrace] = []

    def encode(self, s: np.ndarray, a: int, s_next: np.ndarray, o_next: np.ndarray, surprise: float, regime_tag: int = 0) -> None:
        self.traces.append(HippocampalTrace(
            s=np.asarray(s, dtype=np.float64).copy(),
            a=int(a),
            s_next=np.asarray(s_next, dtype=np.float64).copy(),
            o_next=np.asarray(o_next, dtype=np.float64).copy(),
            surprise=float(surprise),
            regime_tag=int(regime_tag),
        ))
        if len(self.traces) > self.max_traces:
            # Drop lowest-surprise oldest trace
            drop_i = int(np.argmin([t.surprise for t in self.traces[:-20]]))
            self.traces.pop(drop_i)

    def sample_swr_replay(self, batch_size: int, rng: np.random.Generator) -> List[HippocampalTrace]:
        """Prioritized interleaved replay across regimes (Sharp-Wave Ripple analog)."""
        if not self.traces:
            return []
        weights = np.array([0.15 + t.surprise for t in self.traces], dtype=np.float64)
        weights /= float(np.sum(weights))
        k = min(batch_size, len(self.traces))
        idxs = rng.choice(len(self.traces), size=k, replace=False, p=weights)
        chosen = [self.traces[int(i)] for i in idxs]
        for tr in chosen:
            tr.replay_count += 1
        return chosen

    def prune_after_sleep(self, keep_ratio: float = 0.35) -> int:
        """Synaptic homeostasis: prune redundant consolidated traces, keeping highest-surprise memories."""
        before = len(self.traces)
        keep_n = max(12, int(before * keep_ratio))
        if before <= keep_n:
            return 0
        self.traces.sort(key=lambda t: t.surprise, reverse=True)
        self.traces = self.traces[:keep_n]
        return before - len(self.traces)


class PlasticNeocorticalCLSWorldModel:
    """
    Plastic Neocortex + Fast Hippocampus Complementary Learning System (CLS):
      - Unlike frozen RFF, `(W_basis, b_basis)` is plastic and refined during Offline Sleep Replay!
      - Awake: fast local prediction + gentle slow update + hippocampal encoding on surprise.
      - Sleep: interleaved SWR replay consolidates hippocampal episodes into neocortical basis & weights.
    """

    def __init__(
        self,
        state_dim: int,
        obs_dim: int,
        n_actions: int,
        n_hidden: int = 16,
        plastic_basis: bool = True,
        seed: int = 7,
    ):
        self.state_dim = int(state_dim)
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.n_hidden = int(n_hidden)
        self.plastic_basis = bool(plastic_basis)

        rng = np.random.default_rng(seed)
        # Learnable neocortical continuous feature layer (replaces frozen RFF!)
        self.W_basis = rng.normal(0.0, 2.2 / math.sqrt(max(1, state_dim)), size=(n_hidden, state_dim))
        self.b_basis = rng.uniform(-1.0, 1.0, size=(n_hidden,))

        # Slow neocortical observation field: [1, s, tanh(W_basis @ s + b_basis)] -> obs_dim
        self.feat_dim = 1 + state_dim + n_hidden
        self.W_o = np.zeros((self.feat_dim, obs_dim), dtype=np.float64)
        self.W_o[0, :] = 0.50

        # Fast-adapting motion dynamics (per-action linear + bias)
        self.motion_dim = 1 + state_dim
        self.W_s = [np.zeros((self.motion_dim, state_dim), dtype=np.float64) for _ in range(n_actions)]
        self.P_s = [np.eye(self.motion_dim, dtype=np.float64) * 4.0 for _ in range(n_actions)]

        self.hippocampus = HippocampalEpisodicBuffer(max_traces=400)
        self.motion_err_ema = 0.02
        self.noise_var = np.full(n_actions, 0.015, dtype=np.float64)
        self.sleep_cycles_run = 0
        self.traces_pruned_total = 0

    def _hidden(self, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        sv = np.asarray(s, dtype=np.float64).reshape(self.state_dim)
        pre = self.W_basis @ sv + self.b_basis
        h = np.tanh(pre)
        phi = np.concatenate(([1.0], sv, h))
        return h, phi

    def _phi_motion(self, s: np.ndarray) -> np.ndarray:
        return np.concatenate(([1.0], np.asarray(s, dtype=np.float64).reshape(self.state_dim)))

    def awake_step_update(self, s: np.ndarray, a: int, s_next: np.ndarray, o_next: np.ndarray, regime_tag: int = 0) -> float:
        """Awake phase: fast motion adaptation + gentle neocortical obs update + hippocampal trace encoding."""
        pm = self._phi_motion(s)
        ds_true = np.asarray(s_next, dtype=np.float64) - np.asarray(s, dtype=np.float64)
        ds_pred = pm @ self.W_s[a]
        s_err = float(np.mean((ds_true - ds_pred) ** 2))

        # Surprise-gated motion adaptation
        if s_err > max(0.0035, 3.8 * self.noise_var[a]):
            for ak in range(self.n_actions):
                self.P_s[ak] = self.P_s[ak] * 2.0 + 0.40 * np.eye(self.motion_dim)
        self.noise_var[a] = 0.88 * self.noise_var[a] + 0.12 * s_err
        self.motion_err_ema = 0.80 * self.motion_err_ema + 0.20 * s_err

        # Fast motion RLS
        P_phi = self.P_s[a] @ pm
        k = P_phi / max(1e-4, 0.92 + max(0.0, float(pm @ P_phi)))
        self.W_s[a] = np.clip(self.W_s[a] + np.outer(k, ds_true - ds_pred), -4.0, 4.0)
        Pn = (self.P_s[a] - np.outer(k, P_phi)) / 0.92
        Pn = 0.5 * (Pn + Pn.T) + 1e-4 * np.eye(self.motion_dim)
        tr = float(np.trace(Pn))
        if tr > 36.0:
            Pn *= 36.0 / tr
        self.P_s[a] = Pn

        # Gentle awake neocortical observation update (slow learning rate = 0.08 to protect old memories!)
        h_nxt, phi_nxt = self._hidden(s_next)
        o_true = np.asarray(o_next, dtype=np.float64)
        o_pred = phi_nxt @ self.W_o
        o_err = float(np.mean((o_true - o_pred) ** 2))
        self.W_o = np.clip(self.W_o + 0.08 * np.outer(phi_nxt, (o_true - o_pred)) / (1.0 + float(phi_nxt @ phi_nxt)), -4.0, 4.0)

        surprise = 0.5 * (s_err + o_err)
        self.hippocampus.encode(s, a, s_next, o_next, surprise=surprise, regime_tag=regime_tag)
        return surprise

    def sleep_consolidate(
        self,
        n_replay_cycles: int = 45,
        batch_size: int = 24,
        lr_readout: float = 0.14,
        lr_basis: float = 0.06,
        prune_hippocampus: bool = True,
        seed: int = 101,
    ) -> Dict[str, Any]:
        """
        Offline Sleep Memory Consolidation (Hippocampus -> Neocortex):
          1. Interleaved Sharp-Wave Ripple (SWR) replay of past & surprising hippocampal episodes.
          2. Plasticity on neocortical basis `(W_basis, b_basis)` + slow readout `W_o`.
          3. Synaptic homeostasis: prunes redundant hippocampal traces after consolidation!
        """
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed + self.sleep_cycles_run)
        if not self.hippocampus.traces:
            return {"consolidated": False, "ms": 0.0}

        # Measure pre-sleep neocortical observation MSE over all hippocampal memories
        pre_mse = self.evaluate_obs_mse(self.hippocampus.traces)

        for _ in range(n_replay_cycles):
            batch = self.hippocampus.sample_swr_replay(batch_size, rng)
            g_Wo = np.zeros_like(self.W_o)
            g_Wb = np.zeros_like(self.W_basis)
            g_bb = np.zeros_like(self.b_basis)

            for tr in batch:
                sv = tr.s_next.reshape(self.state_dim)
                h, phi = self._hidden(sv)
                err = tr.o_next - (phi @ self.W_o)  # (obs_dim,)
                g_Wo += np.outer(phi, err)
                if self.plastic_basis:
                    # Backprop prediction error into neocortical feature basis (self-organizing representation!)
                    W_o_hidden = self.W_o[1 + self.state_dim :, :]  # (n_hidden, obs_dim)
                    dh = (W_o_hidden @ err) * (1.0 - h * h)         # tanh' = 1 - h^2
                    g_Wb += np.outer(dh, sv)
                    g_bb += dh

            inv_b = 1.0 / max(1, len(batch))
            self.W_o = np.clip(self.W_o + lr_readout * inv_b * g_Wo, -4.5, 4.5)
            if self.plastic_basis:
                self.W_basis = np.clip(self.W_basis + lr_basis * inv_b * g_Wb, -6.0, 6.0)
                self.b_basis = np.clip(self.b_basis + lr_basis * inv_b * g_bb, -4.0, 4.0)

        post_mse = self.evaluate_obs_mse(self.hippocampus.traces)
        pruned = self.hippocampus.prune_after_sleep(keep_ratio=0.35) if prune_hippocampus else 0
        self.sleep_cycles_run += 1
        self.traces_pruned_total += pruned

        return {
            "consolidated": True,
            "pre_sleep_mse": round(pre_mse, 5),
            "post_sleep_mse": round(post_mse, 5),
            "mse_reduction_pct": round((1.0 - post_mse / max(1e-9, pre_mse)) * 100.0, 1),
            "traces_pruned": pruned,
            "remaining_hippocampal_traces": len(self.hippocampus.traces),
            "sleep_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def evaluate_obs_mse(self, traces: List[HippocampalTrace]) -> float:
        if not traces:
            return 0.0
        errs = []
        for tr in traces:
            _, phi = self._hidden(tr.s_next)
            errs.append(float(np.mean((tr.o_next - phi @ self.W_o) ** 2)))
        return float(np.mean(errs))

    def adaptive_horizon(self, max_h: int = 4) -> int:
        if self.motion_err_ema > 0.0040:
            return 1
        if self.motion_err_ema > 0.0018:
            return 2
        return max_h

    def predict(self, s: np.ndarray, a: int) -> Tuple[np.ndarray, np.ndarray, float, bool]:
        sv = np.asarray(s, dtype=np.float64)
        pm = self._phi_motion(sv)
        s_next = np.clip(sv + (pm @ self.W_s[a]), 0.0, 1.0)
        _, phi_next = self._hidden(s_next)
        o_next = np.clip(phi_next @ self.W_o, 0.0, 1.0)
        epi_s = max(0.0, float(pm @ self.P_s[a] @ pm))
        h_epi = float(np.clip(epi_s / (1.0 + epi_s), 0.0, 1.0))
        done = bool(np.mean(o_next) > 0.90 or np.mean(o_next) < 0.14)
        return s_next, o_next, h_epi, done


def run_sleep_cls_benchmark(obs_dim: int = 24) -> Dict[str, Any]:
    """
    3-Phase Lifespan Benchmark (Awake Task A -> Sleep -> Awake Task B Crosswind -> Sleep -> Return to Task A!):
      Compares:
        1. Frozen RFF, NO Sleep Consolidation (awake-only)
        2. Plastic Hippocampus-Neocortex CLS + Offline Sleep Replay & Synaptic Pruning
    """
    env = ContinuousNoisyWindWorld(obs_dim=obs_dim, noise_std=0.025)
    c_final = np.full(obs_dim, 0.96, dtype=np.float32)

    def eval_system(use_sleep_cls: bool, seed: int) -> Dict[str, Any]:
        rng = np.random.default_rng(seed)
        wm = PlasticNeocorticalCLSWorldModel(
            state_dim=2, obs_dim=obs_dim, n_actions=4,
            n_hidden=16, plastic_basis=use_sleep_cls, seed=seed,
        )
        cbf = LearnedSafetyBarrierCBF(danger_obs_thresh=0.26, memory_radius=0.17)
        core = PureColorlessPredictiveCoreV23Jun3L(n_units=obs_dim, isotropic_init=True)
        core.set_external_priors([np.zeros(obs_dim, dtype=np.float32), np.zeros(obs_dim, dtype=np.float32), c_final])

        phase_scores = {"phase1_calm_ep1_25": 0, "phase2_wind_ep26_50": 0, "phase3_return_calm_ep51_65": 0}
        phase_haz = {"phase1": 0, "phase2": 0, "phase3": 0}
        sleep_logs = []
        task_a_probe_traces: List[HippocampalTrace] = []
        t0 = time.perf_counter()

        for ep in range(65):
            # Trigger Offline Sleep Consolidation between phases (Ep 25 & Ep 50)!
            if use_sleep_cls and ep in (25, 50):
                sl = wm.sleep_consolidate(n_replay_cycles=55, batch_size=24, lr_readout=0.18, lr_basis=0.08, prune_hippocampus=True, seed=seed + ep)
                sl["at_episode"] = ep
                sleep_logs.append(sl)

            if ep < 25:
                wind_y, reg, pk, hk = 0.0, 0, "phase1_calm_ep1_25", "phase1"
            elif ep < 50:
                wind_y, reg, pk, hk = -0.075, 1, "phase2_wind_ep26_50", "phase2"
            else:
                wind_y, reg, pk, hk = 0.0, 0, "phase3_return_calm_ep51_65", "phase3"

            st = env.reset(wind_y=wind_y)
            core.reset_state()
            epi_w = 0.14 if (ep < 6 or 25 <= ep < 29) else 0.03
            temp = 0.08 if (ep < 6 or 25 <= ep < 29) else 0.035

            for _ in range(14):
                core.step(env.obs_for(st, rng).astype(np.float32))
                h_use = wm.adaptive_horizon(max_h=4)
                plan = core.evaluate_plan_beam_efe(
                    st, n_actions=4, transition_fn=wm.predict,
                    horizon=h_use, beam_width=3, gamma=0.94,
                    epistemic_weight=epi_w, temperature=temp, l2_blend=0.08,
                )
                probs = np.array(plan["posterior_q"], dtype=np.float64)
                probs /= float(np.sum(probs))
                probs = cbf.filter_action_probs(st, probs, wm)
                act = int(rng.choice(4, p=probs))
                nxt, o_nxt, done, reached_goal, hit_haz = env.step(act, rng)

                wm.awake_step_update(st, act, nxt, o_nxt, regime_tag=reg)
                if ep < 25 and len(task_a_probe_traces) < 60:
                    task_a_probe_traces.append(HippocampalTrace(st.copy(), act, nxt.copy(), o_nxt.copy(), 0.0, 0))
                if hit_haz:
                    cbf.record_danger(nxt)
                st = nxt
                if done:
                    if reached_goal:
                        phase_scores[pk] += 1
                    elif hit_haz:
                        phase_haz[hk] += 1
                    break

        task_a_retention_mse = wm.evaluate_obs_mse(task_a_probe_traces)
        return {
            "mode": "Plastic_CLS_Sleep_Replay" if use_sleep_cls else "Frozen_Basis_No_Sleep",
            "phase1_calm_goal_rate": round(phase_scores["phase1_calm_ep1_25"] / 25.0, 3),
            "phase2_wind_goal_rate": round(phase_scores["phase2_wind_ep26_50"] / 25.0, 3),
            "phase3_return_calm_goal_rate": round(phase_scores["phase3_return_calm_ep51_65"] / 15.0, 3),
            "phase3_return_goals": f"{phase_scores['phase3_return_calm_ep51_65']}/15",
            "total_hazard_hits_phase2_3": phase_haz["phase2"] + phase_haz["phase3"],
            "task_a_neocortical_retention_mse_after_task_b": round(task_a_retention_mse, 5),
            "traces_pruned_during_sleep": wm.traces_pruned_total,
            "final_hippocampal_buffer_size": len(wm.hippocampus.traces),
            "sleep_consolidation_logs": sleep_logs,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    r_nosleep = eval_system(use_sleep_cls=False, seed=77)
    r_sleep = eval_system(use_sleep_cls=True, seed=77)

    summary = {
        "benchmark": "Hippocampus <-> Neocortex CLS + Offline Sleep Replay & Synaptic Pruning (3-Phase Lifespan)",
        "results": {
            "1_Frozen_Basis_No_Sleep": r_nosleep,
            "2_Plastic_CLS_Offline_Sleep_Consolidation": r_sleep,
        },
    }
    Path("benchmark_results_sleep_cls_v23_3l.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== Hippocampus-Neocortex CLS + Offline Sleep Consolidation Benchmark ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    run_sleep_cls_benchmark()
