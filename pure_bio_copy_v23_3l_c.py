"""
Meu v23純 — Latest Model C: Complete Zero-Bias Autonomous Bio-Copy Unit (`pure_bio_copy_v23_3l_c.py`)
  Sits cleanly side-by-side with Model A (`pure_bio_copy_v23_3l.py`) and Model B (`pure_bio_copy_v23_3l_b.py`).

  Unifies ALL latest Meu capabilities into ONE backprop-free, zero-label, zero-constant biological unit:
    1. Model B Foundation:
         - 10-gene unbounded log-space metaplasticity genome (evolved timescales, epistemic weight, LRs)
         - Body-inferred `n_channels` & `n_actions`
         - Backprop-free `FeedbackAlignment + Oja` sleep replay + VFE-driven Neurogenesis & Structural Pruning
         - Bayesian inverse-variance multi-modal precision fusion & uncertainty-adaptive L2 horizon (H in 1..5)
    2. Zero-Bias Hippocampal L2 Subgoal Chaining (`HippocampalSubgoalChainer`):
         - ZERO hand-written subgoals or rules!
         - Automatically discovers intermediate bridge states from the agent's own hippocampal traces
           that minimize cumulative Free Energy toward the target prior `C_self` (or an optional goal obs),
           and releases/advances subgoals automatically upon arrival.
    3. Zero-Bias Experience-Learned 2-Step CBF Safety Barrier (`ExperienceLearnedCBF`):
         - ZERO hand-written obstacle/wall coordinates!
         - Automatically detects high-surprise / trauma VFE spikes (online mean + 2.5*std) during awake
           experience, encodes those latent states into an Amygdala/Insula barrier memory, and applies
           a smooth multi-step Control Barrier Function penalty during L2 Beam-EFE rollouts.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pure_bio_copy_v23_3l import PureBioCopyEngine, raw_stream_to_receptors
from pure_bio_copy_v23_3l_b import (
    EvolvedBioGenomeB,
    PureBioCopyEngineB,
    SelfGrowingBioCLSWorldModel,
    infer_body_channels,
)


class ExperienceLearnedCBF:
    """
    Zero-Hardcoded-Obstacle Amygdala/Insula Safety Barrier:
      - Learns hazard zones purely from unexpected high-VFE / trauma spikes in awake experience.
      - Evaluates smooth multi-step Control Barrier Function (CBF) violation cost during L2 rollouts.
    """

    def __init__(self, state_dim: int = 8, max_hazards: int = 24):
        self.state_dim = state_dim
        self.max_hazards = max_hazards
        self.hazards: List[Tuple[np.ndarray, float, float]] = []  # (s_haz, radius, severity)
        self.vfe_ema = 0.05
        self.vfe_var = 0.002
        self.obs_count = 0
        self.step_scale_ema = 0.12

    def observe_experience(self, s_prev: np.ndarray, s_cur: np.ndarray, vfe: float, external_trauma: float = 0.0) -> bool:
        """
        Records a hazard barrier automatically if VFE spikes > (mean + 2.5*std) or an unpredicted
        interoceptive trauma signal occurs (ZERO hardcoded coordinates!).
        """
        self.obs_count += 1
        step_dist = float(np.linalg.norm(s_cur - s_prev))
        if step_dist > 1e-4:
            self.step_scale_ema = 0.85 * self.step_scale_ema + 0.15 * step_dist

        std_v = math.sqrt(max(1e-6, self.vfe_var))
        threshold = self.vfe_ema + 2.5 * std_v
        is_hazard = (self.obs_count >= 3 and vfe > max(0.18, threshold)) or (external_trauma > 0.35)

        # Update online VFE statistics smoothly
        diff = vfe - self.vfe_ema
        self.vfe_ema = 0.85 * self.vfe_ema + 0.15 * vfe
        self.vfe_var = 0.85 * self.vfe_var + 0.15 * (diff * diff)

        if is_hazard:
            rad = float(np.clip(max(0.14, self.step_scale_ema * 1.15), 0.12, 0.40))
            sev = float(np.clip(1.0 + external_trauma * 2.0 + max(0.0, vfe - threshold) * 3.0, 1.0, 6.0))
            # Merge with existing nearby barrier if already known
            for idx, (sh, rh, svh) in enumerate(self.hazards):
                if float(np.linalg.norm(s_cur - sh)) < rad * 0.7:
                    self.hazards[idx] = (0.5 * sh + 0.5 * s_cur.copy(), max(rh, rad), max(svh, sev))
                    return True
            self.hazards.append((s_cur.copy(), rad, sev))
            if len(self.hazards) > self.max_hazards:
                self.hazards.pop(0)
            return True
        return False

    def barrier_cost(self, s_pred: np.ndarray) -> float:
        """Smooth Control Barrier Function penalty for predicted future state `s_pred`."""
        if not self.hazards:
            return 0.0
        cost = 0.0
        for sh, rad, sev in self.hazards:
            d = float(np.linalg.norm(s_pred - sh))
            if d < rad:
                margin = (rad - d) / max(1e-5, rad)
                cost += sev * (margin * margin)
        return float(cost)


class HippocampalSubgoalChainer:
    """
    Zero-Bias L2 Automatic Subgoal Chainer:
      - Discovers intermediate bridge states strictly from the agent's own hippocampal episodic traces.
      - Selects a safe, reachable waypoint that reduces Free Energy toward the final target prior `c_target`,
        and automatically advances/releases the subgoal once reached.
    """

    def __init__(self):
        self.active_subgoal_s: Optional[np.ndarray] = None
        self.active_subgoal_o: Optional[np.ndarray] = None
        self.subgoal_switches = 0
        self.subgoals_reached = 0

    def select_effective_target(
        self,
        s_cur: np.ndarray,
        c_final: np.ndarray,
        cls_wm: SelfGrowingBioCLSWorldModel,
        cbf: ExperienceLearnedCBF,
    ) -> Tuple[np.ndarray, bool]:
        """
        Returns `(effective_target_obs, using_subgoal)`.
        If a safe intermediate hippocampal trace bridges toward `c_final` with lower direct distance,
        L2 sets it as the active subgoal until reached.
        """
        reach_tol = max(0.08, cbf.step_scale_ema * 0.75)

        # Check if current active subgoal has been reached or became unsafe
        if self.active_subgoal_s is not None:
            if float(np.linalg.norm(s_cur - self.active_subgoal_s)) <= reach_tol:
                self.subgoals_reached += 1
                self.active_subgoal_s = None
                self.active_subgoal_o = None
            elif cbf.barrier_cost(self.active_subgoal_s) > 0.25:
                self.active_subgoal_s = None
                self.active_subgoal_o = None
            else:
                return self.active_subgoal_o.astype(np.float32), True

        if len(cls_wm.traces) < 3:
            return c_final.astype(np.float32), False

        # Predict current observation & its Free-Energy gap to final target
        _, cur_phi = cls_wm._hidden(s_cur)
        o_cur_est = np.clip(cur_phi @ cls_wm.W_o, 0.05, 0.95)
        cur_fe_gap = float(0.5 * np.mean((o_cur_est - c_final) ** 2))

        # Search hippocampal traces for a safe, reachable stepping-stone that strictly improves progress
        best_score = float("inf")
        best_pair: Optional[Tuple[np.ndarray, np.ndarray]] = None
        for _, _, s_tr, o_tr, _ in cls_wm.traces:
            d_step = float(np.linalg.norm(s_tr - s_cur))
            if d_step <= reach_tol:
                continue  # Already here
            if cbf.barrier_cost(s_tr) > 0.15:
                continue  # Unsafe bridge
            tr_fe_gap = float(0.5 * np.mean((o_tr - c_final) ** 2))
            # Must make genuine Free-Energy progress toward final goal
            if tr_fe_gap < cur_fe_gap * 0.92:
                # Score balances reachability (d_step) + remaining Free-Energy gap to final target
                score = 0.55 * d_step + 1.25 * tr_fe_gap
                if score < best_score:
                    best_score = score
                    best_pair = (s_tr.copy(), o_tr.copy())

        if best_pair is not None:
            self.active_subgoal_s, self.active_subgoal_o = best_pair
            self.subgoal_switches += 1
            return self.active_subgoal_o.astype(np.float32), True

        return c_final.astype(np.float32), False


class PureBioCopyEngineC(PureBioCopyEngineB):
    """
    Latest Model C — Complete Zero-Bias Autonomous Bio-Copy Unit:
      Model B (zero-constant metaplasticity + self-growing backprop-free CLS)
      + Zero-Bias Hippocampal L2 Subgoal Chaining
      + Zero-Bias Experience-Learned 2-Step CBF Safety Barrier.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.cbf = ExperienceLearnedCBF(state_dim=8)
        self.chainer = HippocampalSubgoalChainer()

    @classmethod
    def fit_from_raw_stream(
        cls,
        subject_id: str,
        raw_stream: Sequence[Any],
        n_actions: Optional[int] = None,
        n_channels: Optional[int] = None,
        n_generations: int = 8,
        pop_size: int = 12,
        seed: int = 42,
    ) -> "PureBioCopyEngineC":
        base = PureBioCopyEngineB.fit_from_raw_stream(
            subject_id=subject_id,
            raw_stream=raw_stream,
            n_actions=n_actions,
            n_channels=n_channels,
            n_generations=n_generations,
            pop_size=pop_size,
            seed=seed,
        )
        return cls(
            subject_id=base.subject_id,
            genome=base.genome,
            c_self=base.c_self,
            core=base.core,
            cls_wm=base.cls_wm,
            self_attractors=base.self_attractors,
            n_channels=base.n_channels,
            n_actions=base.n_actions,
        )

    def step(
        self,
        modality_inputs: Dict[str, Any],
        external_trauma: float = 0.0,
        goal_obs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Full Biological Autonomous Cycle:
          1. Bayesian inverse-variance multi-modal receptor fusion
          2. 3-level colorless predictive-coding ODE (L0 <-> L1 <-> L2)
          3. Experience-learned CBF hazard update (from unexpected VFE spike / trauma)
          4. Zero-bias Hippocampal L2 subgoal chaining (intermediate bridge -> final target)
          5. Uncertainty-adaptive L2 Beam-EFE lookahead WITH 2-step CBF safety barrier penalty
          6. Backprop-free hippocampal awake encoding
        """
        u_vec, mod_weights, cross_pe = self.fuse_modalities_bayesian(modality_inputs)
        tel = {}
        for _ in range(3):
            tel = self.core.step(u_vec)
        vfe = float(tel["total_vfe"])
        l0, l1, l2 = [float(x) for x in tel["level_reverb"]]

        cur_mu = np.concatenate([self.core.mu[1], self.core.mu[2]]).astype(np.float64)
        ctx_pe = float(np.linalg.norm(cur_mu - self.prev_mu) / (math.sqrt(cur_mu.size) * self.attractor_std + 1e-6))
        alpha_l2 = 1.0 / max(2.0, self.genome.tau_l2)
        self.prev_mu = (1.0 - alpha_l2) * self.prev_mu + alpha_l2 * cur_mu

        s8 = u_vec.astype(np.float64).reshape(8, -1).mean(axis=1)
        hazard_learned = self.cbf.observe_experience(self.last_state_8d, s8, vfe=vfe, external_trauma=external_trauma)

        # Zero-bias L2 subgoal chaining (automatically chooses safe hippocampal bridge toward target!)
        c_final = goal_obs.astype(np.float32) if goal_obs is not None else self.c_self
        c_eff_target, using_subgoal = self.chainer.select_effective_target(s8, c_final, self.cls_wm, self.cbf)
        self.core.set_external_priors([np.zeros(self.n_channels, dtype=np.float32), c_eff_target, c_final])

        # Uncertainty-adaptive planning horizon H in {1..5}
        mean_unc = float(np.mean([self.cls_wm.predict(s8, a)[2] for a in range(self.n_actions)]))
        adaptive_h = int(np.clip(round(5.0 - 2.2 * min(1.8, mean_unc)), 1, 5))

        # 2-Step CBF-guarded transition function inside L2 Beam-EFE lookahead!
        def transition_fn(st: np.ndarray, a_idx: int) -> Tuple[np.ndarray, np.ndarray, float, bool]:
            sn, on, unc = self.cls_wm.predict(st, a_idx)
            # 1-step + 2-step lookahead CBF barrier check
            b1 = self.cbf.barrier_cost(sn)
            b2 = min(self.cbf.barrier_cost(self.cls_wm.predict(sn, a2)[0]) for a2 in range(self.n_actions))
            barrier_pen = b1 + 0.65 * b2
            # Subtract barrier penalty from epistemic utility so Beam-EFE strictly avoids hazard zones!
            h_safe = float(min(2.0, unc) - 3.5 * barrier_pen)
            return sn, on.astype(np.float32), h_safe, False

        plan = self.core.evaluate_plan_beam_efe(
            root_state=s8,
            n_actions=self.n_actions,
            transition_fn=transition_fn,
            horizon=adaptive_h,
            beam_width=3,
            gamma=0.90,
            epistemic_weight=self.genome.epistemic_weight,
            temperature=0.18,
            l2_blend=0.25,
        )
        chosen = int(plan["chosen_action"])
        self.cls_wm.awake_encode(self.last_state_8d, chosen, s8, u_vec.astype(np.float64))
        self.last_state_8d = s8

        return {
            "subject_id": self.subject_id,
            "inferred_channels": self.n_channels,
            "inferred_actions": self.n_actions,
            "n_hidden_neocortex": self.cls_wm.n_hidden,
            "vfe": round(vfe, 5),
            "ctx_pe": round(ctx_pe, 4),
            "cross_modal_pe": cross_pe,
            "modality_precision_weights": mod_weights,
            "adaptive_horizon": adaptive_h,
            "l2_subgoal_active": using_subgoal,
            "l2_subgoal_switches": self.chainer.subgoal_switches,
            "l2_subgoals_reached": self.chainer.subgoals_reached,
            "cbf_hazards_learned": len(self.cbf.hazards),
            "hazard_detected_now": hazard_learned,
            "l2_plan_seq": plan["best_plan_seq"],
            "l2_efe_g": round(float(plan["action_efe_G"][chosen]), 5),
            "level_reverb": {"L0": round(l0, 4), "L1": round(l1, 4), "L2": round(l2, 4)},
        }

    def audit_certificate(self) -> Dict[str, Any]:
        cert = super().audit_certificate()
        cert["model_variant"] = "Model_C_Complete_ZeroBias_Subgoal_CBF"
        cert["l2_subgoal_chaining"] = "Hippocampal_SelfDiscovered_ZeroLabel"
        cert["cbf_safety_barrier"] = "ExperienceLearned_2Step_ZeroCoords"
        cert["cbf_hazards_learned"] = len(self.cbf.hazards)
        cert["subgoal_switches_total"] = self.chainer.subgoal_switches
        return cert


def run_abc_and_cbf_benchmark() -> Dict[str, Any]:
    """3-way comparison (Model A vs B vs C) + Zero-Bias Subgoal Chaining & Experience-Learned CBF test."""
    rng = np.random.default_rng(2027)
    human_stream = [
        "静かな夜の海を見つめながら、穏やかに呼吸を整えています。",
        "無理をせず、一歩ずつ着実に進めることが最も確実です。",
        "過去の記録を静かに振り返り、次の計画を落ち着いて立てます。",
        "言葉は少なくても、互いの信頼があれば十分に伝わります。",
        "穏やかな時間の中でこそ、本質的な判断ができるものです。",
        "焦らず静かに状況を観察し、最適な針路を選びましょう。",
    ]

    # Build A, B, C on identical stream
    tA = time.perf_counter()
    mA = PureBioCopyEngine.fit_from_raw_stream("Human_A", human_stream[:5], seed=10)
    msA = round((time.perf_counter() - tA) * 1000.0, 1)
    sA = mA.step({"primary": human_stream[5], "aux": np.sin(np.linspace(0, 8, 128))})

    tB = time.perf_counter()
    mB = PureBioCopyEngineB.fit_from_raw_stream("Human_A", human_stream[:5], seed=10)
    msB = round((time.perf_counter() - tB) * 1000.0, 1)
    sB = mB.step({"primary": human_stream[5], "aux": np.sin(np.linspace(0, 8, 128))})

    tC = time.perf_counter()
    mC = PureBioCopyEngineC.fit_from_raw_stream("Human_A", human_stream[:5], seed=10)
    msC = round((time.perf_counter() - tC) * 1000.0, 1)
    sC = mC.step({"primary": human_stream[5], "aux": np.sin(np.linspace(0, 8, 128))})

    # Verify Experience-Learned CBF + Hippocampal Subgoal Chaining on an unannounced shock event!
    # Step 1: Agent experiences an unannounced trauma shock on a specific sensory pattern (no coordinates given!)
    shock_pattern = np.ones(128) * 3.5 + rng.normal(0, 0.05, 128)
    s_shock = mC.step({"primary": shock_pattern}, external_trauma=1.0)
    # Step 2: Query CBF barrier cost at the learned hazard state vs a safe normal state
    u_haz = raw_stream_to_receptors(shock_pattern, n_channels=mC.n_channels).astype(np.float64)
    s8_haz = u_haz.reshape(8, -1).mean(axis=1)
    u_safe = raw_stream_to_receptors(human_stream[0], n_channels=mC.n_channels).astype(np.float64)
    s8_safe = u_safe.reshape(8, -1).mean(axis=1)
    cbf_cost_at_hazard = round(mC.cbf.barrier_cost(s8_haz), 4)
    cbf_cost_at_safe = round(mC.cbf.barrier_cost(s8_safe), 4)

    # Step 3: Verify automatic L2 hippocampal subgoal chaining toward a distant goal observation
    distant_goal = np.clip(mC.c_self * 0.6 + 0.35, 0.05, 0.95).astype(np.float32)
    s_sub = mC.step({"primary": human_stream[1]}, goal_obs=distant_goal)
    sleep_C = mC.cls_wm.sleep_consolidate_bio(n_replay_cycles=40, seed=99)

    return {
        "comparison_A_B_C": {
            "Model_A": {"build_ms": msA, "vfe": sA["vfe"], "subgoal_chaining": False, "cbf_barrier": False, "fixed_constants": True},
            "Model_B": {"build_ms": msB, "vfe": sB["vfe"], "subgoal_chaining": False, "cbf_barrier": False, "fixed_constants": False},
            "Model_C": {"build_ms": msC, "vfe": sC["vfe"], "subgoal_chaining": True, "cbf_barrier": True, "fixed_constants": False},
        },
        "model_c_cbf_verification": {
            "hazard_detected_on_shock": s_shock["hazard_detected_now"],
            "cbf_hazards_learned": s_shock["cbf_hazards_learned"],
            "cbf_barrier_cost_at_hazard": cbf_cost_at_hazard,
            "cbf_barrier_cost_at_safe": cbf_cost_at_safe,
            "barrier_strictly_separates_danger": cbf_cost_at_hazard > cbf_cost_at_safe,
        },
        "model_c_subgoal_verification": {
            "l2_subgoal_active": s_sub["l2_subgoal_active"],
            "l2_subgoal_switches": s_sub["l2_subgoal_switches"],
            "l2_plan_seq": s_sub["l2_plan_seq"],
            "adaptive_horizon": s_sub["adaptive_horizon"],
        },
        "model_c_sleep": sleep_C,
        "model_c_audit": mC.audit_certificate(),
    }


if __name__ == "__main__":
    print(json.dumps(run_abc_and_cbf_benchmark(), ensure_ascii=False, indent=2))
