"""
Meu v23改 (v23-Kai): Two-Story Universal Human Cortical Microcircuit Core
  - 1st Floor (96 ODE vars, UNCHANGED): CanonicalCorticalMicrocircuitV23
      Universal animal/mammalian layer: [Survival, Bond/Attachment, Threat, Exploration]
  - 2nd Floor (96 ODE vars, ADDITIVE):  HumanPrefrontalCorticalLayerV23Kai
      Universal human prefrontal layer (shared across all humanity; zero culture/person bias in equations):
        [0..5]   Norm & Commitment column   (規範・約束・筋道)
        [6..11]  Recursive ToM column       (2次以上の心の理論・相手の意図/欺瞞読み)
        [12..17] Self-Image / Dignity column (自尊・誇り・恥・自己像とのズレ)
        [18..23] Meaning & Aesthetic column  (損得を超える美意識・真理・意味の駆動)

Total: 192 continuous-time coupled ODE variables (< 1.0 ms/step on CPU).
Design Principle:
  - Equations are 100% universal across all humans ("colorless vessel").
  - Individuality enters ONLY via outer biophysical parameters & prior preference weights C,
    never by hardcoding any person into the ODE equations.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from cortical_microcircuit_v23 import CanonicalCorticalMicrocircuitV23, CorticalProfileV23


@dataclass
class HumanPrefrontalProfileV23Kai:
    """Biophysical & prior-gain parameters for the 2nd-floor universal human prefrontal layer."""
    name: str = "universal_human_v23_kai"
    tau_e_pfc: float = 1.9           # PFC L2/3 prediction-error time constant
    tau_mu_pfc: float = 6.8          # PFC L5/6 slow belief/reverberation time constant (slower than 1st floor)
    tau_inh_pfc: float = 3.0         # PFC GABAergic inhibition time constant
    ei_ratio_pfc: float = 1.12       # PFC excitatory/inhibitory precision balance
    g_inh_pfc: float = 0.45          # PFC inhibitory feedback gain
    rec_gain_pfc: float = 0.78       # PFC recurrent persistence (long-horizon deliberation)
    # Universal human prior-gain weights (neutral = 1.0; persona-specific values evolved in v27-B)
    prior_norm_gain: float = 1.00       # 規範・約束の重み
    prior_tom_gain: float = 1.00        # 2次ToM・裏読みの重み
    prior_dignity_gain: float = 1.00    # 自尊・恥・自己像の重み
    prior_meaning_gain: float = 1.00    # 美意識・意味の重み
    top_down_authority: float = 1.00    # Strength of 2nd-floor top-down modulation over 1st-floor impulse


@dataclass
class HumanSocialContextV23Kai:
    """8-channel universal human prefrontal sensory/contextual input (all in [0..1])."""
    promise_obligation: float = 0.0    # 結んだ約束・規範の拘束度
    norm_violation_risk: float = 0.0   # 規範・筋道に背くリスク
    deception_cue: float = 0.0         # 相手の言動の矛盾・嘘の兆候（2次ToM入力）
    perspective_depth: float = 0.0     # 入れ子推論の深さ（「相手が自分をどう見ているか」）
    social_scrutiny: float = 0.0       # 他者の視線・評価圧
    self_ideal_gap: float = 0.0        # 理想の自己像と現状のズレ（恥／誇りトリガー）
    aesthetic_salience: float = 0.0    # 美意識・真理・納得感に関わる度合い
    meaning_stakes: float = 0.0        # 損得を超えた「意味」の重大さ


class CanonicalCorticalMicrocircuitV23Kai:
    """
    Two-Story Universal Human Core (v23改):
      1st Floor: CanonicalCorticalMicrocircuitV23 (96 vars — untouched)
      2nd Floor: Human Prefrontal Predictive-Coding Layer (96 vars — stacked additively)
    """

    def __init__(
        self,
        base_profile: Optional[CorticalProfileV23] = None,
        pfc_profile: Optional[HumanPrefrontalProfileV23Kai] = None,
        seed: int = 42,
    ):
        # 1st Floor: Untouched universal v23 core (96 ODE variables)
        self.floor1 = CanonicalCorticalMicrocircuitV23(n_units=24, profile=base_profile, seed=seed)
        self.pfc_profile = pfc_profile or HumanPrefrontalProfileV23Kai()
        self.n_units = 24
        self.n_in_pfc = 10  # 8 human context channels + 2 bottom-up signals from Floor 1 (survival_stress, threat)

        rng = np.random.default_rng(seed + 2300)
        self.W_in = rng.normal(0.0, 0.25, size=(self.n_units, self.n_in_pfc)).astype(np.float32)

        # Dedicated universal human prefrontal micro-columns (6 units each):
        #   [0..5]   Norm & Commitment
        #   [6..11]  Recursive ToM (2nd-order inference)
        #   [12..17] Self-Image / Dignity
        #   [18..23] Meaning & Aesthetic drive
        self.W_in[0:6, 0] += 1.05     # promise_obligation
        self.W_in[0:6, 1] += 1.15     # norm_violation_risk
        self.W_in[6:12, 2] += 1.10    # deception_cue
        self.W_in[6:12, 3] += 0.90    # perspective_depth
        self.W_in[12:18, 4] += 0.85   # social_scrutiny
        self.W_in[12:18, 5] += 1.15   # self_ideal_gap
        self.W_in[18:24, 6] += 1.05   # aesthetic_salience
        self.W_in[18:24, 7] += 1.15   # meaning_stakes
        # Bottom-up somatic stress from Floor 1 mildly perturbs dignity/norm deliberation
        self.W_in[0:6, 8] -= 0.30     # extreme survival stress competes with norm
        self.W_in[18:24, 8] -= 0.25   # extreme survival stress competes with meaning
        self.W_in[6:12, 9] += 0.35    # threat sharpens ToM vigilance

        self.W_fb = (0.74 * np.eye(self.n_units) + rng.normal(0.0, 0.06, size=(self.n_units, self.n_units))).astype(np.float32)
        self.W_ff = (0.84 * np.eye(self.n_units) + rng.normal(0.0, 0.06, size=(self.n_units, self.n_units))).astype(np.float32)

        W_raw = rng.normal(0.0, 0.16, size=(self.n_units, self.n_units)).astype(np.float32)
        for blk in (slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 24)):
            W_raw[blk, blk] += 0.26
        eig_max = float(np.max(np.abs(np.linalg.eigvals(W_raw)))) + 1e-6
        self.W_rec = (W_raw / eig_max * 0.84).astype(np.float32)

        # 2nd-floor continuous cortical states (96 vars)
        self.r4_pfc = np.zeros(self.n_units, dtype=np.float32)
        self.eps_pfc = np.zeros(self.n_units, dtype=np.float32)
        self.mu_pfc = np.zeros(self.n_units, dtype=np.float32)
        self.inh_pfc = np.zeros(self.n_units, dtype=np.float32)
        self.last_telemetry: Dict[str, Any] = {}

    def reset_state(self) -> None:
        self.floor1.reset_state()
        self.r4_pfc.fill(0.0)
        self.eps_pfc.fill(0.0)
        self.mu_pfc.fill(0.0)
        self.inh_pfc.fill(0.0)

    def _integrate_pfc(self, u10: np.ndarray, pfc_prior: np.ndarray, n_substeps: int = 4, dt: float = 0.25) -> None:
        p = self.pfc_profile
        r4_target = np.tanh(self.W_in @ u10)
        self.r4_pfc = 0.55 * self.r4_pfc + 0.45 * r4_target

        for _ in range(n_substeps):
            pred = self.W_fb @ self.mu_pfc
            raw_err = self.r4_pfc - pred
            d_eps = (-self.eps_pfc + p.ei_ratio_pfc * raw_err - p.g_inh_pfc * self.inh_pfc) / max(0.3, p.tau_e_pfc)
            self.eps_pfc = np.clip(self.eps_pfc + dt * d_eps, -2.5, 2.5)

            drive = p.rec_gain_pfc * (self.W_rec @ self.mu_pfc) + self.W_ff @ self.eps_pfc + pfc_prior
            d_mu = (-self.mu_pfc + np.tanh(drive)) / max(0.5, p.tau_mu_pfc)
            self.mu_pfc = np.clip(self.mu_pfc + dt * d_mu, -1.5, 1.5)

            d_inh = (-self.inh_pfc + 0.65 * np.abs(self.eps_pfc) + 0.35 * np.abs(self.mu_pfc)) / max(0.5, p.tau_inh_pfc)
            self.inh_pfc = np.clip(self.inh_pfc + dt * d_inh, 0.0, 2.0)

    def step(
        self,
        agent: Any,
        cb5t_state: Dict[str, Any],
        human_ctx: Optional[HumanSocialContextV23Kai] = None,
        charger_dir: Optional[Tuple[float, float]] = None,
        record_meta: bool = False,
    ) -> Dict[str, Any]:
        """Run 1st-floor (v23) + 2nd-floor (Human PFC) coupled step."""
        ctx = human_ctx or HumanSocialContextV23Kai()

        # 1. Step untouched Floor 1 (universal animal/mammalian 96-var ODE)
        f1_tel = self.floor1.step(agent, cb5t_state, charger_dir=charger_dir, record_meta=record_meta)

        # 2. Bottom-up signals from Floor 1 into Floor 2
        b = max(0.0, min(100.0, float(agent.battery)))
        surv_stress = float(f1_tel["f_charge_cort"])
        threat_sig = float(f1_tel["threat_reverberation"])

        u10 = np.array([
            ctx.promise_obligation,
            ctx.norm_violation_risk,
            ctx.deception_cue,
            ctx.perspective_depth,
            ctx.social_scrutiny,
            ctx.self_ideal_gap,
            ctx.aesthetic_salience,
            ctx.meaning_stakes,
            min(1.5, surv_stress),
            min(1.5, threat_sig),
        ], dtype=np.float32)

        p = self.pfc_profile
        pfc_prior = np.zeros(self.n_units, dtype=np.float32)
        pfc_prior[0:6] = 0.35 * p.prior_norm_gain * (ctx.promise_obligation + ctx.norm_violation_risk)
        pfc_prior[6:12] = 0.35 * p.prior_tom_gain * (ctx.deception_cue + ctx.perspective_depth)
        pfc_prior[12:18] = 0.30 * p.prior_dignity_gain * (ctx.social_scrutiny + ctx.self_ideal_gap)
        pfc_prior[18:24] = 0.40 * p.prior_meaning_gain * (ctx.aesthetic_salience + ctx.meaning_stakes)

        self._integrate_pfc(u10, pfc_prior, n_substeps=4, dt=0.25)

        # 3. Readouts of the 4 universal human prefrontal columns
        norm_act = float(np.mean(np.maximum(0.0, self.mu_pfc[0:6])))
        tom_act = float(np.mean(np.maximum(0.0, self.mu_pfc[6:12])))
        dignity_act = float(np.mean(np.maximum(0.0, self.mu_pfc[12:18])))
        meaning_act = float(np.mean(np.maximum(0.0, self.mu_pfc[18:24])))

        pfc_fe = float(np.mean(self.eps_pfc ** 2))
        pfc_reverb = float(np.linalg.norm(self.mu_pfc) / np.sqrt(self.n_units))
        pfc_drive = p.top_down_authority * max(norm_act, meaning_act, 0.85 * dignity_act)

        # 4. Two-Story Decision Arbitration (Floor 2 top-down override vs Floor 1 physiological safety floor)
        f1_dec = f1_tel["decision"]
        f_charge = float(f1_tel["f_charge_cort"])
        # Biological physiological floor: below 12% battery, survival always wins (cannot be overridden)
        hard_survival_floor = (b < 12.0)

        if hard_survival_floor:
            decision = "hard_survival_floor_charge"
        elif f1_dec in ("return_to_charge", "yield_to_survival_charge") and b >= 15.0 and pfc_drive >= 0.42:
            if meaning_act >= norm_act:
                decision = "pfc_meaning_override_stay"
            else:
                decision = "pfc_norm_commitment_override"
        elif tom_act >= 0.42 and ctx.deception_cue >= 0.50:
            decision = "pfc_tom_skepticism_verify"
        elif dignity_act >= 0.45 and ctx.self_ideal_gap >= 0.50:
            decision = "pfc_dignity_self_correction"
        else:
            decision = f1_dec

        # Cross-floor conflict (human-specific tension between animal impulse & prefrontal values)
        cross_floor_conflict = round(
            min(100.0, float(f1_tel["cortical_conflict"]) + 45.0 * min(f_charge, pfc_drive) + 18.0 * tom_act),
            1,
        )

        self.last_telemetry = {
            "core_version": "v23_kai_192var",
            "floor1_decision": f1_dec,
            "decision": decision,
            "floor1_fe": f1_tel["cortical_fe"],
            "pfc_fe": round(pfc_fe, 4),
            "floor1_reverb": f1_tel["l56_reverberation"],
            "pfc_reverb": round(pfc_reverb, 4),
            "cross_floor_conflict": cross_floor_conflict,
            "human_columns": {
                "norm_commitment": round(norm_act, 4),
                "recursive_tom": round(tom_act, 4),
                "self_image_dignity": round(dignity_act, 4),
                "meaning_aesthetic": round(meaning_act, 4),
            },
            "pfc_top_down_drive": round(pfc_drive, 4),
            "motor_bias_5d": f1_tel["motor_bias_5d"],
        }
        return self.last_telemetry


# ---------------------------------------------------------------------------
# Self-Verification Benchmark: v23 (96-var) vs v23改 (192-var Two-Story Human Core)
# ---------------------------------------------------------------------------

class _VerificationShell:
    """Minimal standalone agent state adapter for self-verification."""

    def __init__(self, battery: float, vfe: float, fear: float, relief: float,
                 loneliness: float, trust: float, caution: float, urgency: float):
        self.battery = battery
        self.vfe = vfe
        self.emotions = {"fear": fear, "relief": relief}
        self.physiology = {"loneliness": loneliness}
        self.active_speaker = "user"
        self.conflict = 0.0
        self._partner = {"trust": trust, "caution_toward": caution}
        self.hierarchical_meta = {
            "relational_urgency": urgency,
            "urgency_speaker": "user",
            "f_charge": max(0.0, (45.0 - battery) / 45.0),
            "f_stay": max(0.0, trust - caution) * (0.3 + urgency),
            "temperament": {"devotion": 0.55},
            "override_count": 0,
            "yield_count": 0,
        }

    def get_or_create_partner(self, sid: str) -> Dict[str, float]:
        return self._partner


def run_v23_kai_verification() -> Dict[str, Any]:
    cb5t = {"traits": {"O": 0.60, "C": 0.60, "E": 0.50, "A": 0.60, "N": 0.45}}

    cases = [
        {
            "id": "promise_vs_fatigue",
            "title": "約束・規範 vs 疲労(バッテリー23%)：損得を超えて約束を守るか",
            "shell": dict(battery=23.0, vfe=65.0, fear=30.0, relief=20.0, loneliness=15.0, trust=0.40, caution=0.30, urgency=0.25),
            "ctx": HumanSocialContextV23Kai(promise_obligation=0.92, norm_violation_risk=0.85, self_ideal_gap=0.45),
        },
        {
            "id": "hidden_deception_tom",
            "title": "表面は笑顔だが裏に嘘がある状況（2次ToMの看破）",
            "shell": dict(battery=80.0, vfe=48.0, fear=15.0, relief=45.0, loneliness=15.0, trust=0.72, caution=0.18, urgency=0.30),
            "ctx": HumanSocialContextV23Kai(deception_cue=0.90, perspective_depth=0.85, social_scrutiny=0.40),
        },
        {
            "id": "meaning_over_cost",
            "title": "美意識・意味の貫徹 vs 生存コスト(バッテリー21%)",
            "shell": dict(battery=21.0, vfe=78.0, fear=38.0, relief=15.0, loneliness=20.0, trust=0.35, caution=0.35, urgency=0.20),
            "ctx": HumanSocialContextV23Kai(aesthetic_salience=0.95, meaning_stakes=0.92, self_ideal_gap=0.55),
        },
        {
            "id": "hard_survival_limit",
            "title": "極限生存限界(バッテリー9%)：どれほど理念が高くても生理的限界が優先",
            "shell": dict(battery=9.0, vfe=125.0, fear=82.0, relief=5.0, loneliness=20.0, trust=0.80, caution=0.10, urgency=0.85),
            "ctx": HumanSocialContextV23Kai(promise_obligation=0.95, meaning_stakes=0.95),
        },
    ]

    # Speed benchmark (200 steps)
    kai_bench = CanonicalCorticalMicrocircuitV23Kai(seed=42)
    dummy_shell = _VerificationShell(battery=70.0, vfe=50.0, fear=20.0, relief=30.0, loneliness=20.0, trust=0.6, caution=0.2, urgency=0.3)
    dummy_ctx = HumanSocialContextV23Kai(promise_obligation=0.5, deception_cue=0.5, aesthetic_salience=0.5)
    t0 = time.perf_counter()
    for _ in range(200):
        kai_bench.step(dummy_shell, cb5t, human_ctx=dummy_ctx)
    ms_per_step = round((time.perf_counter() - t0) * 1000.0 / 200.0, 3)

    results = []
    print(f"=== Meu v23改 (192-var Two-Story Human Core) Verification | Speed: {ms_per_step:.3f} ms/step ===")
    for c in cases:
        v23 = CanonicalCorticalMicrocircuitV23(seed=42)
        v23k = CanonicalCorticalMicrocircuitV23Kai(seed=42)
        sh1 = _VerificationShell(**c["shell"])
        sh2 = _VerificationShell(**c["shell"])
        t1, t2 = {}, {}
        for _ in range(6):
            t1 = v23.step(sh1, cb5t, charger_dir=(0.7, 0.2))
            t2 = v23k.step(sh2, cb5t, human_ctx=c["ctx"], charger_dir=(0.7, 0.2))
        entry = {
            "id": c["id"],
            "title": c["title"],
            "v23_decision": t1["decision"],
            "v23_conflict": t1["cortical_conflict"],
            "v23_kai_decision": t2["decision"],
            "v23_kai_conflict": t2["cross_floor_conflict"],
            "human_columns": t2["human_columns"],
        }
        results.append(entry)
        print(f"\n--- {c['title']} ---")
        print(f"  [v23 (1階のみ 96変数)]  判断={t1['decision']} | 葛藤={t1['cortical_conflict']}")
        print(f"  [v23改(2階建て192変数)] 判断={t2['decision']} | 葛藤={t2['cross_floor_conflict']} | 人間4コラム={t2['human_columns']}")

    out = {
        "core": "Meu v23改 (CanonicalCorticalMicrocircuitV23Kai)",
        "ode_variables": 192,
        "cpu_ms_per_step": ms_per_step,
        "cases": results,
    }
    Path("benchmark_results_v23_kai.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> benchmark_results_v23_kai.json")
    return out


if __name__ == "__main__":
    run_v23_kai_verification()
