"""
v23 Local Cortical Slice FEP Core (Canonical Cortical Microcircuit, Bastos et al. 2012 / Friston):
Replaces the fixed-coefficient FEP/MPPI core while keeping ALL outer modules
(2-layer SQLite RAG, 768d Neural Gates, Multi-Speaker ToM, Vocal-Tract LLM, /api/v1/*)
100% identical — enabling direct head-to-head core comparison (v21.2 vs v22 vs v23).

Architecture (96 coupled continuous-time ODE units, < 1 ms/step on CPU):
  - Layer 4 (r4, 24 units)      : Sensory / somatic / relational input drive
  - Layer 2/3 (eps, 24 units)   : Superficial precision-weighted prediction-error neurons
  - Layer 5/6 (mu, 24 units)    : Deep recurrent prediction / belief population (slower tau_mu)
  - Inhibitory (inh, 24 units)  : GABAergic interneurons regulating E/I balance & gain saturation

Also provides `fit_persona_profile()` for a transparent, non-exaggerated Functional Partial
Persona Copy PoC: assimilating a target individual's behavioral signature (reaction tempo /
reverberation half-life, exploration amplitude, relational bond bias) into local cortical
biophysical parameters (tau_mu, ei_ratio, rec_gain, prior_explore_gain, prior_bond_gain).
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple
import numpy as np


@dataclass
class CorticalProfileV23:
    name: str = "default_cortical"
    tau_e: float = 1.6          # L2/3 error membrane time constant
    tau_mu: float = 4.8         # L5/6 deep belief time constant (slower -> organic reverberation)
    tau_inh: float = 2.6        # Inhibitory interneuron time constant
    ei_ratio: float = 1.08      # Excitatory / Inhibitory precision gain balance
    g_inh: float = 0.48         # GABAergic inhibitory feedback gain
    rec_gain: float = 0.72      # L5/6 recurrent persistence (spectral-radius scaled)
    prior_bond_gain: float = 1.05
    prior_explore_gain: float = 1.00


class CanonicalCorticalMicrocircuitV23:
    """3-layer continuous-time predictive coding microcircuit (L4 -> L2/3 -> L5/6 + Inhibitory)."""

    def __init__(self, n_units: int = 24, profile: Optional[CorticalProfileV23] = None, seed: int = 42):
        self.n_units = int(n_units)
        self.profile = profile or CorticalProfileV23()
        rng = np.random.default_rng(seed)

        # Structured cortical connectivity (12 sensory/somatic channels -> 24 cortical units)
        self.n_in = 12
        self.W_in = rng.normal(0.0, 0.35, size=(self.n_units, self.n_in)).astype(np.float32)
        # Assign dedicated micro-columns inside the 24 units for interpretable physiological readout:
        #   [0..5]   homeostatic survival column
        #   [6..11]  relational bond / social column
        #   [12..17] threat / affective reverberation column
        #   [18..23] epistemic exploration / motor rhythm column
        self.W_in[0:6, 1] += 0.95    # battery deficit -> survival column
        self.W_in[0:6, 2] += 1.35    # critical battery surge -> survival column
        self.W_in[6:12, 6] += 0.75   # speaker trust -> bond column
        self.W_in[6:12, 8] += 1.10   # relational urgency -> bond column
        self.W_in[6:12, 7] -= 0.95   # speaker caution suppresses bond column
        self.W_in[12:18, 0] += 0.65  # VFE -> threat/salience column
        self.W_in[12:18, 3] += 1.05  # fear -> threat column
        self.W_in[12:18, 4] -= 0.45  # relief calms threat column
        self.W_in[18:24, 11] += 0.85 # novelty -> exploration column
        self.W_in[18:24, 5] += 0.45  # loneliness -> exploration/foraging column

        # L5/6 -> L2/3 top-down generative prediction feedback (identity + structured lateral)
        self.W_fb = (0.72 * np.eye(self.n_units) + rng.normal(0.0, 0.08, size=(self.n_units, self.n_units))).astype(np.float32)
        # L2/3 -> L5/6 feedforward prediction-error projection
        self.W_ff = (0.82 * np.eye(self.n_units) + rng.normal(0.0, 0.08, size=(self.n_units, self.n_units))).astype(np.float32)
        # L5/6 recurrent connectivity normalized to spectral radius <= 0.85 for stable reverberation
        W_raw = rng.normal(0.0, 0.18, size=(self.n_units, self.n_units)).astype(np.float32)
        for blk in (slice(0, 6), slice(6, 12), slice(12, 18), slice(18, 24)):
            W_raw[blk, blk] += 0.24
        eig_max = float(np.max(np.abs(np.linalg.eigvals(W_raw)))) + 1e-6
        self.W_rec = (W_raw / eig_max * 0.82).astype(np.float32)

        # Cortical state vectors
        self.r4 = np.zeros(self.n_units, dtype=np.float32)
        self.eps_l23 = np.zeros(self.n_units, dtype=np.float32)
        self.mu_l56 = np.zeros(self.n_units, dtype=np.float32)
        self.inh = np.zeros(self.n_units, dtype=np.float32)
        self.prev_motor_bias = np.zeros(5, dtype=np.float32)

        self.last_telemetry: Dict[str, Any] = {
            "profile": self.profile.name,
            "cortical_fe": 0.0,
            "l23_error_norm": 0.0,
            "l56_reverberation": 0.0,
            "ei_activity": 1.0,
            "cortical_conflict": 0.0,
            "f_charge_cort": 0.0,
            "f_stay_cort": 0.0,
            "decision": "stay_normal",
            "motor_bias_5d": [0.0] * 5,
        }

    def reset_state(self) -> None:
        self.r4.fill(0.0)
        self.eps_l23.fill(0.0)
        self.mu_l56.fill(0.0)
        self.inh.fill(0.0)
        self.prev_motor_bias.fill(0.0)

    def _integrate_raw(self, u12: np.ndarray, meta_prior: np.ndarray, n_substeps: int = 4, dt: float = 0.25) -> None:
        p = self.profile
        r4_target = np.tanh(self.W_in @ u12)
        self.r4 = 0.55 * self.r4 + 0.45 * r4_target

        for _ in range(n_substeps):
            # L2/3 superficial prediction-error dynamics with E/I precision gain & GABAergic inhibition
            pred = self.W_fb @ self.mu_l56
            raw_err = self.r4 - pred
            d_eps = (-self.eps_l23 + p.ei_ratio * raw_err - p.g_inh * self.inh) / max(0.3, p.tau_e)
            self.eps_l23 = np.clip(self.eps_l23 + dt * d_eps, -2.5, 2.5)

            # L5/6 deep representation dynamics (slower tau_mu -> continuous reverberation & smooth hesitation)
            drive = p.rec_gain * (self.W_rec @ self.mu_l56) + self.W_ff @ self.eps_l23 + meta_prior
            d_mu = (-self.mu_l56 + np.tanh(drive)) / max(0.5, p.tau_mu)
            self.mu_l56 = np.clip(self.mu_l56 + dt * d_mu, -1.5, 1.5)

            # Inhibitory interneuron population (homeostatic E/I regulation)
            d_inh = (-self.inh + 0.65 * np.abs(self.eps_l23) + 0.35 * np.abs(self.mu_l56)) / max(0.5, p.tau_inh)
            self.inh = np.clip(self.inh + dt * d_inh, 0.0, 2.0)

    def step(
        self,
        agent: Any,
        cb5t_state: Dict[str, Any],
        charger_dir: Optional[Tuple[float, float]] = None,
        record_meta: bool = False,
    ) -> Dict[str, Any]:
        """Run one continuous cortical slice step and emit motor bias + hierarchical conflict telemetry."""
        tr = cb5t_state["traits"]
        hm = agent.hierarchical_meta
        sid = agent.active_speaker
        pm = agent.get_or_create_partner(sid)

        b = max(0.0, min(100.0, float(agent.battery)))
        bat_def = max(0.0, (50.0 - b) / 50.0) ** 1.35
        crit_surge = 2.6 * ((15.0 - b) / 15.0) if b < 15.0 else 0.0
        trust = float(pm.get("trust", 0.35))
        caution = float(pm.get("caution_toward", 0.30))
        urgency = float(hm.get("relational_urgency", 0.0))
        if hm.get("urgency_speaker") and hm.get("urgency_speaker") != sid:
            urgency = 0.0
        cdx, cdy = (float(charger_dir[0]), float(charger_dir[1])) if charger_dir is not None else (0.0, 0.0)

        u12 = np.array([
            min(1.0, float(agent.vfe) / 150.0),
            bat_def,
            crit_surge,
            float(agent.emotions.get("fear", 0.0)) / 100.0,
            float(agent.emotions.get("relief", 0.0)) / 100.0,
            float(agent.physiology.get("loneliness", 20.0)) / 100.0,
            trust,
            caution,
            urgency,
            cdx,
            cdy,
            min(1.0, float(tr["O"])),
        ], dtype=np.float32)

        # Top-down meta-priors from CB5T + slow temperament injected into L5/6 columns
        devotion = float(hm.get("temperament", {}).get("devotion", 0.50))
        meta_prior = np.zeros(self.n_units, dtype=np.float32)
        meta_prior[0:6] = (0.25 * float(tr["N"]) + (1.2 if b < 13.0 else 0.0)) * (bat_def + crit_surge)
        trust_gate = max(0.0, trust - caution - 0.15)
        meta_prior[6:12] = self.profile.prior_bond_gain * trust_gate * (0.20 + 1.15 * urgency) * (0.65 + 0.55 * devotion)
        meta_prior[18:24] = 0.30 * self.profile.prior_explore_gain * float(tr["O"])

        self._integrate_raw(u12, meta_prior, n_substeps=4, dt=0.25)

        # Column readouts from deep L5/6 cortical population
        surv_act = float(np.mean(np.maximum(0.0, self.mu_l56[0:6])))
        bond_act = float(np.mean(np.maximum(0.0, self.mu_l56[6:12])))
        threat_act = float(np.mean(np.maximum(0.0, self.mu_l56[12:18])))
        explore_act = float(np.mean(self.mu_l56[18:24]))

        # Biophysical lateral inhibition: acute metabolic crisis (b < 26%) suppresses cortical bond reverberation
        crisis_inhib = max(0.0, (26.0 - b) / 8.0)
        bond_eff = max(0.0, bond_act - 0.85 * crisis_inhib)
        f_charge_cort = max(0.0, 0.70 * float(hm.get("f_charge", 0.0)) + 0.85 * surv_act + 1.85 * crisis_inhib)
        f_stay_cort = max(
            0.0,
            (0.70 * float(hm.get("f_stay", 0.0)) + 0.95 * bond_eff) * (1.0 if trust_gate > 0.0 else 0.0) * max(0.0, 1.0 - 0.75 * crisis_inhib),
        )

        # Emergent cortical free energy & conflict (combines column competition + L2/3 prediction-error energy)
        cort_fe = float(np.mean(self.eps_l23 ** 2))
        l23_norm = float(np.linalg.norm(self.eps_l23) / np.sqrt(self.n_units))
        l56_reverb = float(np.linalg.norm(self.mu_l56) / np.sqrt(self.n_units))
        ei_act = float(np.mean(np.abs(self.mu_l56)) / (np.mean(self.inh) + 0.25))

        denom = f_charge_cort + f_stay_cort + 1e-6
        col_balance = (2.0 * min(f_charge_cort, f_stay_cort)) / denom
        col_intensity = min(1.0, (f_charge_cort + f_stay_cort) / 1.1)
        cortical_conflict = round(min(100.0, 100.0 * col_balance * col_intensity + 18.0 * l23_norm), 1)

        if f_charge_cort >= 0.30:
            if f_stay_cort > f_charge_cort:
                decision = "override_stay_for_bond"
                if record_meta:
                    hm["override_count"] = int(hm.get("override_count", 0)) + 1
            elif f_stay_cort >= 0.30:
                decision = "yield_to_survival_charge"
                if record_meta:
                    hm["yield_count"] = int(hm.get("yield_count", 0)) + 1
            else:
                decision = "return_to_charge"
        else:
            decision = "stay_normal"

        # Smooth 5D motor bias readout from L5/6 state (low-jerk cortical momentum + survival charger steering)
        expl_scale = max(0.15, 1.0 - 0.85 * crisis_inhib)
        raw_bias = np.array([
            0.30 * expl_scale * self.profile.prior_explore_gain * explore_act + 0.65 * (surv_act + crisis_inhib) * cdx,
            0.22 * expl_scale * self.profile.prior_explore_gain * float(np.mean(self.mu_l56[18:21] - self.mu_l56[21:24])) + 0.65 * (surv_act + crisis_inhib) * cdy,
            0.22 * float(np.mean(self.eps_l23[18:24])),
            0.12 * (bond_act - threat_act),
            0.55 * (bond_act - threat_act),
        ], dtype=np.float32)
        motor_bias = 0.60 * self.prev_motor_bias + 0.40 * raw_bias
        self.prev_motor_bias = motor_bias

        hm["f_charge"] = round(f_charge_cort, 3)
        hm["f_stay"] = round(f_stay_cort, 3)
        hm["hier_conflict"] = cortical_conflict
        hm["decision"] = decision
        agent.conflict = round(max(float(agent.conflict), cortical_conflict), 1)

        self.last_telemetry = {
            "profile": self.profile.name,
            "biophysics": asdict(self.profile),
            "cortical_fe": round(cort_fe, 4),
            "l23_error_norm": round(l23_norm, 4),
            "l56_reverberation": round(l56_reverb, 4),
            "threat_reverberation": round(threat_act, 4),
            "ei_activity": round(ei_act, 3),
            "cortical_conflict": cortical_conflict,
            "f_charge_cort": round(f_charge_cort, 3),
            "f_stay_cort": round(f_stay_cort, 3),
            "decision": decision,
            "motor_bias_5d": [round(float(x), 3) for x in motor_bias.tolist()],
        }
        return self.last_telemetry

    def measure_impulse_signature(self) -> Dict[str, float]:
        """Measure biophysical behavioral signature of current profile (for persona assimilation)."""
        self.reset_state()
        u_shock = np.zeros(self.n_in, dtype=np.float32)
        u_shock[3] = 0.90  # acute fear pulse
        u_shock[11] = 0.80 # novelty
        prior = np.zeros(self.n_units, dtype=np.float32)
        prior[18:24] = 0.35 * self.profile.prior_explore_gain
        prior[6:12] = 0.40 * self.profile.prior_bond_gain

        # 3 ticks of acute shock, then 14 ticks of zero-input decay
        for _ in range(3):
            self._integrate_raw(u_shock, prior, n_substeps=4, dt=0.25)
        peak_threat = float(np.mean(np.maximum(0.0, self.mu_l56[12:18]))) + 1e-6
        explore_amp = float(np.mean(np.abs(self.mu_l56[18:24])))
        bond_amp = float(np.mean(np.maximum(0.0, self.mu_l56[6:12])))

        u_zero = np.zeros(self.n_in, dtype=np.float32)
        zero_prior = np.zeros(self.n_units, dtype=np.float32)
        halflife = 14.0
        for step_i in range(1, 15):
            self._integrate_raw(u_zero, zero_prior, n_substeps=4, dt=0.25)
            cur = float(np.mean(np.maximum(0.0, self.mu_l56[12:18])))
            if cur <= 0.5 * peak_threat:
                halflife = float(step_i)
                break
        return {
            "reverberation_halflife": halflife,
            "explore_amplitude": round(explore_amp, 4),
            "bond_amplitude": round(bond_amp, 4),
        }


def fit_persona_profile(
    target_name: str,
    target_signature: Dict[str, float],
    n_trials: int = 80,
    seed: int = 0,
) -> Tuple[CorticalProfileV23, Dict[str, Any]]:
    """
    Functional Partial Persona Copy PoC:
    Fits local cortical biophysical parameters (tau_mu, ei_ratio, rec_gain, prior_explore_gain,
    prior_bond_gain) to match a target individual's behavioral signature.
    """
    rng = np.random.default_rng(seed)

    def _loss(sig: Dict[str, float]) -> float:
        l_hl = ((sig["reverberation_halflife"] - target_signature["reverberation_halflife"]) / 6.0) ** 2
        l_ex = ((sig["explore_amplitude"] - target_signature["explore_amplitude"]) / 0.35) ** 2
        l_bd = ((sig["bond_amplitude"] - target_signature["bond_amplitude"]) / 0.35) ** 2
        return float((l_hl + l_ex + l_bd) / 3.0)

    base_prof = CorticalProfileV23(name=f"{target_name}_base")
    base_circ = CanonicalCorticalMicrocircuitV23(profile=base_prof, seed=42)
    base_sig = base_circ.measure_impulse_signature()
    base_mse = _loss(base_sig)

    best_prof = base_prof
    best_sig = base_sig
    best_mse = base_mse

    for _ in range(n_trials):
        cand = CorticalProfileV23(
            name=target_name,
            tau_e=float(rng.uniform(0.9, 2.8)),
            tau_mu=float(rng.uniform(1.8, 9.5)),
            tau_inh=float(rng.uniform(1.5, 4.5)),
            ei_ratio=float(rng.uniform(0.75, 1.55)),
            g_inh=float(rng.uniform(0.25, 0.75)),
            rec_gain=float(rng.uniform(0.40, 0.90)),
            prior_bond_gain=float(rng.uniform(0.45, 1.85)),
            prior_explore_gain=float(rng.uniform(0.40, 1.90)),
        )
        c = CanonicalCorticalMicrocircuitV23(profile=cand, seed=42)
        sig = c.measure_impulse_signature()
        mse = _loss(sig)
        if mse < best_mse:
            best_mse = mse
            best_prof = cand
            best_sig = sig

    report = {
        "target_name": target_name,
        "target_signature": target_signature,
        "baseline_signature": base_sig,
        "baseline_mse": round(base_mse, 5),
        "fitted_signature": best_sig,
        "fitted_mse": round(best_mse, 5),
        "mse_reduction_pct": round(100.0 * (base_mse - best_mse) / (base_mse + 1e-9), 1),
        "fitted_biophysics": asdict(best_prof),
    }
    return best_prof, report
