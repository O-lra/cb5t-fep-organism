"""
Cybernetic Big Five Theory × Free Energy Principle & Active Inference Engine (CB5T + FEP-AI, v21):
Operationalizes DeYoung (2015), Safron & DeYoung (2021), and Safron & Sheikhbahaee (2023):
  - Maps internal cybernetic dynamics into Big Five Trait Parameters (N, O, E, A, C)
    and the two higher-order Meta-Traits:
      * Stability  (alpha) = ((1 - N) + A + C) / 3
      * Plasticity (beta)  = (O + E) / 2
  - Outputs live FEP-AI Precision Weights (pi_threat, pi_epistemic, pi_reward, pi_goal)
    that actively govern MPPI Expected Free Energy (EFE) trajectory scoring!
  - Tracks Characteristic Adaptations (ToM relations, multi-step causal rules,
    consolidated memories, promises, learned skills) separately from slower Trait Parameters.
"""

from __future__ import annotations
from typing import Any, Dict
import numpy as np


def compute_cb5t_state(agent: Any) -> Dict[str, Any]:
    """Computes Big Five traits (0..1), Stability/Plasticity meta-traits, and FEP-AI precision weights."""
    caution = float(agent.self_model.get("caution", 0.50))
    sociability = float(agent.self_model.get("sociability", 0.50))
    dw = getattr(agent, "drive_weights", {})
    w_cur = float(dw.get("curiosity", 1.0))
    w_saf = float(dw.get("safety", 1.0))
    w_soc = float(dw.get("social", 1.0))
    w_cre = float(dw.get("creation", 1.0))
    w_aut = float(dw.get("autonomy", 1.0))

    fear = float(agent.emotions.get("fear", 0.0)) / 100.0
    relief = float(agent.emotions.get("relief", 0.0)) / 100.0
    trust = float(agent.emotions.get("trust", 0.25))
    hd = getattr(agent, "higher_drives", {})
    aest = float(hd.get("aesthetics", 44.0)) / 100.0
    crea = float(hd.get("creativity", 40.0)) / 100.0
    auto = float(hd.get("autonomy_drive", 32.0)) / 100.0

    # Aggregate multi-speaker warmth & caution for Agreeableness
    pms = list(getattr(agent, "partner_models", {}).values())
    mean_warmth = float(np.mean([float(p.get("warmth", 0.5)) for p in pms])) if pms else 0.5
    mean_sp_trust = float(np.mean([float(p.get("trust", 0.35)) for p in pms])) if pms else trust

    # Multi-step causal & homeostatic discipline metrics for Conscientiousness
    cg_stats = agent.causal_graph.stats() if hasattr(agent, "causal_graph") else {}
    n_trans = int(cg_stats.get("transitions", 0))
    n_cf = int(cg_stats.get("counterfactuals", 0))
    batt_ok = 1.0 if getattr(agent, "battery_deaths", 0) == 0 else max(0.2, 1.0 - 0.2 * agent.battery_deaths)
    acc_norm = min(1.0, float(agent.self_model.get("accomplishments", 0)) / 6.0)
    plan_norm = min(1.0, (n_trans + n_cf) / 15.0)

    # Big Five Cybernetic Trait Parameters in [0.05, 0.98]
    # N: Neuroticism (threat/uncertainty prediction-error sensitivity)
    N = float(np.clip(0.45 * caution + 0.30 * ((w_saf - 0.4) / 1.8) + 0.25 * fear, 0.05, 0.98))
    # O: Openness / Intellect (epistemic foraging, curiosity, aesthetic/creative plasticity)
    O = float(np.clip(0.42 * ((w_cur - 0.4) / 1.8) + 0.28 * ((w_cre - 0.4) / 1.8) + 0.30 * (0.5 * aest + 0.5 * crea), 0.05, 0.98))
    # E: Extraversion (reward approach, incentive salience, sociability)
    E = float(np.clip(0.45 * sociability + 0.35 * ((w_soc - 0.4) / 1.8) + 0.20 * relief, 0.05, 0.98))
    # A: Agreeableness (interpersonal goal alignment vs ego-autonomy resistance)
    A = float(np.clip(0.40 * mean_warmth + 0.35 * mean_sp_trust + 0.25 * (1.0 - 0.65 * auto - 0.35 * ((w_aut - 0.4) / 1.8)), 0.05, 0.98))
    # C: Conscientiousness (long-term goal/promise protection, multi-step planning, homeostatic discipline)
    C = float(np.clip(0.35 * batt_ok + 0.30 * plan_norm + 0.20 * acc_norm + 0.15 * (1.0 - fear * 0.5), 0.05, 0.98))

    # DeYoung (2015) Higher-Order Cybernetic Meta-Traits
    stability = float(np.clip(((1.0 - N) + A + C) / 3.0, 0.05, 0.98))
    plasticity = float(np.clip((O + E) / 2.0, 0.05, 0.98))

    # Active FEP-AI Precision Weights governing MPPI Expected Free Energy G(tau)
    #   G(tau) = -pi_reward * V(tau) + pi_threat * VFE(tau) - pi_epistemic * I_epi(tau) - pi_goal * Q_ms(tau)
    precisions = {
        "pi_threat": round(0.45 + 1.35 * N, 3),       # High N -> stronger surprise/threat avoidance
        "pi_epistemic": round(0.35 + 1.25 * O, 3),    # High O -> stronger novelty/epistemic foraging
        "pi_reward": round(0.60 + 1.40 * E, 3),       # High E -> stronger positive-valence & social approach
        "pi_social_align": round(0.40 + 1.20 * A, 3), # High A -> stronger cooperative social weighting
        "pi_goal": round(0.40 + 1.30 * C, 3),         # High C -> stronger multi-step causal plan adherence
    }

    traits = {
        "N": round(N, 3),
        "O": round(O, 3),
        "E": round(E, 3),
        "A": round(A, 3),
        "C": round(C, 3),
    }
    meta_traits = {
        "Stability": round(stability, 3),
        "Plasticity": round(plasticity, 3),
    }

    # DeYoung Characteristic Adaptations summary (fast experiential layer distinct from slower traits)
    adaptations = {
        "speakers_modeled": len(pms),
        "multistep_transitions": n_trans,
        "counterfactual_insights": len(getattr(agent, "counterfactual_insights", [])),
        "learned_skills": int(cg_stats.get("skills", 0)),
        "concepts_grounded": len(getattr(agent, "dynamic_concepts", {})),
    }

    return {
        "traits": traits,
        "meta_traits": meta_traits,
        "precisions": precisions,
        "characteristic_adaptations": adaptations,
    }
