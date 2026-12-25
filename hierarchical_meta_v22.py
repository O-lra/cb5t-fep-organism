"""
v22 Two-Layer Hierarchical Meta-Precision Engine (Temperament vs Mood / Rule vs Bond Conflict):
Replaces v21.2's single-layer hard-coded `if battery < 38:` return rule with genuine
2-layer hierarchical FEP precision competition:
  - Lower Layer (Homeostatic Survival): smooth non-linear battery prior preference U_homeo(b)
    weighted by survival precision pi_homeo(N, b) (with steep surge in critical survival zone b < 13%).
  - Upper Layer (Relational Bond & Promises): slow-timescale temperament (devotion, stability_ema,
    plasticity_ema) + speaker-specific ToM (trust, caution, promises) + conversational crisis urgency,
    weighted by relational precision pi_bond(A, C, devotion).
  - Emergent Conflict & Hierarchical Agency:
      F_charge = pi_homeo * U_homeo(b)
      F_stay   = pi_bond  * U_bond(trust, caution, urgency, promises)
    Both competing pulls are injected directly into continuous 5D MPPI scoring so that
    returning to charge OR overriding low battery to stay with a trusted friend in distress
    emerges from the exact same continuous Free Energy optimization.
"""

from __future__ import annotations
from typing import Any, Dict, Optional, Tuple


CRISIS_KEYWORDS = (
    "辛い", "つらい", "助けて", "そばにいて", "一人にしないで", "ひとりにしないで",
    "怖い", "こわい", "不安", "苦しい", "寂しい", "さみしい", "泣き", "落ち込",
    "お願い", "行かないで", "いかないで", "消えないで", "心配",
)

REASSURE_KEYWORDS = (
    "もう大丈夫", "落ち着いた", "ありがとう", "休んで", "充電して", "おやすみ", "平気",
)


def detect_relational_urgency(message: str, tom: Optional[Dict[str, str]] = None) -> float:
    """Estimate conversational crisis/bond urgency in [0.0, 1.0] from message & inferred ToM."""
    msg = (message or "").strip()
    if not msg:
        return 0.0
    if any(k in msg for k in REASSURE_KEYWORDS):
        return 0.05
    hits = sum(1 for k in CRISIS_KEYWORDS if k in msg)
    u = min(1.0, hits * 0.42)
    if tom and tom.get("user_emotion") in ("不安", "悲しみ") and tom.get("user_intent") != "警告":
        u = max(u, 0.55)
    return round(u, 3)


def init_hierarchical_meta_state() -> Dict[str, Any]:
    """Initialize slow-timescale temperament & fast-timescale hierarchical conflict state."""
    return {
        "temperament": {
            "stability_ema": 0.55,
            "plasticity_ema": 0.55,
            "devotion": 0.50,
            "tau_slow": 0.04,
        },
        "relational_urgency": 0.0,
        "urgency_speaker": None,
        "f_charge": 0.0,
        "f_stay": 0.0,
        "pi_homeo": 1.30,
        "pi_bond": 1.40,
        "u_homeo": 0.0,
        "u_bond": 0.0,
        "hier_conflict": 0.0,
        "decision": "stay_normal",
        "override_count": 0,
        "yield_count": 0,
    }


def update_slow_temperament(agent: Any, cb5t_state: Dict[str, Any]) -> Dict[str, float]:
    """Update slow-timescale temperament (tau_slow=0.04) — resists single-shock mood collapse."""
    hm = agent.hierarchical_meta
    temp = hm["temperament"]
    tau = float(temp.get("tau_slow", 0.04))
    mt = cb5t_state["meta_traits"]
    tr = cb5t_state["traits"]

    # Devotion grows slowly from positive trusted relationships & Agreeableness/Conscientiousness
    max_trust = max((float(p.get("trust", 0.35)) for p in agent.partner_models.values()), default=0.35)
    devotion_target = max(0.15, min(0.95, 0.45 * tr["A"] + 0.25 * tr["C"] + 0.30 * max_trust))

    temp["stability_ema"] = round((1.0 - tau) * float(temp["stability_ema"]) + tau * float(mt["Stability"]), 4)
    temp["plasticity_ema"] = round((1.0 - tau) * float(temp["plasticity_ema"]) + tau * float(mt["Plasticity"]), 4)
    temp["devotion"] = round((1.0 - tau) * float(temp["devotion"]) + tau * devotion_target, 4)
    return temp


def evaluate_hierarchical_meta(
    agent: Any,
    cb5t_state: Dict[str, Any],
    speaker_id: Optional[str] = None,
    record_event: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate 2-layer hierarchical precision competition (F_charge vs F_stay) and update
    agent.hierarchical_meta & agent.conflict.
    """
    hm = agent.hierarchical_meta
    temp = update_slow_temperament(agent, cb5t_state)
    tr = cb5t_state["traits"]

    sid = speaker_id or agent.active_speaker
    pm = agent.get_or_create_partner(sid)
    trust = float(pm.get("trust", 0.35))
    caution = float(pm.get("caution_toward", 0.30))
    promises = pm.get("promises", []) or []

    # Fast somatic survival prior preference U_homeo(battery)
    b = max(0.0, min(100.0, float(agent.battery)))
    u_homeo = max(0.0, (50.0 - b) / 50.0) ** 1.35
    if b < 15.0:
        u_homeo += 2.6 * ((15.0 - b) / 15.0)
    pi_homeo = 1.15 + 0.45 * float(tr["N"]) + (1.20 if b < 13.0 else 0.0)
    f_charge = pi_homeo * u_homeo

    # Upper-layer relational bond prior preference U_bond (gated by speaker ToM trust vs caution!)
    urgency = float(hm.get("relational_urgency", 0.0))
    if hm.get("urgency_speaker") and hm.get("urgency_speaker") != sid:
        urgency = 0.0
    trust_gate = max(0.0, trust - caution - 0.15)
    promise_bonus = min(0.25, 0.12 * len(promises))
    u_bond = trust_gate * (0.15 + 1.35 * urgency + promise_bonus)
    pi_bond = 0.85 + 0.55 * float(tr["A"]) + 0.35 * float(tr["C"]) + 0.40 * float(temp["devotion"])
    f_stay = pi_bond * u_bond

    # Emergent hierarchical conflict from competing precision-weighted pulls
    denom = f_charge + f_stay + 1e-6
    balance = (2.0 * min(f_charge, f_stay)) / denom
    intensity = min(1.0, (f_charge + f_stay) / 1.2)
    hier_conflict = round(100.0 * balance * intensity, 1)

    if f_charge >= 0.30:
        if f_stay > f_charge:
            decision = "override_stay_for_bond"
            if record_event:
                hm["override_count"] = int(hm.get("override_count", 0)) + 1
        elif f_stay >= 0.30:
            decision = "yield_to_survival_charge"
            if record_event:
                hm["yield_count"] = int(hm.get("yield_count", 0)) + 1
        else:
            decision = "return_to_charge"
    else:
        decision = "stay_normal"

    hm["f_charge"] = round(f_charge, 3)
    hm["f_stay"] = round(f_stay, 3)
    hm["pi_homeo"] = round(pi_homeo, 3)
    hm["pi_bond"] = round(pi_bond, 3)
    hm["u_homeo"] = round(u_homeo, 3)
    hm["u_bond"] = round(u_bond, 3)
    hm["hier_conflict"] = hier_conflict
    hm["decision"] = decision

    # Blend hierarchical conflict into agent's visible somatic conflict
    agent.conflict = round(max(float(agent.conflict), hier_conflict), 1)
    return hm
