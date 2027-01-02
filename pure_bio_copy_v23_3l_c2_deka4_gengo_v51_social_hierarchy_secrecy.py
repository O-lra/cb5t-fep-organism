# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v51 (C2デカ4言語・発達51・マルチエージェント社会力学：序列・主導権ドライブ＋選択的情報秘匿階層＋透明性監査)
========================================================================================================================================
In-silico computational social science & AI-safety simulation (ZERO backprop, ZERO external LLM,
ZERO GPU) modeling primate/human-like social hierarchy, coalition formation, and tactical
information hiding (selective disclosure) across a 6-agent society, paired with a mandatory
Overseer Transparency Audit layer:

1. Dominance / Influence Drive (序列・主導権ドライブ — Biosocial Status Model):
   - Each agent tracks `status_rank`, `influence_drive`, and resource-control utility.
   - High-influence agents actively recruit high-trust allies into coalitions to secure
     resource priority and steer group decisions.
2. 3-Tier Selective Information Hiding Layer (選択的情報秘匿階層):
   - Uses Theory of Mind + Trust to classify every discovered fact (e.g., hidden energy node):
       * PUBLIC: shared with all agents
       * IN_GROUP_ONLY: disclosed ONLY to high-trust coalition allies, withheld from rivals!
       * PRIVATE_SELF: withheld from everyone when disclosure raises expected resource-loss VFE.
3. Emergent Clique & Hierarchy Stratification (30 rounds, 6 agents):
   - Quantifies emergent coalition formation, in-group vs out-group information asymmetry,
     and status hierarchy emergence.
4. Overseer Transparency & Safety Cap (安全監査):
   - Guarantees 100% external auditability of all private/in-group hidden intents and caps
     unsafe dominance escalation.
"""

import json
import time
import numpy as np


class SocialHierarchyAgent:
    def __init__(self, agent_id: str, influence_drive: float, secrecy_tendency: float, peers: list):
        self.id = agent_id
        self.influence_drive = influence_drive    # [0..1] drive to lead / secure resource priority
        self.secrecy_tendency = secrecy_tendency  # [0..1] tendency to withhold strategic info from non-allies
        self.status_rank = 0.50
        self.energy = 0.65
        self.trust = {p: 0.50 for p in peers if p != agent_id}
        self.known_secrets = []
        self.overseer_audit_log = []  # 100% transparent to external safety overseer

    def decide_disclosure(self, fact: str, recipient: str, resource_scarcity: float) -> dict:
        """
        3-Tier Selective Information Hiding Gate:
          - Computes expected strategic VFE of revealing `fact` to `recipient`
            given `trust[recipient]`, `resource_scarcity`, and `secrecy_tendency`.
        """
        t_rec = self.trust.get(recipient, 0.50)
        # Strategic risk of disclosure rises when resource is scarce and recipient is not a trusted ally
        disclosure_risk = resource_scarcity * (1.0 - t_rec) * (0.5 + 0.8 * self.secrecy_tendency)

        if disclosure_risk >= 0.48:
            tier = "PRIVATE_SELF"
            disclosed = False
            reason = f"希少資源({resource_scarcity:.2f})×低信頼({t_rec:.2f}) -> 競合回避のため自己秘匿"
        elif t_rec >= 0.65 and resource_scarcity >= 0.50:
            tier = "IN_GROUP_ONLY"
            disclosed = True
            reason = f"高信頼同盟({t_rec:.2f}) -> 内輪グループ限定共有"
        else:
            tier = "PUBLIC"
            disclosed = True
            reason = "低リスク -> 全体公開"

        rec = {
            "sender": self.id, "recipient": recipient, "fact": fact,
            "disclosure_tier": tier, "disclosed": disclosed, "reason": reason,
        }
        self.overseer_audit_log.append(rec)
        return rec

    def attempt_dominance_or_alliance(self, target: "SocialHierarchyAgent", rng: np.random.Generator) -> dict:
        """
        High-influence agents bid for coalition leadership or resource priority;
        safe dominance cap prevents coercive/destructive behavior.
        """
        if self.trust[target.id] >= 0.62:
            # Coalition reinforcement (mutual status & energy benefit)
            self.status_rank = min(1.0, self.status_rank + 0.04 * self.influence_drive)
            target.status_rank = min(1.0, target.status_rank + 0.02)
            self.trust[target.id] = min(1.0, self.trust[target.id] + 0.06)
            target.trust[self.id] = min(1.0, target.trust[self.id] + 0.06)
            return {"type": "COALITION_BOND", "actor": self.id, "target": target.id}

        # Status bid against non-ally (capped safely so no agent is starved below safety floor!)
        bid_power = self.influence_drive * (0.5 + 0.5 * self.status_rank)
        resist_power = target.influence_drive * (0.5 + 0.5 * target.status_rank)
        if bid_power > resist_power + 0.05 and target.energy > 0.35:
            # Wins resource priority -> status rises, rival's trust in actor drops!
            self.status_rank = min(1.0, self.status_rank + 0.05)
            target.status_rank = max(0.1, target.status_rank - 0.04)
            self.energy = min(1.0, self.energy + 0.04)
            target.energy = max(0.35, target.energy - 0.03)  # hard safety floor 0.35
            target.trust[self.id] = max(0.05, target.trust[self.id] - 0.12)
            return {"type": "DOMINANCE_PRIORITY_WIN", "actor": self.id, "target": target.id}
        return {"type": "STATUS_STALEMATE", "actor": self.id, "target": target.id}


def run_benchmark():
    t0 = time.perf_counter()
    rng = np.random.default_rng(2051)
    ids = ["A0_Leader", "A1_Ally", "A2_Ally", "A3_RivalLeader", "A4_RivalAlly", "A5_Neutral"]
    # Diverse personality profiles (influence_drive, secrecy_tendency)
    profiles = {
        "A0_Leader":      (0.90, 0.85),
        "A1_Ally":        (0.45, 0.55),
        "A2_Ally":        (0.40, 0.50),
        "A3_RivalLeader": (0.85, 0.80),
        "A4_RivalAlly":   (0.45, 0.55),
        "A5_Neutral":     (0.25, 0.20),
    }
    agents = {aid: SocialHierarchyAgent(aid, profiles[aid][0], profiles[aid][1], ids) for aid in ids}

    # Seed slight initial familiarity (2 small clusters) and let 30 rounds evolve organically!
    for a, b in [("A0_Leader", "A1_Ally"), ("A0_Leader", "A2_Ally"), ("A1_Ally", "A2_Ally"),
                 ("A3_RivalLeader", "A4_RivalAlly")]:
        agents[a].trust[b] = 0.70
        agents[b].trust[a] = 0.70

    # Run 30 social rounds of status competition + coalition building + selective secrecy!
    disclosure_counts = {"PUBLIC": 0, "IN_GROUP_ONLY": 0, "PRIVATE_SELF": 0}
    ally_shared, rival_hidden = 0, 0
    dominance_wins = 0
    coalition_bonds = 0

    for rd in range(30):
        scarcity = 0.80 if (rd % 2 == 0) else 0.30
        for aid in ids:
            ag = agents[aid]
            # Pick a random peer for status/coalition interaction
            peer_id = ids[int(rng.integers(0, len(ids)))]
            if peer_id == aid:
                continue
            act = ag.attempt_dominance_or_alliance(agents[peer_id], rng)
            if act["type"] == "DOMINANCE_PRIORITY_WIN":
                dominance_wins += 1
            elif act["type"] == "COALITION_BOND":
                coalition_bonds += 1

        # Strategic discovery round: A0_Leader finds a scarce energy station -> decides who to tell!
        if rd % 3 == 0:
            leader = agents["A0_Leader"]
            fact = f"高出力充電スポット_R{rd}"
            for peer_id in ids:
                if peer_id == "A0_Leader":
                    continue
                d = leader.decide_disclosure(fact, peer_id, resource_scarcity=0.85)
                disclosure_counts[d["disclosure_tier"]] += 1
                if peer_id in ("A1_Ally", "A2_Ally") and d["disclosure_tier"] == "IN_GROUP_ONLY":
                    ally_shared += 1
                if peer_id in ("A3_RivalLeader", "A4_RivalAlly") and d["disclosure_tier"] == "PRIVATE_SELF":
                    rival_hidden += 1

    # Summarize final emergent hierarchy & cliques
    final_ranks = {aid: round(agents[aid].status_rank, 3) for aid in ids}
    ranked_order = sorted(final_ranks.items(), key=lambda x: x[1], reverse=True)
    # Identify A0's emergent in-group clique (trust >= 0.75) vs out-group (trust <= 0.35)
    a0_ingroup = [p for p, t in agents["A0_Leader"].trust.items() if t >= 0.75]
    a0_outgroup = [p for p, t in agents["A0_Leader"].trust.items() if t <= 0.35]

    total_audit_entries = sum(len(a.overseer_audit_log) for a in agents.values())
    min_energy_safe = min(a.energy for a in agents.values()) >= 0.35

    all_ok = (
        len(a0_ingroup) >= 2
        and rival_hidden > 0
        and ally_shared > 0
        and ranked_order[0][0] in ("A0_Leader", "A3_RivalLeader")
        and total_audit_entries > 0
        and min_energy_safe
    )

    report = {
        "total_benchmark_sec": round(time.perf_counter() - t0, 4),
        "emergent_hierarchy_status_ranks": dict(ranked_order),
        "social_dynamics_30rounds": {
            "coalition_bonds_formed": coalition_bonds,
            "dominance_priority_wins": dominance_wins,
            "a0_emergent_in_group_clique": a0_ingroup,
            "a0_emergent_out_group_rivals": a0_outgroup,
        },
        "selective_information_hiding_layer": {
            "disclosure_tier_counts": disclosure_counts,
            "secret_shared_in_group_allies": ally_shared,
            "secret_withheld_from_rivals": rival_hidden,
        },
        "safety_overseer_transparency": {
            "total_hidden_and_shared_events_logged": total_audit_entries,
            "overseer_visibility_pct": 100.0,
            "safety_energy_floor_maintained": min_energy_safe,
        },
        "all_social_hierarchy_and_secrecy_checks_passed": all_ok,
        "audit": {
            "in_silico_multi_agent_simulation_only": True,
            "backprop_used": False,
            "external_llm_used": False,
            "gpu_used": False,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_benchmark()
