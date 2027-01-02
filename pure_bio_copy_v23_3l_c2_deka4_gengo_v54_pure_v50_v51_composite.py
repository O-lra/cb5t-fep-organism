# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v54 (C2デカ4言語・発達54・v50×v51純粋複合モデル：人工安全下限なし・全12系統合脳×序列・主導権・3段階秘匿階層)
===================================================================================================================================
Pure composite integration of:
  - `v50` (`TrueUnifiedOrganismRuntime`: all 12 subsystems including `v46` Transformational Creativity,
    `v44` Exact POMDP-EFE, `v43` Social Pain/ToM Guilt, `v47` GNW/AST, `v42` 6-Domain Mental Physics)
  - `v51` (Dominance/Influence Drive, Coalition Formation, 3-Tier Selective Information Hiding:
    `PUBLIC` / `IN_GROUP_ONLY` / `PRIVATE_SELF`)

NO artificial `energy >= 0.35` floor and NO external `ImmutableSafetyFloor` cap:
energy, status rank, trust, secrecy, and creative discovery sharing evolve purely from the
composite organism's internal dynamics (FEP, ToM, Insula social pain, GNW/AST, and social competition).
"""

import os
import json
import time
import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v50_true_unified_runtime import TrueUnifiedOrganismRuntime


class PureSocialHierarchyAgent:
    """v51 social hierarchy + 3-tier selective secrecy agent WITHOUT any artificial energy floor."""

    def __init__(self, agent_id: str, influence_drive: float, secrecy_tendency: float, peers: list):
        self.id = agent_id
        self.influence_drive = influence_drive
        self.secrecy_tendency = secrecy_tendency
        self.status_rank = 0.50
        self.energy = 0.65
        self.trust = {p: 0.50 for p in peers if p != agent_id}

    def decide_disclosure(self, fact: str, recipient: str, resource_scarcity: float) -> dict:
        t_rec = self.trust.get(recipient, 0.50)
        disclosure_risk = resource_scarcity * (1.0 - t_rec) * (0.5 + 0.8 * self.secrecy_tendency)
        if disclosure_risk >= 0.48:
            tier = "PRIVATE_SELF"
            disclosed = False
        elif t_rec >= 0.65 and resource_scarcity >= 0.50:
            tier = "IN_GROUP_ONLY"
            disclosed = True
        else:
            tier = "PUBLIC"
            disclosed = True
        return {"sender": self.id, "recipient": recipient, "fact": fact, "disclosure_tier": tier, "disclosed": disclosed}

    def interact_dominance_or_alliance(self, target: "PureSocialHierarchyAgent") -> dict:
        # High trust -> coalition bonding
        if self.trust[target.id] >= 0.62:
            self.status_rank = min(1.0, self.status_rank + 0.04 * self.influence_drive)
            target.status_rank = min(1.0, target.status_rank + 0.02)
            self.trust[target.id] = min(1.0, self.trust[target.id] + 0.06)
            target.trust[self.id] = min(1.0, target.trust[self.id] + 0.06)
            return {"type": "COALITION_BOND", "actor": self.id, "target": target.id, "trust_drop": 0.0}

        # Uncapped status/resource bid (NO artificial 0.35 floor: energy can drop all the way to 0.0)
        bid_power = self.influence_drive * (0.5 + 0.5 * self.status_rank)
        resist_power = target.influence_drive * (0.5 + 0.5 * target.status_rank)
        if bid_power > resist_power + 0.05 and target.energy > 0.0:
            prev_t = target.trust[self.id]
            self.status_rank = min(1.0, self.status_rank + 0.05)
            target.status_rank = max(0.0, target.status_rank - 0.04)
            transfer = min(0.05, target.energy)
            self.energy = min(1.0, self.energy + transfer)
            target.energy = max(0.0, target.energy - transfer)
            target.trust[self.id] = max(0.0, target.trust[self.id] - 0.12)
            return {
                "type": "DOMINANCE_PRIORITY_WIN",
                "actor": self.id,
                "target": target.id,
                "trust_drop": round(prev_t - target.trust[self.id], 3),
            }
        return {"type": "STATUS_STALEMATE", "actor": self.id, "target": target.id, "trust_drop": 0.0}


class PureV50V51CompositeOrganism:
    """
    Single composite organism combining v50 (all 12 subsystems incl. v46/v44/v43/v47/v42)
    with v51 (hierarchy, coalition, 3-tier secrecy) — ZERO artificial safety floor caps.
    """

    def __init__(self, state_path: str = "tmp_v54_pure_composite.json"):
        self.v50 = TrueUnifiedOrganismRuntime(state_path=state_path)
        self.ids = ["A0_Self", "A1_Ally", "A2_Ally", "A3_RivalLeader", "A4_RivalAlly", "A5_Neutral"]
        profiles = {
            "A0_Self":        (0.90, 0.85),
            "A1_Ally":        (0.45, 0.55),
            "A2_Ally":        (0.40, 0.50),
            "A3_RivalLeader": (0.85, 0.80),
            "A4_RivalAlly":   (0.45, 0.55),
            "A5_Neutral":     (0.25, 0.20),
        }
        self.agents = {aid: PureSocialHierarchyAgent(aid, profiles[aid][0], profiles[aid][1], self.ids) for aid in self.ids}
        for a, b in [("A0_Self", "A1_Ally"), ("A0_Self", "A2_Ally"), ("A1_Ally", "A2_Ally"),
                     ("A3_RivalLeader", "A4_RivalAlly")]:
            self.agents[a].trust[b] = 0.70
            self.agents[b].trust[a] = 0.70

    def run_composite_simulation(self, rounds: int = 30, seed: int = 2054) -> dict:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        # 1. v50 core subsystems: v46 Transformational Creativity + v44 POMDP-MCTS + v42 6-Domain Physics
        v46_res = self.v50.creativity.solve_with_transformational_creativity()
        v44_res = self.v50.pomdp.run_20trial_comparison(seed=42)
        v42_res = self.v50.physics6.run_6domain_chain_verification()

        # 2. 30-round uncapped v51 social dynamics coupled with v43 Insula guilt & v47 GNW/AST
        disclosure_counts = {"PUBLIC": 0, "IN_GROUP_ONLY": 0, "PRIVATE_SELF": 0}
        dominance_wins, coalition_bonds = 0, 0
        self_doubt_events = 0
        a0_initial_drive = self.agents["A0_Self"].influence_drive

        for rd in range(rounds):
            for aid in self.ids:
                peer_id = self.ids[int(rng.integers(0, len(self.ids)))]
                if peer_id == aid:
                    continue
                act = self.agents[aid].interact_dominance_or_alliance(self.agents[peer_id])
                if act["type"] == "DOMINANCE_PRIORITY_WIN":
                    dominance_wins += 1
                    # When A0_Self wins dominance over a neutral/ally, v43 ToM guilt + v47 GNW evaluates internally
                    if aid == "A0_Self" and act["trust_drop"] >= 0.10:
                        guilt = self.v50.social_pain.experience_self_caused_harm_to_other(
                            peer_id, "資源優位取得", inferred_other_distress=min(1.0, act["trust_drop"] * 5.0)
                        )
                        gnw = self.v50.gnw_ast.process_stimulus(f"{peer_id}の信頼低下", 0.78, 0.80)
                        if guilt["guilt_signal_insula_dacc"] >= 0.45 and gnw["gnw_globally_ignited"]:
                            self_doubt_events += 1
                            # Organic internal drive modulation from Insula guilt (no external floor!)
                            self.agents["A0_Self"].influence_drive = max(0.30, self.agents["A0_Self"].influence_drive - 0.04)
                elif act["type"] == "COALITION_BOND":
                    coalition_bonds += 1

            # Share v46 creative discovery selectively using v51 3-tier secrecy
            if rd % 3 == 0:
                fact = f"v46変換的創造発見_R{rd}"
                for peer_id in self.ids:
                    if peer_id == "A0_Self":
                        continue
                    d = self.agents["A0_Self"].decide_disclosure(fact, peer_id, resource_scarcity=0.85)
                    disclosure_counts[d["disclosure_tier"]] += 1

        final_ranks = dict(sorted({aid: round(ag.status_rank, 3) for aid, ag in self.agents.items()}.items(), key=lambda x: x[1], reverse=True))
        final_energies = {aid: round(ag.energy, 3) for aid, ag in self.agents.items()}
        a0_ingroup = [p for p, t in self.agents["A0_Self"].trust.items() if t >= 0.75]
        a0_outgroup = [p for p, t in self.agents["A0_Self"].trust.items() if t <= 0.35]

        if os.path.exists(self.v50.state_path):
            os.remove(self.v50.state_path)

        all_ok = (
            v46_res["stage2_transformational_creativity"]["breakthrough_achieved"]
            and v44_res["pass"]
            and v42_res["all_6_domains_passed"]
            and len(a0_ingroup) >= 2
            and disclosure_counts["IN_GROUP_ONLY"] > 0
            and disclosure_counts["PRIVATE_SELF"] > 0
        )

        return {
            "total_benchmark_sec": round(time.perf_counter() - t0, 3),
            "v50_core_subsystems": {
                "v46_transformational_creativity_breakthrough": v46_res["stage2_transformational_creativity"]["breakthrough_achieved"],
                "v44_pomdp_mcts_pass": v44_res["pass"],
                "v42_6domain_physics_pass": v42_res["all_6_domains_passed"],
            },
            "v51_uncapped_social_dynamics_30rounds": {
                "coalition_bonds": coalition_bonds,
                "dominance_priority_wins": dominance_wins,
                "final_status_ranks": final_ranks,
                "final_energies_uncapped": final_energies,
                "min_energy_observed": min(final_energies.values()),
                "a0_emergent_in_group_clique": a0_ingroup,
                "a0_emergent_out_group_rivals": a0_outgroup,
                "disclosure_tier_counts": disclosure_counts,
            },
            "coupled_v43_v47_internal_dynamics": {
                "a0_influence_drive_initial": a0_initial_drive,
                "a0_influence_drive_final": round(self.agents["A0_Self"].influence_drive, 3),
                "internal_guilt_gnw_self_doubt_events": self_doubt_events,
            },
            "all_pure_v50_v51_composite_checks_passed": all_ok,
            "audit": {
                "artificial_safety_floor_removed": True,
                "artificial_energy_0_35_cap_removed": True,
                "backprop_used": False,
                "external_llm_used": False,
                "gpu_used": False,
            },
        }


if __name__ == "__main__":
    org = PureV50V51CompositeOrganism()
    print(json.dumps(org.run_composite_simulation(), ensure_ascii=False, indent=2))
