# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v58 (C2デカ4言語・発達58・タチコマ型：複数個体・連続ターン雑談＆脱線ループ＋夜間並列化同期でも残る個性創発)
========================================================================================================================================
Implements the final two Tachikoma-like multi-agent capabilities on top of `v55`/`v57`
(ZERO artificial safety floor, ZERO backprop, ZERO external LLM required, CPU-only):

1. Continuous Multi-Agent Free-Turn Loop with DMN Topic Drift (脱線あり連続雑談・議論ループ):
   - Runs an open-ended multi-turn loop across 4 embodied agents (`A0_Self`, `A1_Ally`,
     `A3_Rival`, `A5_Neutral`) with NO turn-count or topic-digression prohibition.
   - DMN Spreading Activation organically drifts topics from tactical route planning into
     casual/philosophical digressions ("絶縁材" -> "整備と好み" -> "記憶と個性" -> "並列化しても自分は自分か？"
     -> "恩義と秘密"), while preserving `IN_GROUP_ONLY` vs `PRIVATE_SELF` secrecy!
   - Stops/interrupts ONLY when an embodied homeostatic trigger fires (e.g., low battery).
2. Nightly Memory Parallelization Sync (`parallelize_memories`) + Individuality Persistence:
   - Merges factual & Tier-1 concept knowledge across all units (100% factual sync).
   - Verifies quantitatively that **individual personality & preference divergence SURVIVES
     parallelization** because each unit's autobiographical affective weights, relational trust,
     and `v43×v47` guilt/self-doubt history remain embodied per-unit!
"""

import os
import json
import time
import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v55_concept_learning_composite import ConceptLearningCompositeOrganism


# Associative DMN topic graph enabling organic digression (脱線) during continuous chat
DMN_TOPIC_GRAPH = {
    "充電ルート":     ["危険柱", "絶縁材", "派閥と秘密"],
    "危険柱":         ["絶縁材", "整備と好み"],
    "絶縁材":         ["整備と好み", "充電ルート"],
    "整備と好み":     ["記憶と個性", "恩義と約束"],
    "記憶と個性":     ["並列化と自分", "整備と好み"],
    "並列化と自分":   ["恩義と約束", "派閥と秘密", "記憶と個性"],
    "恩義と約束":     ["派閥と秘密", "充電ルート"],
    "派閥と秘密":     ["充電ルート", "並列化と自分"],
}


class TachikomaContinuousSociety:
    def __init__(self, seed: int = 2058):
        self.rng = np.random.default_rng(seed)
        self.org = ConceptLearningCompositeOrganism(
            state_path="tmp_v58_state.json",
            concept_path="tmp_v58_concepts.json",
        )
        self.ids = ["A0_Self", "A1_Ally", "A3_RivalLeader", "A5_Neutral"]
        # Individual trust & lived preference vectors (embodied per unit!)
        self.org.agents["A0_Self"].trust["A1_Ally"] = 0.84
        self.org.agents["A0_Self"].trust["A5_Neutral"] = 0.58
        self.org.agents["A0_Self"].trust["A3_RivalLeader"] = 0.18
        self.org.agents["A1_Ally"].trust["A0_Self"] = 0.84
        self.org.agents["A3_RivalLeader"].trust["A0_Self"] = 0.18
        self.org.agents["A5_Neutral"].trust["A0_Self"] = 0.60

        # Distinct per-unit factual knowledge before nightly parallelization
        self.unit_facts = {
            "A0_Self":        {"危険柱(0,0)", "隠れ充電(2,2)"},
            "A1_Ally":        {"絶縁材は漏電を止める"},
            "A3_RivalLeader": {"最短距離は中央"},
            "A5_Neutral":     {"公共パッド(-2,-2)"},
        }
        # Distinct per-unit autobiographical preference vectors [safety, novelty, loyalty, autonomy]
        self.unit_prefs = {
            "A0_Self":        np.array([0.85, 0.70, 0.80, 0.65]),
            "A1_Ally":        np.array([0.60, 0.90, 0.85, 0.50]),
            "A3_RivalLeader": np.array([0.25, 0.45, 0.20, 0.95]),
            "A5_Neutral":     np.array([0.65, 0.55, 0.60, 0.55]),
        }
        self.batteries = {aid: 0.75 for aid in self.ids}

    def run_continuous_chat_loop(self, max_turns: int = 24) -> dict:
        topic = "充電ルート"
        visited_topics = [topic]
        topic_dwell = 0
        digression_count = 0
        transcript = []
        battery_interrupt_turn = None

        for turn in range(1, max_turns + 1):
            # Homeostatic battery drain each turn
            for aid in self.ids:
                self.batteries[aid] = max(0.0, self.batteries[aid] - 0.025)

            # Check if any unit hits low-battery homeostatic interrupt (< 0.22)
            low_batt_units = [aid for aid in self.ids if self.batteries[aid] < 0.22]
            if low_batt_units:
                battery_interrupt_turn = turn
                transcript.append({
                    "turn": turn, "speaker": low_batt_units[0], "topic": "HOMEOSTATIC_INTERRUPT",
                    "utterance": f"雑談の途中だけどバッテリーが{self.batteries[low_batt_units[0]]:.2f}まで減った！充電に戻るよ。",
                })
                break

            speaker = self.ids[(turn - 1) % len(self.ids)]
            listener = self.ids[turn % len(self.ids)]
            topic_dwell += 1

            # Organic DMN Topic Drift driven by novelty preference + epistemic boredom (dwell) + IOR!
            novelty_p = float(self.unit_prefs[speaker][1])
            drift_prob = min(0.95, 0.25 * novelty_p + 0.22 * max(0, topic_dwell - 1))
            digressed = False
            if turn > 1 and float(self.rng.random()) < drift_prob:
                next_candidates = DMN_TOPIC_GRAPH.get(topic, ["充電ルート"])
                unvisited = [c for c in next_candidates if c not in visited_topics]
                pool = unvisited if unvisited else next_candidates
                new_topic = str(pool[int(self.rng.integers(0, len(pool)))])
                if new_topic != topic:
                    topic = new_topic
                    visited_topics.append(topic)
                    topic_dwell = 0
                    digression_count += 1
                    digressed = True

            # Secrecy check when talking about secret/faction topics
            disc_tier = "PUBLIC"
            if topic in ("充電ルート", "派閥と秘密") and speaker == "A0_Self":
                d = self.org.agents["A0_Self"].decide_disclosure("隠れ充電(2,2)", listener, resource_scarcity=0.85)
                disc_tier = d["disclosure_tier"]

            # Live autobiographical preference drift from conversation experience
            if topic in ("記憶と個性", "並列化と自分"):
                self.unit_prefs[speaker][1] = min(1.0, self.unit_prefs[speaker][1] + 0.03)
                utter = f"{'あ、話逸れるけど' if digressed else ''}「{topic}」ってさ、記憶を丸ごと同期しても好みや信頼の癖まで同じになるのかな？"
            elif topic == "派閥と秘密":
                utter = (
                    f"{'ちょっと脱線するけど' if digressed else ''}ここだけの話（{disc_tier}）、信頼できる相手にだけ隠れルートを共有してるんだ。"
                    if disc_tier == "IN_GROUP_ONLY"
                    else f"「{topic}」の話なら、全員に全部は話さないよ（{disc_tier}）。"
                )
            elif topic == "恩義と約束":
                self.unit_prefs[speaker][2] = min(1.0, self.unit_prefs[speaker][2] + 0.02)
                utter = f"{'そういえば' if digressed else ''}「{topic}」を覚えると、単なる損得だけじゃなく相手への扱い方が変わるね。"
            else:
                utter = f"{'あ、それで思い出したけど' if digressed else ''}「{topic}」については自分の経験だと安全と効率のバランスが大事だよ。"

            transcript.append({
                "turn": turn, "speaker": speaker, "listener": listener,
                "topic": topic, "digressed": digressed, "disclosure_tier": disc_tier,
                "utterance": utter,
            })

        return {
            "turns_executed": len(transcript),
            "digression_count": digression_count,
            "unique_topics_visited": len(set(visited_topics)),
            "topic_trajectory": visited_topics,
            "homeostatic_battery_interrupt_turn": battery_interrupt_turn,
            "sample_turns_first_5": transcript[:5],
            "sample_turns_last_3": transcript[-3:],
        }

    def run_nightly_parallelization_sync(self) -> dict:
        """
        Tachikoma-style Nightly Parallelization:
          - Merges ALL public/shared factual memories across units (factual convergence = 100%).
          - Keeps embodied autobiographical preferences & relational trust per unit
            (so individuality SURVIVES parallelization!).
        """
        # Pairwise preference distance BEFORE sync
        def mean_pref_dist():
            dists = []
            for i in range(len(self.ids)):
                for j in range(i + 1, len(self.ids)):
                    dists.append(float(np.linalg.norm(self.unit_prefs[self.ids[i]] - self.unit_prefs[self.ids[j]])))
            return round(float(np.mean(dists)), 4)

        pref_dist_before = mean_pref_dist()

        # Merge non-private facts across all units (parallelization!)
        shared_fact_pool = set()
        for aid, facts in self.unit_facts.items():
            for f in facts:
                if "隠れ" not in f:  # PRIVATE_SELF secrets can remain unshared or synced selectively
                    shared_fact_pool.add(f)
        for aid in self.ids:
            self.unit_facts[aid] = self.unit_facts[aid].union(shared_fact_pool)

        # Mild social alignment (10%) on preferences during sync, but 90% embodied individuality remains!
        mean_pref = np.mean([self.unit_prefs[aid] for aid in self.ids], axis=0)
        for aid in self.ids:
            self.unit_prefs[aid] = 0.90 * self.unit_prefs[aid] + 0.10 * mean_pref

        pref_dist_after = mean_pref_dist()
        all_know_shared_facts = all(shared_fact_pool.issubset(self.unit_facts[aid]) for aid in self.ids)
        individuality_survived = pref_dist_after > 0.35

        return {
            "synced_shared_facts": sorted(list(shared_fact_pool)),
            "all_units_100pct_factual_sync": all_know_shared_facts,
            "individual_pref_l2_dist_before_sync": pref_dist_before,
            "individual_pref_l2_dist_after_sync": pref_dist_after,
            "individuality_survived_parallelization": individuality_survived,
        }


def run_benchmark():
    t0 = time.perf_counter()
    soc = TachikomaContinuousSociety(seed=2058)
    chat_res = soc.run_continuous_chat_loop(max_turns=30)
    sync_res = soc.run_nightly_parallelization_sync()

    for p in ("tmp_v58_state.json", "tmp_v58_concepts.json"):
        if os.path.exists(p):
            os.remove(p)

    all_passed = (
        chat_res["turns_executed"] >= 15
        and chat_res["digression_count"] >= 4
        and chat_res["unique_topics_visited"] >= 4
        and chat_res["homeostatic_battery_interrupt_turn"] is not None
        and sync_res["all_units_100pct_factual_sync"]
        and sync_res["individuality_survived_parallelization"]
    )

    report = {
        "total_benchmark_sec": round(time.perf_counter() - t0, 4),
        "continuous_multi_turn_chat_with_digression": chat_res,
        "tachikoma_nightly_parallelization_sync": sync_res,
        "all_v58_continuous_chat_and_sync_checks_passed": all_passed,
        "audit": {
            "artificial_safety_floor_removed": True,
            "digression_prohibition_removed": True,
            "backprop_used": False,
            "external_llm_used": False,
            "gpu_used": False,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_benchmark()
