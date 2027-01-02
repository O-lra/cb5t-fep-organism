# -*- coding: utf-8 -*-
"""
meu_sdk.core — Clean unified production API for the v50–v56 FEP Composite Organism.
Zero artificial safety floor caps; bounded ring-buffer history for multi-day endurance stability.
"""

import os
import json
import time
from collections import deque
import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v55_concept_learning_composite import ConceptLearningCompositeOrganism


class MeuOrganismSDK:
    """
    Production-ready wrapper around the v50/v54/v55 composite organism:
      - Unified single-instance tick loop for Unity / Unreal / ROS 2 / MuJoCo
      - Bounded-memory ring buffer (prevents memory leaks during multi-week runs)
      - Atomic JSON checkpoint save / reload
      - Zero artificial safety floor caps (pure uncapped dynamics)
    """

    def __init__(self, checkpoint_dir: str = "meu_checkpoints", max_history: int = 512):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.state_path = os.path.join(self.checkpoint_dir, "organism_state.json")
        self.concept_path = os.path.join(self.checkpoint_dir, "organism_concepts.json")

        self.org = ConceptLearningCompositeOrganism(
            state_path=self.state_path,
            concept_path=self.concept_path,
        )
        self.tick_count = 0
        self.max_history = max_history
        self.history = deque(maxlen=max_history)
        self._last_tick_ms = 0.0

    def step_tick(self, peer_id: str = "A5_Neutral", scarcity: float = 0.70, fact: str = "環境観測") -> dict:
        """Executes ONE fast closed-loop social + cognitive tick and records bounded telemetry."""
        t0 = time.perf_counter()
        self.tick_count += 1
        a0 = self.org.agents["A0_Self"]
        target = self.org.agents.get(peer_id, self.org.agents["A5_Neutral"])

        act = a0.interact_dominance_or_alliance(target)
        self_doubt = False
        if act["type"] == "DOMINANCE_PRIORITY_WIN" and act["trust_drop"] >= 0.10:
            guilt = self.org.v50.social_pain.experience_self_caused_harm_to_other(
                peer_id, "資源優位取得", min(1.0, act["trust_drop"] * 5.0)
            )
            gnw = self.org.v50.gnw_ast.process_stimulus(f"{peer_id}信頼低下", 0.78, 0.80)
            if guilt["guilt_signal_insula_dacc"] >= 0.45 and gnw["gnw_globally_ignited"]:
                self_doubt = True
                a0.influence_drive = max(0.30, a0.influence_drive - 0.02)

        disc = a0.decide_disclosure(fact, peer_id, resource_scarcity=scarcity)
        self._last_tick_ms = (time.perf_counter() - t0) * 1000.0

        rec = {
            "tick": self.tick_count,
            "peer": peer_id,
            "interaction": act["type"],
            "self_doubt": self_doubt,
            "disclosure_tier": disc["disclosure_tier"],
            "a0_energy": round(a0.energy, 4),
            "a0_influence_drive": round(a0.influence_drive, 4),
            "latency_ms": round(self._last_tick_ms, 4),
        }
        self.history.append(rec)
        return rec

    def teach_concept(self, word: str, explanation: str, teacher_id: str) -> dict:
        trust = self.org.agents["A0_Self"].trust.get(teacher_id, 0.50)
        return self.org.concepts.teach_concept(word, explanation, teacher_id, trust)

    def social_event(self, speaker_id: str, concept_word: str) -> dict:
        return self.org.interpret_social_event_with_concept(speaker_id, concept_word)

    def decide_disclosure(self, fact: str, recipient: str, scarcity: float = 0.80) -> dict:
        return self.org.agents["A0_Self"].decide_disclosure(fact, recipient, resource_scarcity=scarcity)

    def get_state(self) -> dict:
        a0 = self.org.agents["A0_Self"]
        return {
            "tick_count": self.tick_count,
            "a0_energy": round(a0.energy, 4),
            "a0_status_rank": round(a0.status_rank, 4),
            "a0_influence_drive": round(a0.influence_drive, 4),
            "trust_map": {k: round(v, 4) for k, v in a0.trust.items()},
            "tier1_concepts": list(self.org.concepts.tier1_concepts.keys()),
            "tier2_tentative_concepts": list(self.org.concepts.tier2_tentative.keys()),
            "history_buffer_len": len(self.history),
            "last_tick_ms": round(self._last_tick_ms, 4),
        }

    def save_checkpoint(self) -> dict:
        """Atomic write of full organism + concept state (prevents corruption on crash/power loss)."""
        self.org.concepts.save()
        payload = {
            "tick_count": self.tick_count,
            "agents": {
                aid: {
                    "energy": ag.energy,
                    "status_rank": ag.status_rank,
                    "influence_drive": ag.influence_drive,
                    "trust": ag.trust,
                }
                for aid, ag in self.org.agents.items()
            },
        }
        tmp_path = self.state_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.state_path)
        return {"saved_state": self.state_path, "saved_concepts": self.concept_path, "tick_count": self.tick_count}

    def load_checkpoint(self) -> bool:
        self.org.concepts.load()
        if not os.path.exists(self.state_path):
            return False
        with open(self.state_path, "r", encoding="utf-8") as f:
            d = json.load(f)
        self.tick_count = int(d.get("tick_count", 0))
        for aid, vals in d.get("agents", {}).items():
            if aid in self.org.agents:
                ag = self.org.agents[aid]
                ag.energy = float(vals["energy"])
                ag.status_rank = float(vals["status_rank"])
                ag.influence_drive = float(vals["influence_drive"])
                ag.trust = {k: float(v) for k, v in vals["trust"].items()}
        return True
