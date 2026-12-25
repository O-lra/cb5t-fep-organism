"""Comprehensive 8-point non-body self-feedback verification suite for v18."""

from __future__ import annotations
import tempfile
from pathlib import Path
import numpy as np

from world_model_v5 import FEPAgentCoreV5
from llm_modulator_v5 import GroundedLLMModulatorV5


def main():
    td = Path(tempfile.mkdtemp())
    a = FEPAgentCoreV5("A", 10, 10, caution=0.7, db_dir=td)
    b = FEPAgentCoreV5("B", 12, 11, caution=0.4, db_dir=td)

    # 1. 128x128 vision + 64x64 future decode + 5D continuous MPPI
    img128 = np.random.rand(128, 128, 3).astype(np.float32)
    vfe, mu = a.train_visual_step(img128, "safe")
    assert len(mu) == 32, "latent_dim must be 32"
    assert a.last_future_rgb is not None and a.last_future_rgb.shape == (64, 64, 3), "future_rgb must be 64x64"
    assert len(a.continuous_action) == 5, "continuous_action must be 5D"

    # 2. Dynamic causal graph + empirical reversal + 3-step skill
    a.causal_graph.record_transition(1, "青い花", "接近・対話", -6.0, 9.0, 2.0)
    a.causal_graph.record_transition(2, "青い花", "接近・対話", -5.0, 8.0, 1.5)
    rev1 = a.causal_graph.record_transition(3, "青い花", "接近・対話", 18.0, -8.0, -2.5)
    rev2 = a.causal_graph.record_transition(4, "青い花", "接近・対話", 22.0, -10.0, -3.0)
    assert (rev1 or rev2), "empirical causal reversal must be detected"
    a.causal_graph.register_skill("青い花", [0.2] * 15, 0.7)
    a.induce_causal_rules()
    assert any("青い花" in r["rule"] for r in a.causal_rules), "emergent causal rule missing"

    # 3. Cultural transmission A -> B
    tx = a.share_knowledge_with_peer(b, tick=5)
    assert tx and "文化伝達" in tx, "cultural transmission failed"
    assert b.causal_graph.stats()["causal_edges"] >= 1, "peer B did not receive causal edge"
    assert b.causal_graph.stats()["skills"] >= 1, "peer B did not receive 3-step skill"
    assert "B" in a.peer_relationships and "A" in b.peer_relationships

    # 4. Dual SQLite Vector RAG isolation + semantic association
    sem_hits = a.rag.search_semantic("目が疲れた", top_k=3)
    assert any("メガネ" in h or "照明" in h for h in sem_hits), "semantic RAG association failed"
    a.add_episode(6, "human", "赤いマグカップで休憩した")
    b.add_episode(6, "human", "静かな窓辺で休んだ")
    rec_a = a.recall_relevant_episodes("マグカップ", limit=2)
    rec_b = b.recall_relevant_episodes("マグカップ", limit=2)
    assert "マグカップ" in rec_a[0].text and "マグカップ" not in rec_b[0].text

    # 5. Physiology + auto_sleep + DMN
    a.idle_ticks = 10
    dmn = a.default_mode_wander(7)
    assert dmn and "思い出して" in dmn
    a.physiology["sleepiness"] = 86.0
    trig = a.step_physiology(8)
    assert trig == "auto_sleep" and a.physiology["sleepiness"] < 30.0

    # 6. Irreversible life stage + dynamic goals + self-evolving ethics
    a.learned_values.append("毎日挨拶する約束")
    a.total_exp = 20
    a.update_life_stage()
    a.total_exp = 65
    a.update_life_stage()
    a.update_long_term_goals()
    a.evolve_ethics_principles()
    assert a.life_stage == "成熟期" and len(a.crystallized_traits) == 2
    assert any("毎日挨拶する約束" in e for e in a.ethics_principles)

    # 7. Multi-turn chat_history working memory in LLM prompt
    a.chat_history.append({"role": "人間", "text": "さっきの青い花どうだった？"})
    mod = GroundedLLMModulatorV5()
    prompt = mod._build_prompt(a, user_message="続きを教えて")
    assert "さっきの青い花どうだった？" in prompt

    # 8. Persistence (.json + .pt weights)
    mem_path = td / "memory_A.json"
    a.save_memory(mem_path)
    assert mem_path.exists() and mem_path.with_suffix(".pt").exists()
    a2 = FEPAgentCoreV5("A", 10, 10, db_dir=td)
    a2.load_memory(mem_path)
    assert a2.life_stage == "成熟期" and len(a2.chat_history) == 1

    print("ALL_8_CHECKS_PASSED | STAGE:", a2.life_stage, "| TX:", tx, "| ETHICS:", a2.ethics_principles[0])


if __name__ == "__main__":
    main()
