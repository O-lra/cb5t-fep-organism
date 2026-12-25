"""Verify all 5 real component upgrades in v19."""

from __future__ import annotations
import os
import tempfile
from pathlib import Path
import numpy as np

os.environ["OLLAMA_MODEL"] = "gemma3:4b"

from world_model_v5 import FEPAgentCoreV5
from llm_modulator_v5 import GroundedLLMModulatorV5


def main():
    td = Path(tempfile.mkdtemp())
    a = FEPAgentCoreV5("A", 10, 10, caution=0.65, db_dir=td)
    b = FEPAgentCoreV5("B", 12, 11, caution=0.40, db_dir=td)

    # 1. Real neural multilingual embedding RAG + 130+ expanded KB
    stats = a.rag.stats()
    assert stats["semantic_count"] >= 120, f"KB too small: {stats}"
    assert "paraphrase-multilingual" in stats["embed_backend"], f"Not using Ollama neural embed: {stats}"
    hits_weather = a.rag.search_semantic("雨が降って濡れそうなときに使うもの", top_k=3)
    hits_sleep = a.rag.search_semantic("夜遅くてすごく眠たい", top_k=3)
    assert any("傘" in h or "雨" in h for h in hits_weather), f"Semantic weather miss: {hits_weather}"
    assert any("睡眠" in h or "布団" in h or "ベッド" in h or "夜" in h for h in hits_sleep), f"Semantic sleep miss: {hits_sleep}"

    # 2. Real pretrained ImageNet MobileNetV3-Small fused visual cortex
    img128 = np.random.rand(128, 128, 3).astype(np.float32)
    vfe, mu = a.train_visual_step(img128, "safe")
    assert "mobilenet_v3_small" in a.vae.vision_backend, f"Pretrained vision failed: {a.vae.vision_backend}"

    # 3. Embodied audio tone sensing
    t1 = a.process_audio_tone(1, {"volume": 0.18, "pitch": 0.35, "roughness": 0.08})
    t2 = a.process_audio_tone(2, {"volume": 0.65, "pitch": 0.80, "roughness": 0.50})
    assert "穏やか" in t1 and "緊張" in t2 and a.emotions["fear"] > 5.0

    # 4. Real Ollama deep peer dialogue & self-authored narrative
    mod = GroundedLLMModulatorV5()
    dlg = mod.generate_deep_peer_dialogue(a, b, "雨と傘")
    nar = mod.reflect_narrative_and_ethics(a)
    assert dlg and len(dlg) >= 8, f"Ollama peer dialogue failed: {dlg}"
    assert nar and len(nar) >= 8, f"Ollama narrative failed: {nar}"

    print("V19_ALL_5_UPGRADES_OK")
    print("EMBED:", stats["embed_backend"], "| KB:", stats["semantic_count"])
    print("SEM_QUERY(雨で濡れそう):", hits_weather[0])
    print("VISION:", a.vae.vision_backend)
    print("AUDIO:", t1, "->", t2)
    print("OLLAMA_PEER:", dlg)
    print("OLLAMA_NARRATIVE:", nar)


if __name__ == "__main__":
    main()
