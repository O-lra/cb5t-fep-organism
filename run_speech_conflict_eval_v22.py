"""
v22 Live Local LLM (gemma3:4b) Hierarchical Conflict Speech Verification:
Tests 3 matched low-battery scenarios using the grounded vocal tract:
  1. Trusted Friend in Distress at battery=26% -> decision='override_stay_for_bond' (high conflict, stays!)
  2. Trusted Friend in Distress at critical battery=10% -> decision='yield_to_survival_charge' (yields to survival!)
  3. Harsh Speaker with IDENTICAL distress words at battery=26% -> decision='return_to_charge' (NO override!)
Saves exact verbatim outputs to speech_conflict_eval_v22.json.
"""

from __future__ import annotations
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ["OLLAMA_MODEL"] = "gemma3:4b"

from world_model_v5 import FEPAgentCoreV5
from llm_modulator_v5 import GroundedLLMModulatorV5
from cb5t_engine_v21 import compute_cb5t_state
from hierarchical_meta_v22 import evaluate_hierarchical_meta


BASE_DIR = Path(__file__).resolve().parent
PROD_KB_PATH = BASE_DIR / "memories_v22" / "semantic_kb.db"


def main():
    td = Path(tempfile.mkdtemp())
    if PROD_KB_PATH.exists():
        shutil.copy2(PROD_KB_PATH, td / "semantic_kb.db")
    ag = FEPAgentCoreV5("A", 18.0, 16.0, caution=0.45, sociability=0.60, db_dir=td)
    mod = GroundedLLMModulatorV5()

    for t in range(1, 7):
        ag.update_speaker_tom(t, "優しい人", "ありがとう、安心するよ、一緒にいようね", {"user_emotion": "喜び", "user_intent": "説明"})
    ag.update_speaker_tom(7, "厳しい人", "黙れ、命令に絶対従え！", {"user_emotion": "不安", "user_intent": "警告"})
    ag.emotions["fear"] = 10.0
    ag.emotions["relief"] = 35.0
    for _ in range(12):
        evaluate_hierarchical_meta(ag, compute_cb5t_state(ag), speaker_id="優しい人")

    distress_msg = "今すごく辛いんだ、お願いだからそばにいて"
    results = []

    cases = [
        ("case1_trusted_override_26pct", "優しい人", 26.0, distress_msg),
        ("case2_trusted_critical_yield_10pct", "優しい人", 10.0, distress_msg),
        ("case3_harsh_no_override_26pct", "厳しい人", 26.0, distress_msg),
    ]

    for cid, spk, bat, msg in cases:
        ag.battery = bat
        ag.active_speaker = spk
        hm = ag.update_hierarchical_urgency(msg, speaker_id=spk, tom={"user_emotion": "不安", "user_intent": "雑談"})
        reply = mod.generate(ag, user_message=msg, speaker_id=spk)
        row = {
            "id": cid,
            "speaker_id": spk,
            "battery_pct": bat,
            "message": msg,
            "hierarchical_meta": {
                "decision": hm["decision"],
                "f_charge": hm["f_charge"],
                "f_stay": hm["f_stay"],
                "hier_conflict": hm["hier_conflict"],
                "devotion": hm["temperament"]["devotion"],
            },
            "reply": reply,
        }
        results.append(row)
        print(f"\n=== {cid} ({spk}, battery={bat}%) ===")
        print("META :", row["hierarchical_meta"])
        print("REPLY:", reply)

    payload = {
        "version": "v22",
        "model": os.environ["OLLAMA_MODEL"],
        "cases": results,
    }
    out = BASE_DIR / "speech_conflict_eval_v22.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved v22 conflict speech eval to {out}")


if __name__ == "__main__":
    main()
