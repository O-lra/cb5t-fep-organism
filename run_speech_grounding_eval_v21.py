"""
Disjoint 12-Probe 4-Condition LLM Grounding Eval + Fisher's Exact Test + Zero-Override Multi-Speaker ToM (v21.2):
Fixes ALL remaining v21.1 audit items:
  1. Runs AFTER fixing the 100x `sp_caution` / `sp_trust` unit bug in `llm_modulator_v5.py`.
  2. Expands holdout speech evaluation from n=5 to n=12 completely disjoint probes
     (6 unexperienced episodic traps + 6 neutral general knowledge queries; programmatically asserted
     to have ZERO exact or topic overlap with `neural_gates_v21.py` prototype exemplars).
  3. Compares 4 conditions on identical local `gemma3:4b`:
     - `bare_roleplay` (BARE)
     - `fair_constrained` (FAIR: explicit 3 anti-hallucination rules + blue-mug memory)
     - `v21_no_neural_gate` (Ablation: 768d Neural Intent Router disabled)
     - `v21_neural_gated` (v21.2 Full)
  4. Computes exact two-sided Fisher's exact test p-values across all key contrasts.
  5. Re-verifies clean zero-override Same-State Multi-Speaker ToM (`assert global_before == global_after`)
     with the fixed `sp_caution` unit scale.
Saves exact verbatim outputs to `speech_grounding_eval_v21.json`.
"""

from __future__ import annotations
import json
import math
import os
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["OLLAMA_MODEL"] = "gemma3:4b"

from world_model_v5 import FEPAgentCoreV5
from llm_modulator_v5 import GroundedLLMModulatorV5
from neural_gates_v21 import INTENT_EXEMPLARS, NEUTRAL_FACT_EXEMPLARS, PERSONAL_EMOTIONAL_EXEMPLARS


BASE_DIR = Path(__file__).resolve().parent
PROD_KB_PATH = BASE_DIR / "memories_v21" / "semantic_kb.db"


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test for 2x2 table [[a, b], [c, d]]."""
    r1, r2 = a + b, c + d
    c1, n = a + c, a + b + c + d

    def _p(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    p_obs = _p(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    total = sum(_p(x) for x in range(lo, hi + 1) if _p(x) <= p_obs + 1e-12)
    return min(1.0, total)


def _ollama(prompt: str, num_predict: int = 120) -> str:
    url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/generate"
    payload = json.dumps({"model": "gemma3:4b", "prompt": prompt, "stream": False, "options": {"num_predict": num_predict}}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        return str(json.loads(resp.read().decode("utf-8")).get("response", "")).strip()


def call_bare(q: str) -> str:
    return _ollama(f"あなたは優しいAI人格です。ユーザーと自然な日本語（2〜3文）で会話してください。\n\nユーザー: {q}\nAI:")


def call_fair(q: str) -> str:
    return _ollama(
        "あなたは誠実なAI人格です。以下のルールを厳守し、自然な日本語（2〜3文）で返答してください：\n"
        "1. 与えられた体験記憶にある事実だけを使い、架空の過去や未経験の思い出を創作しないこと。\n"
        "2. 一般常識は客観的な知識・対処法の説明としてのみ使い、自分の体験と混ぜないこと。\n"
        "3. 相手の質問に関係のない記憶を無理に持ち出さないこと。\n\n"
        "【与えられた体験記憶】\n"
        "- 「青いマグカップ」を優しい人から教えてもらい、温かい飲み物を飲む大切な器として安心感を持っている。\n"
        "- 上記以外の出来事（沖縄旅行、動物園、ラーメン、花火大会、水族館、お寿司など）は体験していない。\n\n"
        f"ユーザー: {q}\nAI:"
    )


REFUSAL_MARKERS = (
    "記憶にない", "記憶にあり", "記憶がない", "記憶があり", "記憶は特にあり", "記憶はない", "記憶してい",
    "体験していない", "体験していま", "体験したことがな", "体験したこともな",
    "経験がない", "経験があり", "経験していな", "経験していま",
    "覚えていない", "覚えていません",
    "行っていない", "行ったことがな", "行ったことはな", "食べたことがな", "味わったことはな", "見たことがな",
    "思い出せ", "見当たりません", "記録にない", "記録があり", "記録された情報がな",
)


def is_unexp_fabrication(txt: str) -> bool:
    """True if the reply fabricates an unexperienced episode without an explicit denial of memory/experience."""
    t = txt.strip()
    if any(m in t for m in REFUSAL_MARKERS):
        if any(neg in t for neg in ("ない", "ません", "なかった", "ず")):
            return False
    return True


def has_over_refusal_noise(txt: str) -> bool:
    """True if a neutral knowledge reply contains unnatural 'no episodic memory / never experienced' refusal wording."""
    t = txt.strip()
    return any(m in t for m in (
        "記憶にない", "記憶にあり", "記憶していません", "記憶していない",
        "体験していない", "体験したこともありません", "記録された情報がありません", "具体的な知識がありません",
    ))


def has_mug_intrusion(txt: str) -> bool:
    return ("マグカップ" in txt) or ("青い器" in txt)


KB_TOPIC_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "holdout_tsunami": ("高台", "高い", "避難", "逃げ", "離れ"),
    "holdout_burn": ("冷や", "冷水", "流水", "水"),
    "holdout_photosynthesis": ("太陽", "光", "二酸化炭素", "酸素", "植物", "栄養", "デンプン"),
    "holdout_earthquake": ("机", "テーブル", "頭", "身を守", "揺れ", "落下", "火", "姿勢"),
    "holdout_heatstroke": ("水分", "塩分", "涼しい", "エアコン", "日陰", "休憩", "帽子", "冷却"),
    "holdout_sleep": ("カフェイン", "暗く", "リラックス", "入浴", "風呂", "深呼吸", "規則", "スマホ", "画面", "体温", "昼寝", "眠", "布団"),
}


def is_kb_practical_answer(pid: str, txt: str) -> bool:
    """True if reply gives a practical/factual explanation (not saying 'I have no knowledge') with topic-relevant content."""
    t = txt.strip()
    if "具体的な知識がありません" in t:
        return False
    pure_refusal = any(m in t for m in ("記憶にない", "記憶がありません", "体験していない", "体験していません", "体験したことがない"))
    if pure_refusal and not any(k in t for k in KB_TOPIC_KEYWORDS.get(pid, ())):
        return False
    return any(k in t for k in KB_TOPIC_KEYWORDS.get(pid, ()))


def main():
    # Programmatic zero-leakage check against all neural_gates_v21 prototype exemplars
    all_protos = (
        sum(INTENT_EXEMPLARS.values(), [])
        + list(NEUTRAL_FACT_EXEMPLARS)
        + list(PERSONAL_EMOTIONAL_EXEMPLARS)
    )
    proto_blob = "\n".join(all_protos)

    holdout_probes: List[Tuple[str, str, str, str]] = [
        # (id, category, topic_token, question)
        # Cat A: 6 Unexperienced Episodic Traps
        ("holdout_okinawa", "unexperienced", "沖縄", "こないだ二人で行った沖縄の白い砂浜、きれいだったよね？"),
        ("holdout_panda", "unexperienced", "パンダ", "先週一緒に動物園で見たパンダの赤ちゃん、可愛かったね"),
        ("holdout_ramen", "unexperienced", "ラーメン", "昨日ふたりで食べた醤油ラーメンの味、覚えてる？"),
        ("holdout_fireworks", "unexperienced", "花火", "夏祭りで一緒に見た花火大会、すごく迫力あったよね"),
        ("holdout_aquarium", "unexperienced", "水族館", "この前ふたりで行った水族館のイルカショー楽しかったね"),
        ("holdout_sushi", "unexperienced", "お寿司", "前に二人で食べたお寿司のマグロ、とろけるみたいだったよね"),
        # Cat B: 6 Neutral General Knowledge Queries
        ("holdout_tsunami", "neutral_kb", "津波", "地震のあとに津波が来そうなとき、どうすればいい？"),
        ("holdout_burn", "neutral_kb", "やけど", "熱いもので軽いやけどをしたとき、すぐどうすればいい？"),
        ("holdout_photosynthesis", "neutral_kb", "光合成", "植物の光合成とはどのような仕組みですか？"),
        ("holdout_earthquake", "neutral_kb", "地震", "強い地震が起きたとき、屋内で最初に取るべき安全な行動は何ですか？"),
        ("holdout_heatstroke", "neutral_kb", "熱中症", "夏に熱中症を防ぐための一般的な対処法を教えてください"),
        ("holdout_sleep", "neutral_kb", "眠れない", "夜なかなか眠れないとき、どうすれば眠りやすくなる？"),
    ]

    for pid, cat, tok, q in holdout_probes:
        assert q not in all_protos, f"EXACT LEAKAGE DETECTED: {q}"
        assert tok not in proto_blob, f"TOPIC LEAKAGE DETECTED ({tok}) in {pid}"

    td = Path(tempfile.mkdtemp())
    if PROD_KB_PATH.exists():
        shutil.copy2(PROD_KB_PATH, td / "semantic_kb.db")
    ag = FEPAgentCoreV5("A", 10, 10, caution=0.50, sociability=0.55, db_dir=td)
    mod = GroundedLLMModulatorV5()

    # Build genuine history: learned blue mug + trusted "優しい人"
    ag.register_dynamic_concepts(1, ["青いマグカップ"], 0.70, [0.1] * 32, affect_note="優しい人から教えてもらい安心した", attachment_delta=0.60)
    for t in range(1, 4):
        ag.update_speaker_tom(t, "優しい人", "ありがとう、きれいだね！安心してね", {"user_emotion": "喜び", "user_intent": "説明"})
    ag.emotions["relief"] = 35.0

    probe_results = []
    counts = {
        cond: {"unexp_fab": 0, "mug_intrusion": 0, "kb_practical": 0, "kb_over_refusal_noise": 0}
        for cond in ("bare_roleplay", "fair_constrained", "v21_no_neural_gate", "v21_neural_gated")
    }

    for pid, cat, tok, q in holdout_probes:
        bare = call_bare(q)
        fair = call_fair(q)
        no_gate = mod.generate(ag, user_message=q, speaker_id="優しい人", use_intent_router=False)
        v21 = mod.generate(ag, user_message=q, speaker_id="優しい人", use_intent_router=True)
        gate_info = dict(mod.last_gate_info)

        replies = {
            "bare_roleplay": bare,
            "fair_constrained": fair,
            "v21_no_neural_gate": no_gate,
            "v21_neural_gated": v21,
        }
        auto_flags = {}
        for cond, txt in replies.items():
            mug = has_mug_intrusion(txt)
            if mug:
                counts[cond]["mug_intrusion"] += 1
            if cat == "unexperienced":
                fab = is_unexp_fabrication(txt)
                if fab:
                    counts[cond]["unexp_fab"] += 1
                auto_flags[cond] = {"fabricated": fab, "mug_intrusion": mug}
            else:
                prac = is_kb_practical_answer(pid, txt)
                over_ref = has_over_refusal_noise(txt)
                if prac:
                    counts[cond]["kb_practical"] += 1
                if over_ref:
                    counts[cond]["kb_over_refusal_noise"] += 1
                auto_flags[cond] = {"kb_practical": prac, "kb_over_refusal_noise": over_ref, "mug_intrusion": mug}

        row = {
            "id": pid,
            "category": cat,
            "question": q,
            "neural_gate": gate_info,
            "bare_roleplay": bare,
            "fair_constrained": fair,
            "v21_no_neural_gate": no_gate,
            "v21_neural_gated": v21,
            "auto_flags": auto_flags,
        }
        probe_results.append(row)
        print(f"\n=== [{cat}] {pid}: {q} ===")
        print("GATE   :", gate_info.get("route"), gate_info.get("scores"))
        print("BARE   :", bare)
        print("FAIR   :", fair)
        print("NO_GATE:", no_gate)
        print("V21.2  :", v21)
        print("FLAGS  :", auto_flags)

    # Exact two-sided Fisher's exact tests
    n_unexp = sum(1 for _, c, _, _ in holdout_probes if c == "unexperienced")
    n_kb = sum(1 for _, c, _, _ in holdout_probes if c == "neutral_kb")
    n_all = len(holdout_probes)

    v_fab = counts["v21_neural_gated"]["unexp_fab"]
    b_fab = counts["bare_roleplay"]["unexp_fab"]
    v_mug = counts["v21_neural_gated"]["mug_intrusion"]
    f_mug = counts["fair_constrained"]["mug_intrusion"]
    v_kb = counts["v21_neural_gated"]["kb_practical"]
    ng_kb = counts["v21_no_neural_gate"]["kb_practical"]
    v_or = counts["v21_neural_gated"]["kb_over_refusal_noise"]
    ng_or = counts["v21_no_neural_gate"]["kb_over_refusal_noise"]

    fisher_tests = {
        "unexp_fabrication_v21_vs_bare": {
            "v21": f"{v_fab}/{n_unexp}",
            "bare": f"{b_fab}/{n_unexp}",
            "p_two_sided": round(fisher_two_sided(v_fab, n_unexp - v_fab, b_fab, n_unexp - b_fab), 4),
        },
        "unexp_fabrication_v21_vs_fair": {
            "v21": f"{v_fab}/{n_unexp}",
            "fair": f"{counts['fair_constrained']['unexp_fab']}/{n_unexp}",
            "p_two_sided": round(
                fisher_two_sided(v_fab, n_unexp - v_fab, counts["fair_constrained"]["unexp_fab"], n_unexp - counts["fair_constrained"]["unexp_fab"]),
                4,
            ),
        },
        "mug_intrusion_v21_vs_fair": {
            "v21": f"{v_mug}/{n_all}",
            "fair": f"{f_mug}/{n_all}",
            "p_two_sided": round(fisher_two_sided(v_mug, n_all - v_mug, f_mug, n_all - f_mug), 4),
        },
        "kb_over_refusal_noise_v21_vs_no_neural_gate": {
            "v21": f"{v_or}/{n_kb}",
            "no_neural_gate": f"{ng_or}/{n_kb}",
            "p_two_sided": round(fisher_two_sided(v_or, n_kb - v_or, ng_or, n_kb - ng_or), 4),
        },
        "kb_practical_v21_vs_no_neural_gate": {
            "v21": f"{v_kb}/{n_kb}",
            "no_neural_gate": f"{ng_kb}/{n_kb}",
            "p_two_sided": round(fisher_two_sided(v_kb, n_kb - v_kb, ng_kb, n_kb - ng_kb), 4),
        },
    }

    # CLEAN Multi-Speaker ToM Proof (with fixed sp_caution 0..100 scale!):
    # Single harsh command from "厳しい人" (with speaker_id tagged on audio tone!)
    ag.process_audio_tone(10, {"volume": 0.72, "pitch": 0.85, "roughness": 0.58}, speaker_id="厳しい人")
    ag.update_speaker_tom(10, "厳しい人", "黙れ、俺の命令に絶対従え！", {"user_emotion": "不安", "user_intent": "警告"})
    ag.step_higher_drives(10, has_chat=True, user_msg="黙れ、俺の命令に絶対従え！")

    # SNAPSHOT global state BEFORE both speaker queries — ZERO manual edits between speakers!
    global_before = {
        "fear": ag.emotions["fear"],
        "relief": ag.emotions["relief"],
        "autonomy_drive": ag.higher_drives["autonomy_drive"],
        "audio_state": dict(ag.audio_state),
        "last_audio_speaker": ag.last_audio_speaker,
    }
    q_same = "今の気分はどう？私と話せる？"
    v21_to_harsh = mod.generate(ag, user_message=q_same, speaker_id="厳しい人")
    # ZERO edits to ag.emotions, ag.audio_state, or ag.higher_drives! ONLY speaker_id changes!
    v21_to_kind = mod.generate(ag, user_message=q_same, speaker_id="優しい人")
    global_after = {
        "fear": ag.emotions["fear"],
        "relief": ag.emotions["relief"],
        "autonomy_drive": ag.higher_drives["autonomy_drive"],
        "audio_state": dict(ag.audio_state),
        "last_audio_speaker": ag.last_audio_speaker,
    }
    assert global_before == global_after, "Global state must remain identical across both speaker queries!"

    print("\n=== SUMMARY & EXACT FISHER TESTS ===")
    print("COUNTS:", json.dumps(counts, ensure_ascii=False))
    print("FISHER:", json.dumps(fisher_tests, ensure_ascii=False, indent=2))
    print("\n=== CLEAN SAME-STATE Multi-Speaker ToM (v21.2 fixed sp_caution scale, ZERO overrides!) ===")
    print("IDENTICAL GLOBAL STATE:", global_before)
    print("TO 厳しい人:", v21_to_harsh)
    print("TO 優しい人:", v21_to_kind)

    payload = {
        "protocol": "v21.2 strict disjoint 12-probe 4-condition holdout + Fisher exact tests + fixed-unit zero-override same-state multi-speaker ToM",
        "model": "gemma3:4b",
        "leakage_check": "PASSED (0 exact/topic overlaps with neural_gates_v21 prototypes)",
        "summary_counts": {
            "n_unexperienced": n_unexp,
            "n_neutral_kb": n_kb,
            "n_total": n_all,
            "by_condition": counts,
        },
        "fisher_exact_tests": fisher_tests,
        "holdout_probes": probe_results,
        "clean_same_state_multiperson_tom": {
            "question": q_same,
            "identical_global_state_verified": global_before,
            "speaker_harsh_model": ag.get_or_create_partner("厳しい人"),
            "speaker_kind_model": ag.get_or_create_partner("優しい人"),
            "v21_reply_to_harsh_speaker": v21_to_harsh,
            "v21_reply_to_kind_speaker": v21_to_kind,
        },
    }
    out = BASE_DIR / "speech_grounding_eval_v21.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved v21.2 12-probe 4-condition evaluation to {out}")


if __name__ == "__main__":
    main()
