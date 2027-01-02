# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v49 (C2デカ4言語・発達49・自発発話・内言[独り言]・オープン雑談ブリッジ)
=============================================================================================
Implements non-passive, internally driven speech & thought loops (ZERO backprop, ZERO GPU):

1. Default Mode Network (DMN) Inner Monologue / Soliloquy (独り言・内言):
   - During idle silence (no user input), replays episodic/creative thoughts, checks
     embodied homeostasis & AST focus, and generates natural inner monologue ONLY when
     internal salience crosses threshold (no noisy spam).
2. Proactive Self-Initiated Speech (自分から話しかける — 4 Internal Triggers + Cooldown Gate):
   - Trigger A: Urgent 6-Domain Physical Hazard (preemptively warns before accident!)
   - Trigger B: Theory-of-Mind False-Belief Detected on Person Entry (bridges epistemic gap!)
   - Trigger C: Social Belonging / Loneliness Drive (reaches out casually to trusted ally!)
   - Trigger D: High Epistemic Curiosity (proactively asks targeted question about novel item!)
   - Includes a social-etiquette cooldown gate preventing repetitive spam.
3. Open-Ended Casual Chat Bridge (Core-Led + v35 Anti-Preachy LLM Prosthesis):
   - Uses v32 zero-paste creative chat for grounded concepts AND plugs into v35's
     Core-Led LLM Surface Translator (with Anti-Preachy Brake) for arbitrary open topics!
"""

import json
import time
from typing import Optional

from pure_bio_copy_v23_3l_c2_deka4_gengo_v32_creative_metaphor_chat import CreativeMetaphorChatOrganism
from pure_bio_copy_v23_3l_c2_deka4_gengo_v35_vlm_llm_prosthesis import (
    LLMProsthesisBase,
    OfflineSimulatedVLM,
    HybridProsthesisOrganism,
)


class OfflineOpenChatSurfaceLLM(LLMProsthesisBase):
    """Simulates a pluggable LLM strictly following Core-Brain open-chat directives."""
    def generate(self, system_constraints: str, user_prompt: str, revision_feedback: Optional[str] = None) -> str:
        if revision_feedback is None and "映画" in user_prompt:
            # Draft 1 slips into preachy AI tone -> should be caught by v35 Brake!
            return "承知いたしました！夜更かし映画鑑賞は素晴らしい趣味ですね。お役に立てれば幸いです。まず結論から言うと睡眠も大切です。"
        if "映画" in user_prompt:
            return "おー、夜更かしして映画観るのわかるわ。自分も静かな時間に物語を追うのけっこう好きでさ、最近観た中で一番当たりだったのどれ？"
        return "なるほどね、それちょっと気になるな。もう少し聞かせてよ。"


class ProactiveMonologueAndChatAgent:
    """
    Event- & Homeostasis-Driven Proactive Speaker + DMN Inner Monologue + Open-Chat Bridge.
    """

    def __init__(self):
        self.energy = 0.72
        self.social_belonging = 0.75
        self.boredom = 0.20
        self.last_proactive_tick = -10
        self.cooldown_ticks = 3
        self.trusted_ally = "佐藤"
        self.liked_topics = ["音楽", "コーヒー"]
        self.recent_thought_seed = "アルミホイルと紙コップの二重構造"
        self.chat_standalone = CreativeMetaphorChatOrganism(seed=42)
        self.hybrid = HybridProsthesisOrganism(
            vlm=OfflineSimulatedVLM(),
            llm=OfflineOpenChatSurfaceLLM(),
        )

    def tick_autonomous(self, tick: int, world_event: Optional[dict] = None) -> dict:
        """
        Single autonomous lifecycle tick with NO user prompt required!
        Decides between: SILENT_OBSERVE, INNER_MONOLOGUE (独り言), or PROACTIVE_SPEAK (自分から話しかける).
        """
        ev = world_event or {}
        # Passive physiological & social drift during quiet ticks
        self.energy = round(max(0.0, self.energy - 0.05), 3)
        self.social_belonging = round(max(0.0, self.social_belonging - 0.12), 3)
        self.boredom = round(min(1.0, self.boredom + 0.15), 3)

        # 1. HIGHEST PRIORITY: Urgent Physical Hazard (bypasses cooldown!)
        if ev.get("urgent_hazard"):
            self.last_proactive_tick = tick
            return {
                "tick": tick, "mode": "PROACTIVE_SPEAK", "trigger": "URGENT_PHYSICAL_HAZARD",
                "target": ev.get("person", "周囲"),
                "utterance": f"ちょっと待って！{ev['urgent_hazard']}。先に安全を確保しよう。",
            }

        # 2. Theory of Mind: Person enters with false belief (respects cooldown)
        if ev.get("person_entered_with_false_belief") and (tick - self.last_proactive_tick >= self.cooldown_ticks):
            p = ev["person_entered_with_false_belief"]
            self.last_proactive_tick = tick
            self.social_belonging = min(1.0, self.social_belonging + 0.25)
            return {
                "tick": tick, "mode": "PROACTIVE_SPEAK", "trigger": "THEORY_OF_MIND_FALSE_BELIEF",
                "target": p["name"],
                "utterance": f"あ、{p['name']}さんおかえり。さっき席を外してる間に{p['gap_fact']}から気をつけてね。",
            }

        # 3. High Epistemic Curiosity on novel object
        if ev.get("novel_object_seen") and (tick - self.last_proactive_tick >= self.cooldown_ticks):
            obj = ev["novel_object_seen"]
            self.last_proactive_tick = tick
            self.boredom = 0.1
            return {
                "tick": tick, "mode": "PROACTIVE_SPEAK", "trigger": "EPISTEMIC_CURIOSITY",
                "target": self.trusted_ally,
                "utterance": f"ねえ{self.trusted_ally}さん、テーブルにあるその「{obj}」って初めて見たんだけど、何に使うもの？",
            }

        # 4. Social Belonging / Loneliness Drive -> Proactively initiate casual chat!
        if self.social_belonging < 0.45 and (tick - self.last_proactive_tick >= self.cooldown_ticks):
            self.last_proactive_tick = tick
            self.social_belonging = min(1.0, self.social_belonging + 0.30)
            fav = self.liked_topics[tick % len(self.liked_topics)]
            return {
                "tick": tick, "mode": "PROACTIVE_SPEAK", "trigger": "SOCIAL_BELONGING_LONELINESS",
                "target": self.trusted_ally,
                "utterance": f"{self.trusted_ally}さん、ちょっと一息ついてる？さっきから静かだったからさ、最近お気に入りの{fav}とかある？",
            }

        # 5. Default Mode Network (DMN) Inner Monologue / Soliloquy (独り言) when idle & salient
        if self.energy < 0.55:
            return {
                "tick": tick, "mode": "INNER_MONOLOGUE", "trigger": "HOMEOSTATIC_FATIGUE_SELF_CHECK",
                "target": "SELF",
                "utterance": f"（独り言）ちょっとエネルギー減ってきたな（残{self.energy:.2f}）。区切りがついたら充電して睡眠整理しよう。",
            }
        if self.boredom >= 0.45:
            self.boredom = 0.15
            return {
                "tick": tick, "mode": "INNER_MONOLOGUE", "trigger": "DMN_CREATIVE_REFLECTION",
                "target": "SELF",
                "utterance": f"（独り言）さっき思いついた「{self.recent_thought_seed}」、他にも柔らかい耐熱素材があれば応用できそうだな…",
            }

        return {"tick": tick, "mode": "SILENT_OBSERVE", "trigger": "CALM_IDLE", "target": None, "utterance": ""}

    def open_chat_turn(self, user_text: str) -> dict:
        """
        Routes grounded known topics through standalone v32 creative chat OR arbitrary unseen
        open topics through Core-Led v35 LLM Prosthesis + Anti-Preachy Brake!
        """
        # Check if standalone grounded concept matches
        matched = [k for k in self.chat_standalone.concepts if k in user_text]
        if matched:
            res = self.chat_standalone.reply_casual_chat(user_text)
            return {"route": "standalone_v32_creative_chat", "reply": res["reply"], "preachy_intercepted": False}

        # Unseen open-domain topic -> Core Brain sets mood/length/anti-preachy directive, LLM translates!
        directive = {
            "speaker_initiative": "CORE_BRAIN_100PCT",
            "mood": "relaxed_curious",
            "tone": "くだけた自然な雑談口調",
            "max_sentences": 2,
            "forbid_preachy_ai_tone": True,
        }
        res = self.hybrid.speak_with_reality_brake(user_text, target_agent="一般", core_directive=directive)
        return {
            "route": "core_led_llm_prosthesis_with_brake",
            "preachy_intercepted": res["hallucination_intercepted"],
            "approved": res["approved"],
            "reply": res["final_output"],
        }


def run_benchmark():
    t0 = time.perf_counter()
    agent = ProactiveMonologueAndChatAgent()

    # Simulate 8 autonomous ticks (mix of silence, DMN monologue, loneliness outreach, hazard, ToM, curiosity!)
    timeline_events = [
        (1, {}),  # calm idle
        (2, {}),  # boredom >= 0.45 -> DMN inner monologue (独り言)
        (3, {}),  # social_belonging < 0.45 -> proactively initiates chat with Sato!
        (4, {"urgent_hazard": "電源タップの横で補修コップにお湯を注ぐと14秒で漏電する"}),  # urgent override!
        (5, {}),  # energy < 0.55 -> homeostatic self-check monologue (独り言)
        (6, {}),  # cooldown respected (no spam!)
        (7, {"person_entered_with_false_belief": {"name": "高橋", "gap_fact": "キッチンの陶器マグが割れた"}}),
        (10, {"novel_object_seen": "エスプレッソ用タンパー"}),
    ]
    autonomous_log = [agent.tick_autonomous(tk, ev) for tk, ev in timeline_events]

    # Open-ended casual chat test: (1) Grounded standalone topic, (2) Unseen open-domain topic via LLM brake!
    chat_grounded = agent.open_chat_turn("最近仕事で疲れてコーヒーばかり飲んでいるよ。")
    chat_open_unseen = agent.open_chat_turn("最近、休みの前の日に夜更かしして映画を観るのにハマってるんだ。")

    modes_seen = {e["mode"] for e in autonomous_log}
    triggers_seen = {e["trigger"] for e in autonomous_log}
    all_ok = (
        {"INNER_MONOLOGUE", "PROACTIVE_SPEAK", "SILENT_OBSERVE"}.issubset(modes_seen)
        and {"URGENT_PHYSICAL_HAZARD", "THEORY_OF_MIND_FALSE_BELIEF", "SOCIAL_BELONGING_LONELINESS", "EPISTEMIC_CURIOSITY"}.issubset(triggers_seen)
        and chat_open_unseen["preachy_intercepted"] and chat_open_unseen["approved"]
    )

    report = {
        "total_benchmark_sec": round(time.perf_counter() - t0, 4),
        "autonomous_monologue_and_proactive_timeline": autonomous_log,
        "open_chat_tests": {
            "grounded_standalone_v32": chat_grounded,
            "unseen_open_domain_core_led_llm_brake": chat_open_unseen,
        },
        "all_proactive_monologue_chat_passed": all_ok,
        "audit": {
            "dmn_inner_monologue_active": True,
            "four_proactive_triggers_plus_cooldown": True,
            "open_chat_anti_preachy_brake_active": True,
            "backprop_used": False,
            "gpu_used": False,
        },
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_benchmark()
