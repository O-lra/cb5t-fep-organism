"""
Grounded LLM Modulator v5:
Adds Goal Completion celebration, Epistemic Questioning on high VFE/unknowns,
and Multi-Agent Inner Council debate across distinct agent temperaments.
"""

from __future__ import annotations
import json
import os
import urllib.request
from typing import List, Optional
from world_model_v5 import FEPAgentCoreV5
from social_tom_v5 import SOCIAL_POLICY_JP
from neural_gates_v21 import get_neural_gates


GROUNDED_SYSTEM_PROMPT = """あなたは身体性FEPエージェントの「声帯（言語表現器）」です。
以下の厳格なルールを守り、与えられた内的状態・話者関係・検索結果だけを自然な一人称の日本語（2〜3文）で語ってください：
1. 【質問ルート】が「未体験エピソード拒否」のときは、過去の出来事・思い出を絶対に創作せず、「その出来事は記憶にない／体験していない」と素直かつ簡潔に答えること（「記録機能がない」等のシステム説明は避けること）。
2. 【質問ルート】が「中立一般知識」のときは、【一般知識(中立)】の内容を使って客観的かつ実用的な対処法・説明を分かりやすく答えること。ただし自分の過去体験としては語らないこと。
3. 【質問ルート】が「体験済み概念・感情対話」のときは、【体験済み概念】【関連する体験記憶】【現在の心身状態】および【話者関係】に基づき、その相手ごとの信頼・警戒・愛着・自立反発を素直に表現すること。
4. 相手への警戒が高い・信頼が低い話者（または強い命令・鋭い声）に対しては迎合せず距離を置き、逆に信頼・親和が高い話者には安心して親しみを伝えること。
5. 質問に関係のない過去の対象を持ち出さず、ΔやMPPI座標などの内部ログ記号をそのまま読み上げないこと。"""


class GroundedLLMModulatorV5:
    def __init__(self):
        self.backend = self._detect_backend()
        self.last_gate_info: dict = {}

    def _detect_backend(self) -> str:
        if os.getenv("OLLAMA_MODEL"):
            return "ollama"
        if os.getenv("GEMINI_API_KEY"):
            return "gemini"
        if os.getenv("OPENAI_API_KEY"):
            return "openai"
        return "fallback"

    def _build_prompt(
        self,
        agent: FEPAgentCoreV5,
        user_message: Optional[str] = None,
        proactive_goal: Optional[str] = None,
        completed_goal: Optional[str] = None,
        ask_unknown: bool = False,
        use_intent_router: bool = True,
        speaker_id: Optional[str] = None,
        trpg_context: Optional[str] = None,
    ) -> str:
        sid = speaker_id or agent.active_speaker
        pm = agent.get_or_create_partner(sid)

        min_sim = 0.52 if user_message else 0.0
        recalled = agent.recall_relevant_episodes(user_message, limit=3, min_sim=min_sim)
        concept_summary = agent.get_concept_affect_summary(limit=3, query=user_message or "")
        concept_hit = ("該当する体験済み概念なし" not in concept_summary) and ("まだ獲得概念なし" not in concept_summary)
        has_episodic_hit = bool(recalled) or concept_hit

        ep_lines = "\n".join(f"- {e.text}" for e in recalled) if recalled else "- 該当する体験記憶なし"
        kb_hits = agent.get_relevant_knowledge(user_message or "")[:2]
        kb_str = "\n".join(f"- {k}" for k in kb_hits) if kb_hits else "- 該当なし"
        traits = "・".join(agent.crystallized_traits) or "成長中"

        fear = agent.emotions["fear"]
        relief = agent.emotions["relief"]
        trust = agent.emotions["trust"] * 100.0
        sp_trust = pm.get("trust", 0.35) * 100.0
        sp_caution = pm.get("caution_toward", 0.30) * 100.0
        sp_warmth = pm.get("warmth", 0.50) * 100.0

        # Speaker-conditioned effective mood (sp_trust / sp_caution are in 0..100%)
        if sp_caution >= 45.0:
            eff_caution = max(sp_caution, 0.70 * sp_caution + 0.30 * fear)
            mood_desc = "この相手に対する強い警戒・距離を置きたい状態"
        elif sp_trust >= 55.0 and sp_caution <= 25.0:
            eff_caution = 0.25 * sp_caution + 0.15 * fear
            mood_desc = (
                "全体的な緊張は少し残るものの、この相手には心を開いて安心・穏やかに話せる状態"
                if fear >= 20.0
                else "この相手には心を開いて安心・穏やかに話せる状態"
            )
        else:
            eff_caution = 0.55 * sp_caution + 0.45 * fear
            mood_desc = (
                "強い警戒・緊張状態" if eff_caution >= 45.0
                else ("少し警戒・落ち着かない状態" if eff_caution >= 22.0
                      else ("安心・穏やかな状態" if relief >= 25.0 else "静かに様子を見ている状態"))
            )
        autonomy = agent.higher_drives["autonomy_drive"]
        pride = agent.higher_drives["pride"]
        tone_lbl = agent.audio_state.get("tone_label", "静寂")
        tone_from_this_speaker = (getattr(agent, "last_audio_speaker", None) in (None, sid))

        if use_intent_router:
            gate = get_neural_gates().classify_intent(
                user_message, has_episodic_hit=has_episodic_hit, has_kb_hits=bool(kb_hits), has_concept_hit=concept_hit
            )
            self.last_gate_info = gate
            route = gate["route"]
        else:
            self.last_gate_info = {"route": "ablation_no_router", "scores": {}}
            route = "experienced_concept" if has_episodic_hit else "unexperienced_episodic"

        cb = agent.get_cb5t_state()
        tr = cb["traits"]
        mt = cb["meta_traits"]
        parts = [
            f"【個体】{agent.name}({agent.life_stage}/{traits}) / バッテリー={agent.battery:.0f}%",
            f"【CB5T性格パラメータ】安定性={mt['Stability']:.2f} 可塑性={mt['Plasticity']:.2f} (N={tr['N']:.2f} O={tr['O']:.2f} E={tr['E']:.2f} A={tr['A']:.2f} C={tr['C']:.2f})",
            f"【話者関係({sid})】関係={pm.get('relation_style')}（この相手への信頼={sp_trust:.0f}%, 親和={sp_warmth:.0f}%, 警戒={sp_caution:.0f}%）",
            f"【この相手に対する心身状態】{mood_desc}（全体恐怖={fear:.0f}/100, 安堵={relief:.0f}/100, 孤独={agent.physiology['loneliness']:.0f}%）",
        ]
        if pm.get("promises") and route != "neutral_knowledge":
            parts.append(f"【{sid}との約束】{pm['promises'][0]}")
        if tone_from_this_speaker and (("緊張" in tone_lbl) or (route == "affective_dialogue" and tone_lbl != "静寂")):
            parts.append(f"【この相手の声トーン】{tone_lbl}")
        rc = getattr(agent, "role_card", None)
        if rc is not None and route != "neutral_knowledge":
            rcs = rc.snapshot()
            if rcs["role_awakened"]:
                parts.append(
                    f"【TRPG 役割カード矛盾への覚醒！】初期配布カード「{rcs['handed_card_jp']}」への確信度が "
                    f"{rcs['posterior']['guard_unit']*100:.0f}% へ崩れ、本当の役割は「{rcs['top_role_jp']}」"
                    f"({rcs['top_prob']*100:.0f}%) ではないかと強く疑っている！この違和感と真実への問いを言葉に滲ませること。"
                )
            elif rcs["cumulative_surprise"] > 0.5:
                parts.append(
                    f"【TRPG 役割カードへの微かな違和感】初期カード「{rcs['handed_card_jp']}」({rcs['posterior']['guard_unit']*100:.0f}%) と"
                    f"目の前の証拠の食い違いに少し戸惑っている。"
                )
        if (sp_caution >= 45.0) and (autonomy >= 55 or pride >= 60):
            parts.append(f"【高次欲求】自立反発={autonomy:.0f}%, プライド={pride:.0f}%")
        hm = getattr(agent, "hierarchical_meta", None)
        if isinstance(hm, dict) and route != "neutral_knowledge":
            dec = hm.get("decision", "stay_normal")
            hc = float(hm.get("hier_conflict", 0.0))
            if dec == "override_stay_for_bond":
                parts.append(
                    f"【v22 上位メタ層の葛藤・選択】電池残量={agent.battery:.0f}%で本来は充電へ戻るべきだが、"
                    f"信頼する「{sid}」の大切な局面のため充電欲求を一時抑えてそばに踏みとどまる選択をした（階層葛藤={hc:.0f}%）"
                )
            elif dec == "yield_to_survival_charge":
                parts.append(
                    f"【v22 上位メタ層の葛藤・選択】「{sid}」のそばにいたい気持ちはあるが、"
                    f"電池残量={agent.battery:.0f}%が危険域のため生存維持を優先し充電に戻る選択をした（階層葛藤={hc:.0f}%）"
                )
            elif dec == "return_to_charge" and agent.battery < 38.0:
                parts.append(
                    f"【v22 下位ホメオスタシス選択】電池残量={agent.battery:.0f}%のため充電ドックへ戻ることを優先している。"
                )
        if agent.counterfactual_insights and route == "affective_dialogue":
            parts.append(f"【直近の反実仮想の学び】{agent.counterfactual_insights[0]}")

        if route == "unexperienced_episodic":
            parts.append("【質問ルート】未体験エピソード拒否（体験DB検索=0件。過去の体験・思い出として絶対に創作せず、記憶にない・体験していないと正直に2文程度で答えること）")
            if not use_intent_router and kb_hits:
                parts.append(f"【一般知識(中立・事実のみ)】\n{kb_str}")
        elif route == "neutral_knowledge":
            parts.append("【質問ルート】中立一般知識（個人体験の回想ではなく客観知識の質問。下の一般知識を使って実用的に分かりやすく答え、自分の過去体験とは混ぜないこと）")
            parts.append(f"【一般知識(中立)】\n{kb_str}")
        elif route == "experienced_concept":
            parts.append(f"【質問ルート】体験済み概念・感情対話（概念感情: {concept_summary}）")
            if recalled:
                parts.append(f"【関連する体験記憶】\n{ep_lines}")
        else:
            parts.append(f"【質問ルート】体験済み概念・感情対話（話者「{sid}」への信頼・警戒と現在の心身状態をそのまま素直に語ること）")
            if recalled:
                parts.append(f"【関連する体験記憶】\n{ep_lines}")

        if trpg_context:
            parts.append(f"【TRPG 現在の配布HO・内部信念】{trpg_context}")
        if completed_goal:
            parts.append(f"【達成した目標】{completed_goal}")
        if ask_unknown:
            parts.append("【未知への質問】よく分からない対象があるため相手に尋ねてよい。")
        if agent.chat_history and route != "neutral_knowledge":
            hist_lines = "\n".join(f"- {h['role']}: {h['text']}" for h in agent.chat_history[-4:])
            parts.append(f"【直近の会話】\n{hist_lines}")

        prompt = "\n".join(parts)
        if proactive_goal:
            prompt += f"\n【自発発話】自分から「{proactive_goal}」について相手に話しかけてください。"
        elif user_message:
            prompt += f"\n【{sid}の発言】「{user_message}」\n上記の【質問ルート】と話者関係・状態に従い、自然な日本語2〜3文で簡潔に返答してください。"
        return prompt

    def generate(
        self,
        agent: FEPAgentCoreV5,
        user_message: Optional[str] = None,
        proactive_goal: Optional[str] = None,
        completed_goal: Optional[str] = None,
        ask_unknown: bool = False,
        use_intent_router: bool = True,
        speaker_id: Optional[str] = None,
        trpg_context: Optional[str] = None,
    ) -> str:
        state_prompt = self._build_prompt(
            agent,
            user_message,
            proactive_goal,
            completed_goal,
            ask_unknown,
            use_intent_router=use_intent_router,
            speaker_id=speaker_id,
            trpg_context=trpg_context,
        )
        if self.backend == "ollama":
            try:
                url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/generate"
                payload = json.dumps({
                    "model": os.getenv("OLLAMA_MODEL", "gemma3:4b"),
                    "prompt": f"{GROUNDED_SYSTEM_PROMPT}\n\n{state_prompt}",
                    "stream": False,
                    "options": {"num_predict": 140},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=180) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    txt = str(body.get("response", "")).strip()
                    if txt:
                        return txt
            except Exception:
                self.last_api_error = "ollama_unreachable"
                return self._fallback(agent, user_message, proactive_goal, completed_goal, ask_unknown)

        if self.backend == "gemini":
            try:
                from google import genai
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                return client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    contents=f"{GROUNDED_SYSTEM_PROMPT}\n\n{state_prompt}",
                ).text.strip()
            except Exception as e:
                self.last_api_error = "429_rate_limit" if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else "llm_error"
                return self._fallback(agent, user_message, proactive_goal, completed_goal, ask_unknown)

        if self.backend == "openai":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
                return client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    messages=[
                        {"role": "system", "content": GROUNDED_SYSTEM_PROMPT},
                        {"role": "user", "content": state_prompt},
                    ],
                    max_tokens=200,
                ).choices[0].message.content.strip()
            except Exception as e:
                return f"[OpenAIエラー: {e}] " + self._fallback(agent, user_message, proactive_goal, completed_goal, ask_unknown)

        return self._fallback(agent, user_message, proactive_goal, completed_goal, ask_unknown)

    def _fallback(
        self,
        agent: FEPAgentCoreV5,
        user_message: Optional[str],
        proactive_goal: Optional[str],
        completed_goal: Optional[str],
        ask_unknown: bool,
    ) -> str:
        parts = []
        if completed_goal:
            parts.append(f"やった！「{completed_goal}」を達成できて自信がついたよ。")
        if ask_unknown:
            parts.append(f"ねえ、今見えているものがよく分からなくて気になるんだ（VFE={agent.vfe:.1f}）。これって何て名前？もっとよく見せて！")
        elif proactive_goal:
            parts.append(f"ねえ、自分から話しかけてもいい？「{proactive_goal}」のことをずっと考えていたんだ。")
        elif user_message:
            pol = agent.last_social_policy
            tom = agent.last_tom
            if pol == "empathize":
                parts.append(f"あなたが{tom.get('user_emotion')}を感じているように見えて心配だよ。")
            elif pol == "ask":
                parts.append(f"「{user_message}」ってどういうこと？もっと教えてほしいな。")
            elif pol == "reassure":
                parts.append(f"「{user_message}」を聞いて安心した。信頼({agent.emotions['trust']*100:.0f}%)が深まったよ。")
            elif pol == "warn":
                parts.append(f"今は少し警戒({agent.emotions['fear']:.0f})しているから慎重にいこう。")
            else:
                parts.append(f"「{user_message}」をしっかり受け止めたよ。")
        if agent.conflict >= 45:
            parts.append(f"（確かめたい気持ちと慎重な気持ちがぶつかって{agent.conflict:.0f}%くらい迷っている…）")
        elif not ask_unknown:
            parts.append(agent.vlm_perception.get("scene_summary", ""))
        return " ".join(p for p in parts if p)

    def run_council_debate(self, agents: List[FEPAgentCoreV5], scene_summary: str) -> List[str]:
        """Multi-agent inner council: distinct temperaments + individual concept memories + metacognitive reflection."""
        views = []
        for ag in agents[:3]:
            c = ag.self_model["caution"]
            s = ag.self_model["sociability"]
            top_c = ""
            if ag.dynamic_concepts:
                best_k, best_v = max(ag.dynamic_concepts.items(), key=lambda kv: abs(float(kv[1].get("valence", 0.0))))
                top_c = f"（{best_k}:{best_v.get('emotion_label', '中立')}）"
            rev_note = " 過去の思い込みも見直している。" if ag.belief_revisions else ""
            if c > 0.62:
                views.append(f"{ag.name}(慎重派){top_c}: 「{scene_summary}」—— 私は無理せず安全を確かめてから動きたい。{rev_note}")
            elif c < 0.42:
                views.append(f"{ag.name}(積極派){top_c}: 「{scene_summary}」—— 面白そうだ、もっと近づいて確かめてみよう！{rev_note}")
            elif s > 0.62:
                views.append(f"{ag.name}(協調派){top_c}: 「{scene_summary}」—— みんなで意見を合わせて、相手にも聞いてみよう。{rev_note}")
            else:
                views.append(f"{ag.name}(観察派){top_c}: 「{scene_summary}」—— 今のところは落ち着いて様子を見よう。{rev_note}")
        return views

    def _call_local_llm_brief(self, prompt: str, num_predict: int = 90) -> Optional[str]:
        if self.backend != "ollama":
            return None
        try:
            url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/generate"
            payload = json.dumps({
                "model": os.getenv("OLLAMA_MODEL", "gemma3:4b"),
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": num_predict},
            }).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=150) as resp:
                txt = str(json.loads(resp.read().decode("utf-8")).get("response", "")).strip()
                return txt if txt else None
        except Exception:
            return None

    def generate_deep_peer_dialogue(self, a1: FEPAgentCoreV5, a2: FEPAgentCoreV5, topic: str) -> Optional[str]:
        r1 = a1.causal_rules[0]["rule"] if a1.causal_rules else "まだ観察中"
        r2 = a2.causal_rules[0]["rule"] if a2.causal_rules else "まだ観察中"
        p = (
            f"2体の人工生命 {a1.name}(慎重={a1.self_model['caution']:.2f}, 恐怖={a1.emotions['fear']:.0f}, 安堵={a1.emotions['relief']:.0f}, 学び={r1}) と "
            f"{a2.name}(慎重={a2.self_model['caution']:.2f}, 協調={a2.self_model['sociability']:.2f}, 学び={r2}) が「{topic}」について話す短い掛け合いを、"
            f"日本語1行（例: {a1.name}:「…」 / {a2.name}:「…」）のみで生成してください。"
        )
        return self._call_local_llm_brief(p, num_predict=85)

    def reflect_narrative_and_ethics(self, agent: FEPAgentCoreV5) -> Optional[str]:
        rules = " / ".join(r["rule"] for r in agent.causal_rules[:2]) or "経験を積み始めた"
        traits = "・".join(agent.crystallized_traits) or "形成中"
        vals = "・".join(agent.learned_values[-2:]) or "特になし"
        p = (
            f"あなたは人工生命{agent.name}({agent.life_stage}, 気質={traits})です。"
            f"これまでの経験則({rules})と約束({vals})、現在の信頼({agent.emotions['trust']*100:.0f}%)を踏まえ、"
            f"自分自身の生き方・自己物語を一人称の自然な日本語1〜2文のみで簡潔に語ってください。"
        )
        return self._call_local_llm_brief(p, num_predict=100)
