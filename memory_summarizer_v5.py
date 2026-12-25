"""
3-Layer Hierarchical Memory Summarizer v5 with Importance Weighting.
"""

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import List


@dataclass
class Episode:
    tick: int
    kind: str
    text: str
    x: int
    y: int
    importance: float = 10.0


class HierarchicalMemorySummarizerV5:
    def summarize_mid(self, agent_name: str, episodes: List[Episode], self_model: dict, learned_values: List[str]) -> str:
        if not episodes:
            return "まだ体験が少なく、これから世界を知っていく段階。"
        top_eps = sorted(episodes[:20], key=lambda e: e.importance, reverse=True)[:10]
        ep_text = "\n".join(f"- #{e.tick} (重要度:{e.importance:.0f}) {e.text}" for e in top_eps)
        prompt = f"""あなたは身体性FEPエージェント「{agent_name}」の中期記憶統合モジュールです。
以下の重要な体験から「中期的な振り返り（1文、一人称『私』）」を事実のみで作成してください。
【体験】\n{ep_text}"""
        res = self._call_llm(prompt)
        if res:
            return res
        counts = {"hurt": 0, "food": 0, "coop": 0, "human": 0, "relief": 0, "goal": 0}
        for e in top_eps:
            counts[e.kind] = counts.get(e.kind, 0) + 1
        parts = []
        if counts["goal"] > 0:
            parts.append(f"目標を{counts['goal']}回達成し")
        if counts["human"] > 0:
            parts.append(f"対話({counts['human']}回)を重ね")
        if counts["hurt"] > 0:
            parts.append(f"警戒体験({counts['hurt']}回)で慎重さを学び")
        if counts["food"] + counts["coop"] + counts["relief"] > 0:
            parts.append("安心や発見を得た")
        return f"最近の私は{'、'.join(parts) if parts else '周囲を観察し続けた'}。"

    def integrate_core_identity(self, agent_name: str, mid_summaries: List[str], self_model: dict, learned_values: List[str], concept_count: int) -> str:
        if not mid_summaries:
            return "私はまだ自分自身の性格を形作っている途中だ。"
        sum_text = "\n".join(f"- {s}" for s in mid_summaries[:5])
        prompt = f"""あなたは身体性FEPエージェント「{agent_name}」の長期自己統合モジュールです。
以下の中期振り返りを統合し、「自分がどう成長してきたか」を1〜2文（一人称『私』）で作成してください。
【達成目標数】{self_model.get('accomplishments', 0)}回 / 【覚えた概念数】{concept_count}個
【価値観】{', '.join(learned_values[-5:]) if learned_values else '形成中'}
【中期振り返り】\n{sum_text}"""
        res = self._call_llm(prompt)
        if res:
            return res
        acc = self_model.get("accomplishments", 0)
        c_tag = "慎重に状況を見極める" if self_model["caution"] > 0.58 else ("積極的に向き合う" if self_model["caution"] < 0.42 else "落ち着いて観察する")
        s_tag = "相手との信頼を大切にする" if self_model["sociability"] > 0.58 else "自分の感覚を信じて進む"
        return f"私は{concept_count}個の対象を覚え、{acc}回の目標達成を通じて、{c_tag}かつ{s_tag}人格へと育ってきた。"

    def _call_llm(self, prompt: str) -> str | None:
        if os.getenv("GEMINI_API_KEY"):
            try:
                from google import genai
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                return client.models.generate_content(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"), contents=prompt).text.strip()
            except Exception:
                return None
        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
                return client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    messages=[{"role": "user", "content": prompt}], max_tokens=140
                ).choices[0].message.content.strip()
            except Exception:
                return None
        return None
