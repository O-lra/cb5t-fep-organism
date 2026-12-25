"""
Social Theory of Mind (ToM) v5 with Per-Partner Models.
"""

from __future__ import annotations
import json
import os
from typing import Dict
import numpy as np


SOCIAL_POLICIES = ["empathize", "ask", "reassure", "warn", "share"]
SOCIAL_POLICY_JP = {
    "empathize": "共感する",
    "ask": "問いかける",
    "reassure": "安心させる",
    "warn": "警戒・注意する",
    "share": "体験を共有する",
}

TOM_PROMPT = """あなたは相手の心理を推論する「心の理論（ToM）」モジュールです。
相手のこれまでの性格傾向（パートナーモデル）も踏まえて、以下のJSONのみを返してください：
{
  "user_emotion": "喜び / 不安 / 悲しみ / 怒り / 好意 / 好奇心 / 中立 のいずれか",
  "user_intent": "励まし / 警告 / 相談 / 質問 / 約束 / 雑談 / からかい / 命名 のいずれか",
  "expected_stance": "共感 / 安心 / 警戒 / 説明 / 質問 のいずれか"
}"""


class SocialToMEngineV5:
    def infer_user_mind(self, message: str, partner_model: Dict[str, float]) -> Dict[str, str]:
        warmth = partner_model.get("warmth", 0.5)
        humor = partner_model.get("humor", 0.1)

        if os.getenv("GEMINI_API_KEY"):
            try:
                from google import genai
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                resp = client.models.generate_content(
                    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                    contents=f"{TOM_PROMPT}\n【相手モデル】親和性={warmth:.2f}, 冗談傾向={humor:.2f}\n【発話】「{message}」",
                )
                txt = resp.text.strip().strip("`")
                if txt.startswith("json"):
                    txt = txt[4:].strip()
                return json.loads(txt)
            except Exception:
                pass

        if os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
                resp = client.chat.completions.create(
                    model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    messages=[
                        {"role": "system", "content": TOM_PROMPT},
                        {"role": "user", "content": f"【相手モデル】親和性={warmth:.2f}, 冗談傾向={humor:.2f}\n【発話】「{message}」"},
                    ],
                    max_tokens=120,
                )
                txt = resp.choices[0].message.content.strip().strip("`")
                if txt.startswith("json"):
                    txt = txt[4:].strip()
                return json.loads(txt)
            except Exception:
                pass

        return self._local_tom(message, partner_model)

    def _local_tom(self, msg: str, partner_model: Dict[str, float]) -> Dict[str, str]:
        if any(k in msg for k in ("これは", "名前は", "っていう", "だよ")):
            return {"user_emotion": "好意", "user_intent": "命名", "expected_stance": "説明"}
        if any(k in msg for k in ("悲", "辛", "つら", "疲", "寂", "ごめん", "謝")):
            return {"user_emotion": "悲しみ", "user_intent": "相談", "expected_stance": "共感"}
        if any(k in msg for k in ("冗談", "うそ", "嘘", "笑", "ｗ")) or (partner_model.get("humor", 0) > 0.35 and "！" in msg):
            return {"user_emotion": "喜び", "user_intent": "からかい", "expected_stance": "質問"}
        if any(k in msg for k in ("怖", "危", "やば", "怒", "逃")):
            return {"user_emotion": "不安", "user_intent": "警告", "expected_stance": "警戒"}
        if "?" in msg or "？" in msg or any(k in msg for k in ("なぜ", "どう", "なに", "何", "教えて")):
            return {"user_emotion": "好奇心", "user_intent": "質問", "expected_stance": "説明"}
        if any(k in msg for k in ("大切", "約束", "覚え", "一緒", "信", "あとで")):
            return {"user_emotion": "好意", "user_intent": "約束", "expected_stance": "安心"}
        if any(k in msg for k in ("大丈夫", "安心", "好き", "頑張", "すごい")):
            return {"user_emotion": "喜び", "user_intent": "励まし", "expected_stance": "安心"}
        return {"user_emotion": "中立", "user_intent": "雑談", "expected_stance": "説明"}

    def select_social_policy(self, tom: Dict[str, str], emotions: Dict[str, float], self_model: Dict[str, float]) -> str:
        stance = tom.get("expected_stance", "説明")
        caut = self_model.get("caution", 0.5)
        soc = self_model.get("sociability", 0.5)
        scores = {
            "empathize": (2.2 if stance == "共感" else 0.3) + soc * 0.8,
            "ask": (2.0 if stance == "質問" else 0.4) + (0.6 if emotions.get("fear", 0) < 40 else 0.0),
            "reassure": (2.2 if stance == "安心" else 0.3) + emotions.get("trust", 0.3) * 1.2,
            "warn": (2.3 if stance == "警戒" else 0.2) + caut * 1.0 + emotions.get("fear", 0) * 0.02,
            "share": (2.1 if stance == "説明" else 0.5) + soc * 0.6,
        }
        logits = np.array([scores[p] * 2.0 for p in SOCIAL_POLICIES], dtype=np.float32)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        return SOCIAL_POLICIES[int(np.argmax(probs))]
