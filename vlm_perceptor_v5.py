"""
VLM Perceptor v5: Semantic object, expression, and scene recognition.
"""

from __future__ import annotations
import base64
import json
import os
import urllib.request
from typing import Any, Dict, List


VLM_SYSTEM_PROMPT = """あなたは身体性AIエージェントの視覚野（VLM）です。
カメラ画像を見て、以下のJSON形式のみを返してください：
{
  "objects": ["見えている主な物体や人物を1〜3個"],
  "expression": "笑顔 / 怒り / 悲しみ / 無表情 / なし のいずれか",
  "intent_cue": "親和的 / 警戒すべき / 中立 のいずれか",
  "scene_summary": "見えている状況を簡潔な日本語1文で"
}"""


class VLMPerceptorV5:
    def __init__(self):
        self.last_result: Dict[str, Any] = {
            "backend": "local-semantic",
            "objects": ["環境"],
            "expression": "なし",
            "intent_cue": "中立",
            "scene_summary": "周囲の映像を観察している。",
        }

    def _detect_backend(self) -> str:
        if os.getenv("OLLAMA_VLM_MODEL") or os.getenv("OLLAMA_MODEL"):
            return "ollama-vlm"
        if os.getenv("GEMINI_API_KEY"):
            return "gemini-vlm"
        if os.getenv("OPENAI_API_KEY"):
            return "openai-vlm"
        return "local-semantic"

    def analyze(self, z8: List[float], image_b64_jpeg: str | None = None, call_remote: bool = False) -> Dict[str, Any]:
        backend = self._detect_backend()
        if call_remote and image_b64_jpeg and backend == "ollama-vlm":
            try:
                url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/generate"
                b64_pure = image_b64_jpeg.split(",")[-1]
                payload = json.dumps({
                    "model": os.getenv("OLLAMA_VLM_MODEL", os.getenv("OLLAMA_MODEL", "gemma3:4b")),
                    "prompt": VLM_SYSTEM_PROMPT,
                    "images": [b64_pure],
                    "stream": False,
                    "options": {"num_predict": 120},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=120) as resp:
                    txt = str(json.loads(resp.read().decode("utf-8")).get("response", "")).strip().strip("`")
                    if txt.startswith("json"):
                        txt = txt[4:].strip()
                    parsed = json.loads(txt)
                    parsed["backend"] = "ollama-vlm"
                    self.last_result = parsed
                    return parsed
            except Exception:
                res = self._local_semantic(z8)
                res["api_error"] = "ollama_vlm_fallback"
                return res

        if call_remote and image_b64_jpeg and backend == "gemini-vlm":
            try:
                from google import genai
                from google.genai import types
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
                raw_bytes = base64.b64decode(image_b64_jpeg.split(",")[-1])
                resp = client.models.generate_content(
                    model=os.getenv("GEMINI_VLM_MODEL", "gemini-3.5-flash-lite"),
                    contents=[types.Part.from_bytes(data=raw_bytes, mime_type="image/jpeg"), VLM_SYSTEM_PROMPT],
                )
                txt = resp.text.strip().strip("`")
                if txt.startswith("json"):
                    txt = txt[4:].strip()
                parsed = json.loads(txt)
                parsed["backend"] = "gemini-vlm"
                self.last_result = parsed
                return parsed
            except Exception as e:
                res = self._local_semantic(z8)
                res["api_error"] = "429_rate_limit" if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else "vlm_error"
                return res

        if call_remote and image_b64_jpeg and backend == "openai-vlm":
            try:
                from openai import OpenAI
                client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
                data_url = image_b64_jpeg if image_b64_jpeg.startswith("data:") else f"data:image/jpeg;base64,{image_b64_jpeg}"
                resp = client.chat.completions.create(
                    model=os.getenv("OPENAI_VLM_MODEL", "gpt-4o-mini"),
                    messages=[
                        {"role": "system", "content": VLM_SYSTEM_PROMPT},
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url}}]},
                    ],
                    max_tokens=180,
                )
                txt = resp.choices[0].message.content.strip().strip("`")
                if txt.startswith("json"):
                    txt = txt[4:].strip()
                parsed = json.loads(txt)
                parsed["backend"] = "openai-vlm"
                self.last_result = parsed
                return parsed
            except Exception as e:
                res = self._local_semantic(z8)
                res["api_error"] = "429_rate_limit" if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e) else "vlm_error"
                return res

        self.last_result = self._local_semantic(z8)
        return self.last_result

    def _local_semantic(self, z8: List[float]) -> Dict[str, Any]:
        lum, warm, cool, green, mot, edge, center, press = z8
        if lum < 0.16:
            return {
                "backend": "local-semantic",
                "objects": ["暗い影", "未知の空間"],
                "expression": "なし",
                "intent_cue": "中立",
                "scene_summary": "暗くて細部が見えにくい未知の空間を観察している。",
            }
        if press > 0.35 or (warm > 0.25 and mot > 0.25):
            return {
                "backend": "local-semantic",
                "objects": ["接近する人物", "緊張刺激"],
                "expression": "怒り",
                "intent_cue": "警戒すべき",
                "scene_summary": "険しい表情で近づいてくる人物を認識した。",
            }
        if green > 0.22:
            return {
                "backend": "local-semantic",
                "objects": ["緑の果物", "自然物"],
                "expression": "なし",
                "intent_cue": "親和的",
                "scene_summary": "鮮やかで自然な緑色の果物を認識した。",
            }
        return {
            "backend": "local-semantic",
            "objects": ["穏やかな人物", "笑顔"],
            "expression": "笑顔",
            "intent_cue": "親和的",
            "scene_summary": "穏やかな笑顔の人物がこちらを見ている。",
        }
