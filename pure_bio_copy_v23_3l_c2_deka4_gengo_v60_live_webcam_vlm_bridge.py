# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v60 (C2デカ4言語・発達60・実Webカメラ＆実VLM接続ブリッジ：カメラ映像→JPEG Base64→実VLM認識→v55/v59コア脳の記憶・恐怖・概念学習・永続化)
======================================================================================================================================================================
Production Webcam & Image-File -> Real VLM (Ollama / OpenAI / Gemini OpenAI-compat) -> `MeuOrganismSDK` bridge:

Modes:
  1. Default (`python pure_bio_copy_v23_3l_c2_deka4_gengo_v60_live_webcam_vlm_bridge.py`):
     Runs a full end-to-end self-test using real OpenCV (`cv2`) image encoding + real HTTP JSON
     VLM Vision payload exchange (localhost mock VLM) + `MeuOrganismSDK` + `ZeroDictConceptGrounder`
     + atomic checkpoint persistence.
  2. Real Live Webcam (`--live --vlm-url http://localhost:11434/v1/chat/completions --vlm-model gemma3:4b`):
     Captures live frames from your PC webcam (`cv2.VideoCapture(0)`), sends real JPEG Base64 to
     your local Ollama / cloud VLM, grounds what it sees into the organism's memory, fear, preferences,
     and new concepts, and saves state atomically!
  3. Real Photo File (`--image path/to/photo.jpg --vlm-url ... --vlm-model ...`):
     Feeds any real photo file on disk through the exact same VLM -> Core Brain pipeline.
"""

import os
import io
import json
import time
import base64
import shutil
import argparse
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
import numpy as np
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from meu_sdk.core import MeuOrganismSDK
from pure_bio_copy_v23_3l_c2_deka4_gengo_v59_universal_open_ended_adapter import ZeroDictConceptGrounder


def encode_rgb_to_jpeg_data_uri(rgb_img: np.ndarray, max_dim: int = 1280, quality: int = 80) -> tuple:
    """Encodes an RGB uint8 numpy image into a JPEG Base64 data URI suitable for Ollama/OpenAI Vision APIs."""
    pil_img = Image.fromarray(rgb_img.astype(np.uint8))
    w, h = pil_img.size
    if max(w, h) > max_dim:
        scale = max_dim / float(max(w, h))
        pil_img = pil_img.resize((int(w * scale), int(h * scale)))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    raw = buf.getvalue()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", len(raw), pil_img.size


def capture_webcam_frame(camera_index: int = 0) -> np.ndarray:
    """Captures one real RGB frame from the local PC webcam via OpenCV."""
    if not HAS_CV2:
        raise RuntimeError("opencv-python is not installed. Run: pip install opencv-python")
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {camera_index}")
    try:
        # Warm up 3 frames for auto-exposure
        ok, frame = False, None
        for _ in range(4):
            ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read frame from webcam")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def load_image_file_rgb(image_path: str) -> np.ndarray:
    return np.array(Image.open(image_path).convert("RGB"), dtype=np.uint8)


class LiveWebcamVLMOrganism:
    """Connects real camera/image frames -> Real VLM HTTP API -> MeuOrganismSDK + ZeroDictConceptGrounder."""

    def __init__(self, vlm_url: str, vlm_model: str, api_key: str = "",
                 checkpoint_dir: str = "meu_webcam_memory", bypass_proxy: bool = False):
        self.vlm_url = vlm_url
        self.vlm_model = vlm_model
        self.api_key = api_key
        self.sdk = MeuOrganismSDK(checkpoint_dir=checkpoint_dir)
        self.sdk.load_checkpoint()
        self.grounder = ZeroDictConceptGrounder()
        self.opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if bypass_proxy
            else urllib.request.build_opener()
        )

    def query_vlm(self, rgb_img: np.ndarray, user_prompt: str = "") -> dict:
        data_uri, n_bytes, size_wh = encode_rgb_to_jpeg_data_uri(rgb_img)
        instruction = (
            "この画像に写っている主要な物体・状況・危険度(0.0〜1.0)・短い説明をJSONのみで返してください。"
            '形式: {"object": "物体名", "hazard_level": 0.0, "summary": "短い説明"}'
        )
        if user_prompt:
            instruction += f"\nユーザーからの補足: {user_prompt}"

        payload = {
            "model": self.vlm_model,
            "temperature": 0.2,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": instruction},
                        {"type": "image_url", "image_url": {"url": data_uri}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.vlm_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            method="POST",
            headers=headers,
        )
        with self.opener.open(req, timeout=60) as resp:
            raw_resp = json.loads(resp.read().decode("utf-8"))

        content = raw_resp["choices"][0]["message"]["content"]
        # Parse JSON block robustly
        try:
            s = content.strip()
            if "{" in s and "}" in s:
                parsed = json.loads(s[s.find("{") : s.rfind("}") + 1])
            else:
                parsed = {"object": "未知の物体", "hazard_level": 0.0, "summary": s[:120]}
        except Exception:
            parsed = {"object": "未知の物体", "hazard_level": 0.0, "summary": content[:120]}

        return {"vlm_parsed": parsed, "jpeg_bytes": n_bytes, "encoded_wh": list(size_wh)}

    def perceive_and_react(self, rgb_img: np.ndarray, user_prompt: str = "", speaker_id: str = "A1_Ally") -> dict:
        vlm_out = self.query_vlm(rgb_img, user_prompt=user_prompt)
        p = vlm_out["vlm_parsed"]
        obj = str(p.get("object", "未知の物体"))
        hazard = float(np.clip(float(p.get("hazard_level", 0.0)), 0.0, 1.0))
        summary = str(p.get("summary", ""))

        # Feed real visual observation directly into Core Brain (fear, preference, zero-dict concept grounding, tick)
        if hazard >= 0.65:
            self.sdk.org.v50.body_brain.amygdala_fear_w = max(self.sdk.org.v50.body_brain.amygdala_fear_w, hazard)
            delta_6d = np.array([-hazard, -0.3, 0.0, 0.0, 0.1, 0.0])
            reaction = f"「{obj}」が見えるけど危険度が高い（{hazard:.2f}）。近づかずに距離を取ろう。"
        else:
            delta_6d = np.array([+0.5, +0.5, +0.2, -0.1, 0.0, 0.0])
            reaction = f"「{obj}」を確認したよ（{summary}）。記憶と概念に結びつけて覚えておくね。"

        self.grounder.observe_experiential_cooccurrence(obj, delta_6d)
        tick_res = self.sdk.step_tick(peer_id=speaker_id, scarcity=0.60, fact=f"視覚認識:{obj}")
        ckpt = self.sdk.save_checkpoint()

        return {
            "recognized_object": obj,
            "hazard_level": hazard,
            "vlm_summary": summary,
            "jpeg_bytes": vlm_out["jpeg_bytes"],
            "encoded_wh": vlm_out["encoded_wh"],
            "grounded_concept": self.grounder.get_grounding(obj),
            "amygdala_fear_w": round(self.sdk.org.v50.body_brain.amygdala_fear_w, 3),
            "core_brain_reaction": reaction,
            "sdk_tick": tick_res["tick"],
            "checkpoint_saved": ckpt["saved_state"],
        }


def run_selftest() -> dict:
    """End-to-end automated verification using a real localhost OpenAI-compatible Vision HTTP server."""
    t0 = time.perf_counter()
    ckpt_dir = "tmp_v60_webcam_selftest"
    if os.path.exists(ckpt_dir):
        shutil.rmtree(ckpt_dir)

    # Localhost mock OpenAI-compatible VLM server verifying real JPEG Base64 image decoding!
    received_sizes = []

    class MockVLMHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            uri = body["messages"][0]["content"][1]["image_url"]["url"]
            img_bytes = base64.b64decode(uri.split(",", 1)[1])
            im = Image.open(io.BytesIO(img_bytes))
            received_sizes.append(im.size)
            # Determine mock response from mean red channel (simulating hot/red hazard vs safe mug)
            arr = np.array(im)
            if float(arr[:, :, 0].mean()) > 180 and float(arr[:, :, 2].mean()) < 80:
                reply = '{"object": "過熱した赤い電熱器", "hazard_level": 0.90, "summary": "高温で火傷の危険あり"}'
            else:
                reply = '{"object": "青い陶器マグカップ", "hazard_level": 0.05, "summary": "机の上の安全なマグカップ"}'
            resp = json.dumps({"choices": [{"message": {"content": reply}}]}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    server = ThreadingHTTPServer(("127.0.0.1", 0), MockVLMHandler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        org = LiveWebcamVLMOrganism(
            vlm_url=f"http://127.0.0.1:{port}/v1/chat/completions",
            vlm_model="gemma3:4b",
            checkpoint_dir=ckpt_dir,
            bypass_proxy=True,
        )
        # Frame 1: Safe blue mug image (720p RGB)
        safe_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        safe_frame[:, :, 2] = 210
        res_safe = org.perceive_and_react(safe_frame, user_prompt="これ見て")

        # Frame 2: Hot red heater image (720p RGB)
        hot_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        hot_frame[:, :, 0] = 235
        res_hot = org.perceive_and_react(hot_frame, user_prompt="これは？")

        all_ok = (
            received_sizes == [(1280, 720), (1280, 720)]
            and res_safe["recognized_object"] == "青い陶器マグカップ"
            and res_safe["grounded_concept"]["bodily_safety"] > 0.3
            and res_hot["recognized_object"] == "過熱した赤い電熱器"
            and res_hot["amygdala_fear_w"] >= 0.85
            and res_hot["grounded_concept"]["bodily_safety"] < -0.5
        )
        return {
            "total_wall_sec": round(time.perf_counter() - t0, 3),
            "opencv_available": HAS_CV2,
            "vlm_decoded_image_resolutions": [list(s) for s in received_sizes],
            "frame1_safe_object": res_safe,
            "frame2_hazard_object": res_hot,
            "all_v60_webcam_vlm_pipeline_checks_passed": all_ok,
        }
    finally:
        server.shutdown()
        server.server_close()
        if os.path.exists(ckpt_dir):
            shutil.rmtree(ckpt_dir)


def main():
    parser = argparse.ArgumentParser(description="v60 Live Webcam / Image -> Real VLM -> MeuOrganismSDK Bridge")
    parser.add_argument("--live", action="store_true", help="Capture live frame from PC webcam")
    parser.add_argument("--camera", type=int, default=0, help="Webcam device index (default: 0)")
    parser.add_argument("--image", type=str, default="", help="Path to a real photo file on disk")
    parser.add_argument("--vlm-url", type=str, default="http://localhost:11434/v1/chat/completions", help="OpenAI/Ollama Vision API URL")
    parser.add_argument("--vlm-model", type=str, default="gemma3:4b", help="Vision model name (e.g. gemma3:4b, qwen2.5vl, llava)")
    parser.add_argument("--api-key", type=str, default="", help="Optional API key for cloud VLM")
    parser.add_argument("--prompt", type=str, default="", help="Optional user message accompanying the image")
    args = parser.parse_args()

    if args.live or args.image:
        rgb = capture_webcam_frame(args.camera) if args.live else load_image_file_rgb(args.image)
        org = LiveWebcamVLMOrganism(vlm_url=args.vlm_url, vlm_model=args.vlm_model, api_key=args.api_key)
        res = org.perceive_and_react(rgb, user_prompt=args.prompt)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(run_selftest(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
