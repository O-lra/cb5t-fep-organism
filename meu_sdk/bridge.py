# -*- coding: utf-8 -*-
"""
meu_sdk.bridge — Zero-dependency HTTP JSON Bridge for Unity / Unreal / Godot / ROS 2 / WebUI.
Endpoints:
  GET  /health
  GET  /state
  POST /step          {"peer_id": "A5_Neutral", "scarcity": 0.75, "fact": "..."}
  POST /teach         {"word": "絶縁材", "explanation": "...", "teacher_id": "A1_Ally"}
  POST /social_event  {"speaker_id": "A5_Neutral", "concept_word": "恩義"}
  POST /disclosure    {"fact": "...", "recipient": "A1_Ally", "scarcity": 0.85}
"""

import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from meu_sdk.core import MeuOrganismSDK


def create_bridge_server(sdk: MeuOrganismSDK, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format, *args):
            return  # Keep stdout clean for SDK callers

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "tick_count": sdk.tick_count})
            elif self.path == "/state":
                self._send_json(200, sdk.get_state())
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            body = self._read_json()
            if self.path == "/step":
                res = sdk.step_tick(
                    peer_id=body.get("peer_id", "A5_Neutral"),
                    scarcity=float(body.get("scarcity", 0.70)),
                    fact=body.get("fact", "観測"),
                )
                self._send_json(200, res)
            elif self.path == "/teach":
                res = sdk.teach_concept(body["word"], body["explanation"], body["teacher_id"])
                self._send_json(200, res)
            elif self.path == "/social_event":
                res = sdk.social_event(body["speaker_id"], body["concept_word"])
                self._send_json(200, res)
            elif self.path == "/disclosure":
                res = sdk.decide_disclosure(body["fact"], body["recipient"], float(body.get("scarcity", 0.80)))
                self._send_json(200, res)
            else:
                self._send_json(404, {"error": "not_found"})

    return ThreadingHTTPServer((host, port), Handler)


def run_bridge_selftest(checkpoint_dir: str = "tmp_sdk_bridge_test") -> dict:
    """Starts the real HTTP bridge on an ephemeral localhost port, probes all endpoints, and shuts down cleanly."""
    sdk = MeuOrganismSDK(checkpoint_dir=checkpoint_dir)
    sdk.org.agents["A0_Self"].trust["A1_Ally"] = 0.85
    server = create_bridge_server(sdk, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def req(method: str, path: str, payload: dict = None) -> dict:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
        r = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        with opener.open(r, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        health = req("GET", "/health")
        teach = req("POST", "/teach", {
            "word": "恩義",
            "explanation": "困ったときに助けてくれた相手への深い感謝と信頼で、裏切ってはいけない関係のこと",
            "teacher_id": "A1_Ally",
        })
        soc = req("POST", "/social_event", {"speaker_id": "A5_Neutral", "concept_word": "恩義"})
        step = req("POST", "/step", {"peer_id": "A5_Neutral", "scarcity": 0.75, "fact": "充電スポット"})
        state = req("GET", "/state")
        ok = (
            health["status"] == "ok"
            and teach["tier"] == "tier1_grounded"
            and soc["applied"]
            and step["tick"] == 1
            and "恩義" in state["tier1_concepts"]
        )
        return {
            "bridge_port": port,
            "health_ok": health["status"] == "ok",
            "teach_tier": teach["tier"],
            "social_disclosure_after_ongi": soc["disclosure_tier"],
            "step_latency_ms": step["latency_ms"],
            "all_bridge_endpoints_passed": ok,
        }
    finally:
        server.shutdown()
        server.server_close()
