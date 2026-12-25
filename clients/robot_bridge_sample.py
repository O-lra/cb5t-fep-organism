"""
Companion Pet Robot Hardware Bridge Template (v21.2):
Zero third-party dependencies (Python stdlib only) — runs on Raspberry Pi 5, Jetson Orin Nano,
or a host PC bridged over serial/Wi-Fi to an ESP32 desk-pet robot.

Connects ONLY to the shared embodiment-agnostic `/api/v1/*` contract:
  - GET  /api/v1/state      -> drives 2-axis Pan/Tilt Servos + OLED eye expression + battery LED
  - POST /api/v1/touch      -> forwards capacitive head/back petting sensor events
  - POST /api/v1/audio_tone -> forwards mic loudness/pitch prosody
  - POST /api/v1/chat       -> forwards STT transcript & speaks grounded reply via TTS

Usage:
  python clients/robot_bridge_sample.py --url http://127.0.0.1:8785 --demo
  python clients/robot_bridge_sample.py --url http://127.0.0.1:8785 --poll-hz 2
"""

from __future__ import annotations
import argparse
import json
import sys
import time
import urllib.request
from typing import Any, Dict, Optional


class OrganismV1Client:
    """Thin HTTP client for the shared CB5T + FEP-AI /api/v1/* brain server."""

    def __init__(self, base_url: str = "http://127.0.0.1:8785"):
        self.base_url = base_url.rstrip("/")

    def get_state(self, timeout: float = 5.0) -> Dict[str, Any]:
        with urllib.request.urlopen(f"{self.base_url}/api/v1/state", timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: Dict[str, Any], timeout: float = 90.0) -> Dict[str, Any]:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def send_touch(self, zone: str = "head", intensity: float = 0.85, speaker_id: Optional[str] = None) -> Dict[str, Any]:
        return self._post("/api/v1/touch", {"zone": zone, "intensity": intensity, "speaker_id": speaker_id})

    def send_audio_tone(self, volume: float, pitch: float, roughness: float, speaker_id: Optional[str] = None) -> Dict[str, Any]:
        return self._post("/api/v1/audio_tone", {"volume": volume, "pitch": pitch, "roughness": roughness, "speaker_id": speaker_id})

    def select_speaker(self, speaker_id: str) -> Dict[str, Any]:
        return self._post("/api/v1/speaker", {"speaker_id": speaker_id})

    def chat(self, message: str, speaker_id: Optional[str] = None) -> Dict[str, Any]:
        return self._post("/api/v1/chat", {"message": message, "speaker_id": speaker_id})

    def sleep(self) -> Dict[str, Any]:
        return self._post("/api/v1/sleep", {})


class RobotHardwareDriver:
    """
    Replace these 3 methods with your physical actuators:
      - set_head_servos: PCA9685 / gpiozero AngularServo / ESP32 Serial ("PAN,TILT\\n")
      - render_oled_face: SSD1306 / ST7789 eye animation
      - speak_tts: VOICEVOX / Piper / OpenJTalk audio output
    """

    def set_head_servos(self, pan_01: float, tilt_01: float, yaw_deg: float, pitch_deg: float) -> None:
        # Map 0..1 -> standard 500..2500 us hobby servo pulse width
        pan_us = int(500 + pan_01 * 2000)
        tilt_us = int(500 + tilt_01 * 2000)
        print(f"  [SERVO] yaw={yaw_deg:+5.1f}deg (PWM {pan_us}us) | pitch={pitch_deg:+5.1f}deg (PWM {tilt_us}us)")

    def render_oled_face(self, expr: Dict[str, Any], thinking: bool) -> None:
        eyes = "( - _ - )" if expr["mood_label"] == "sleepy" else (
            "( > _ < )" if expr["mood_label"] == "cautious" else (
                "( ^ ᴗ ^ )" if expr["mood_label"] == "happy" else "( • ᴗ • )"
            )
        )
        badge = " [THINKING...]" if thinking else ""
        print(
            f"  [OLED ] {eyes}{badge} mood={expr['mood_label']} "
            f"ear_droop={expr['ear_droop']:.2f} tail_wag={expr['tail_wag']:.2f} batt={expr['battery']:.0f}%"
        )

    def speak_tts(self, text: str) -> None:
        print(f"  [TTS  ] 「{text}」")


def apply_state_to_robot(st: Dict[str, Any], drv: RobotHardwareDriver, last_speech: str) -> str:
    m = st["motor"]
    e = st["expression"]
    sp = st["speech"]
    drv.set_head_servos(m["servo_pan_01"], m["servo_tilt_01"], m["head_yaw_deg"], m["head_pitch_deg"])
    drv.render_oled_face(e, thinking=bool(sp.get("chat_in_flight")))
    txt = str(sp.get("text") or "")
    if txt and txt != last_speech:
        drv.speak_tts(txt)
        return txt
    return last_speech


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Companion Pet Robot Bridge for CB5T + FEP-AI /api/v1")
    ap.add_argument("--url", default="http://127.0.0.1:8785", help="Base URL of server_v5.py")
    ap.add_argument("--poll-hz", type=float, default=1.0, help="Continuous polling rate (Hz)")
    ap.add_argument("--demo", action="store_true", help="Run a one-shot hardware bridge dry-run demo")
    args = ap.parse_args()

    client = OrganismV1Client(args.url)
    drv = RobotHardwareDriver()

    if args.demo:
        print("=== [Robot Bridge Dry-Run Demo] ===")
        st = client.get_state()
        last = apply_state_to_robot(st, drv, "")
        print("-> Simulating capacitive head petting from '優しい人'...")
        res = client.send_touch(zone="head", intensity=0.9, speaker_id="優しい人")
        last = apply_state_to_robot(res["state"], drv, last)
        print("-> Switching speaker to '厳しい人' via face/voice ID...")
        res2 = client.select_speaker("厳しい人")
        apply_state_to_robot(res2["state"], drv, last)
        print("=== Demo OK ===")
        return

    print(f"Streaming /api/v1/state from {args.url} at {args.poll_hz} Hz (Ctrl+C to stop)...")
    last = ""
    interval = max(0.1, 1.0 / args.poll_hz)
    while True:
        st = client.get_state()
        last = apply_state_to_robot(st, drv, last)
        time.sleep(interval)


if __name__ == "__main__":
    main()
