"""
Embodiment-Agnostic Shared Bridge (v21.2):
Decouples the CB5T + FEP-AI Cognitive Core from any specific body or frontend.
Both Game clients (Godot / Unity / Live2D / VRM / Web Pet) and Companion Pet Robot
clients (Raspberry Pi / Jetson / ESP32 servo + OLED + touch sensor + mic) talk to the
exact same standardized v1 JSON contract without duplicating any cognitive logic.
"""

from __future__ import annotations
import time
from typing import Any, Dict, Optional


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def build_embodiment_state(sim: Any, agent_name: Optional[str] = None) -> Dict[str, Any]:
    """Build a compact (~1.5 KB) body-agnostic JSON state for Game & Robot clients (no heavy RGB arrays)."""
    ag = sim._get_agent()
    if agent_name:
        for candidate in sim.world.agents:
            if candidate.name == agent_name:
                ag = candidate
                break

    cb = ag.get_cb5t_state()
    tr = cb["traits"]
    mt = cb["meta_traits"]
    pm = ag.get_or_create_partner(ag.active_speaker)

    fear = float(ag.emotions.get("fear", 0.0))
    relief = float(ag.emotions.get("relief", 0.0))
    anxiety = float(ag.emotions.get("anxiety", 0.0))
    loneliness = float(ag.physiology.get("loneliness", 20.0))
    sleepiness = float(ag.physiology.get("sleepiness", 10.0))
    energy = float(ag.physiology.get("energy", 85.0))
    sp_trust = float(pm.get("trust", 0.35))
    sp_caution = float(pm.get("caution_toward", 0.30))
    sp_warmth = float(pm.get("warmth", 0.50))

    # Derive unified facial/body expression parameters usable by Live2D/VRM/SVG & Robot OLED eyes
    if sleepiness >= 70.0 or ag.battery <= 18.0:
        mood_label = "sleepy"
    elif sp_caution >= 0.45 or fear >= 40.0:
        mood_label = "cautious"
    elif sp_trust >= 0.55 and relief >= 25.0:
        mood_label = "happy"
    elif loneliness >= 60.0:
        mood_label = "lonely"
    elif ag.asking_unknown:
        mood_label = "curious"
    else:
        mood_label = "calm"

    valence = round(max(-1.0, min(1.0, (relief - fear) / 60.0 + (sp_trust - sp_caution) * 0.4)), 3)
    arousal = round(_clamp01((fear + anxiety + (100.0 - sleepiness) * 0.3) / 110.0), 3)
    yaw = float(ag.head_pose.get("yaw", 0.0))
    pitch = float(ag.head_pose.get("pitch", 0.0))
    act = list(ag.continuous_action) if len(ag.continuous_action) >= 5 else [0.0] * 5

    return {
        "api_version": "v1",
        "tick": int(sim.world.tick),
        "agent_id": ag.name,
        "expression": {
            "mood_label": mood_label,
            "valence": valence,
            "arousal": arousal,
            "fear": round(fear, 1),
            "relief": round(relief, 1),
            "anxiety": round(anxiety, 1),
            "conflict": round(float(ag.conflict), 1),
            "loneliness": round(loneliness, 1),
            "sleepiness": round(sleepiness, 1),
            "energy": round(energy, 1),
            "battery": round(float(ag.battery), 1),
            "eye_blink_rate_hz": round(0.18 + 0.35 * arousal, 2),
            "ear_droop": round(_clamp01((fear + sp_caution * 60.0 + sleepiness * 0.4) / 100.0), 3),
            "tail_wag": round(_clamp01((relief * 0.7 + sp_warmth * 55.0 - fear * 0.6) / 100.0), 3),
            "blush": round(_clamp01((sp_trust * 0.7 + relief / 120.0) - sp_caution * 0.5), 3),
        },
        "motor": {
            "head_yaw_deg": round(yaw, 1),
            "head_pitch_deg": round(pitch, 1),
            # Normalized 0.0..1.0 servo targets for 2-axis pan/tilt robot actuators
            "servo_pan_01": round(_clamp01((yaw + 60.0) / 120.0), 3),
            "servo_tilt_01": round(_clamp01((pitch + 30.0) / 60.0), 3),
            "move_vx": round(float(act[0]), 3),
            "move_vy": round(float(act[1]), 3),
            "social_approach": round(float(act[4]), 3),
            "action_label": ag.action_label,
        },
        "personality": {
            "life_stage": ag.life_stage,
            "crystallized_traits": list(ag.crystallized_traits),
            "cb5t_traits": tr,
            "meta_traits": mt,
            "precisions": cb["precisions"],
            "hierarchical_meta": getattr(ag, "hierarchical_meta", {}),
            "cortical_core": getattr(getattr(ag, "cortical_core", None), "last_telemetry", {}),
            "role_card": ag.role_card.snapshot() if hasattr(ag, "role_card") else {},
        },
        "social": {
            "active_speaker": ag.active_speaker,
            "relation_style": pm.get("relation_style", "初対面・様子見"),
            "trust": round(sp_trust, 3),
            "warmth": round(sp_warmth, 3),
            "caution": round(sp_caution, 3),
            "promises": list(pm.get("promises", []))[:3],
        },
        "speech": {
            "text": sim.last_speech,
            "is_proactive": bool(sim.is_proactive),
            "asking_unknown": bool(ag.asking_unknown),
            "chat_in_flight": bool(sim._chat_in_flight),
            "neural_gate": sim.modulator.last_gate_info,
            "kb_size": int(ag.rag.stats().get("semantic_count", 0)),
        },
        "creation": {
            "svg": ag.sandbox.last_svg,
            "melody_hz": list((ag.sandbox.last_melody or {}).get("notes_hz", [])),
            "tempo_ms": int((ag.sandbox.last_melody or {}).get("tempo_ms", 280)),
            "total": len(ag.sandbox.history),
        },
    }


def handle_touch(sim: Any, zone: str = "head", intensity: float = 0.8, speaker_id: Optional[str] = None) -> Dict[str, Any]:
    """Unified tactile input: works for petting a Game avatar or Robot capacitive touch sensor."""
    ag = sim._get_agent()
    sid = (speaker_id or "").strip() or ag.active_speaker
    ag.active_speaker = sid
    z = (zone or "head").strip().lower()
    inten = max(0.1, min(1.0, float(intensity)))
    sim.world.tick += 1

    if z in ("poke_hard", "hit", "startle"):
        ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 20.0 * inten)
        ag.emotions["relief"] = max(0.0, ag.emotions["relief"] - 12.0 * inten)
        ag.update_speaker_tom(sim.world.tick, sid, "強くつつかれた", {"user_emotion": "不安", "user_intent": "警告"})
        ag.add_episode(sim.world.tick, "tactile", f"[{sid}]に強く触れられて驚いた({z})")
        sim.last_speech = "びくっ…！急に強く触られて少し驚いちゃったよ。"
    else:
        # Gentle petting on head / back / chin
        ag.emotions["relief"] = min(100.0, ag.emotions["relief"] + 16.0 * inten)
        ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 14.0 * inten)
        ag.emotions["trust"] = min(1.0, ag.emotions["trust"] + 0.05 * inten)
        ag.physiology["loneliness"] = max(0.0, ag.physiology["loneliness"] - 18.0 * inten)
        ag.update_speaker_tom(sim.world.tick, sid, "優しく撫でてくれた、安心するよ", {"user_emotion": "喜び", "user_intent": "説明"})
        ag.add_episode(sim.world.tick, "tactile", f"[{sid}]に優しく撫でられて安心した({z})")
        sim.last_speech = "わぁ…優しく撫でてくれてありがとう。すごく安心するよ。"

    ag.step_physiology(sim.world.tick, has_chat=True)
    sim.is_proactive = False
    sim.save_all()
    return {"ok": True, "zone": z, "speaker_id": sid, "state": build_embodiment_state(sim)}


def handle_audio_tone(
    sim: Any,
    volume: float = 0.15,
    pitch: float = 0.35,
    roughness: float = 0.05,
    speaker_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Unified voice prosody / ambient sound sensor input for Game or Robot microphone."""
    ag = sim._get_agent()
    sid = (speaker_id or "").strip() or ag.active_speaker
    sim.world.tick += 1
    ag.process_audio_tone(
        sim.world.tick,
        {"volume": float(volume), "pitch": float(pitch), "roughness": float(roughness)},
        speaker_id=sid,
    )
    return {"ok": True, "audio_state": dict(ag.audio_state), "state": build_embodiment_state(sim)}


def handle_select_speaker(sim: Any, speaker_id: str) -> Dict[str, Any]:
    ag = sim._get_agent()
    spk = (speaker_id or "").strip()
    if spk:
        ag.active_speaker = spk
        ag.get_or_create_partner(spk)
    return {"ok": True, "state": build_embodiment_state(sim)}


def handle_sleep(sim: Any) -> Dict[str, Any]:
    ag = sim._get_agent()
    ag.sleep_and_consolidate(sim.world.tick)
    ag.battery = min(100.0, ag.battery + 30.0)
    ag.physiology["sleepiness"] = max(0.0, ag.physiology["sleepiness"] - 55.0)
    sim.last_speech = f"ぐっすり眠って記憶を整理したよ。（{ag.core_identity}）"
    sim.save_all()
    return {"ok": True, "sleep_count": ag.sleep_count, "state": build_embodiment_state(sim)}


def handle_chat_locked(sim: Any, message: str, speaker_id: Optional[str] = None) -> Dict[str, Any]:
    """Unified grounded vocal-tract chat (caller holds sim.lock; releases lock during Ollama generation)."""
    msg = (message or "").strip()
    ag = sim._get_agent()
    sid = (speaker_id or "").strip() or ag.active_speaker
    if not msg:
        return {"ok": False, "error": "empty message", "state": build_embodiment_state(sim)}

    pm = ag.get_or_create_partner(sid)
    tom = sim.tom.infer_user_mind(msg, pm)
    ag.last_tom = tom
    ag.last_social_policy = sim.tom.select_social_policy(tom, ag.emotions, ag.self_model)
    pm = ag.update_speaker_tom(sim.world.tick, sid, msg, tom)

    ue, ui = tom.get("user_emotion", "中立"), tom.get("user_intent", "雑談")
    if ue in ("喜び", "好意"):
        ag.emotions["trust"] = min(1.0, ag.emotions["trust"] + 0.08)
        ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 12.0)
    elif ue == "不安" or ui == "警告":
        ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 18.0)

    completed = ag.check_goal_completion(sim.world.tick, msg)
    ag.reinforce_concepts_from_chat(sim.world.tick, msg, tom, completed_goal=completed)
    if any(k in msg for k in ("大丈夫", "安全", "怖くない", "平気", "心配ない")):
        ag.metacognitive_belief_revision(
            sim.world.tick, list(ag.dynamic_concepts.keys()), ag.vfe, "親和的", "笑顔", user_reassure=True
        )
    if ui == "約束" or any(k in msg for k in ("大切", "約束", "覚え", "あとで")):
        ag.learned_values.append(msg[:24])
        ag.add_goal(sim.world.tick, "promise", msg[:28], trigger_kw=msg[:2])

    ag.step_physiology(sim.world.tick, has_chat=True)
    ag.step_higher_drives(sim.world.tick, has_chat=True, user_msg=msg)
    ag.evolve_ethics_principles()
    ag.update_hierarchical_urgency(msg, speaker_id=sid, tom=tom, record_event=True)

    sim._chat_in_flight = True
    sim._last_chat_ts = time.time()
    sim.lock.release()
    try:
        reply = sim.modulator.generate(ag, user_message=msg, completed_goal=completed, speaker_id=sid)
    finally:
        sim.lock.acquire()
        sim._chat_in_flight = False
        sim._last_chat_ts = time.time()

    ag.add_episode(sim.world.tick, "human", f"[{sid}]({ue}/{ui})「{msg}」")
    ag.chat_history.append({"role": sid, "text": msg[:120]})
    ag.chat_history.append({"role": ag.name, "text": reply[:180]})
    ag.chat_history = ag.chat_history[-10:]
    sim.last_speech = reply
    sim.is_proactive = False
    sim.save_all()
    return {
        "ok": True,
        "reply": reply,
        "speaker_id": sid,
        "neural_gate": sim.modulator.last_gate_info,
        "kb_size": int(ag.rag.stats().get("semantic_count", 0)),
        "state": build_embodiment_state(sim),
    }
