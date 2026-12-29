"""
HTTP Server v5 (Port 8769):
Goal Completion + Sleep/Dream Replay + Epistemic Questioning + Multi-Agent Inner Council.
"""

from __future__ import annotations
import base64
import json
import math
import os
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from world_model_v5 import FEPAgentCoreV5, SLOT2_MEANINGS
from vlm_perceptor_v5 import VLMPerceptorV5
from social_tom_v5 import SocialToMEngineV5, SOCIAL_POLICY_JP
from llm_modulator_v5 import GroundedLLMModulatorV5
from organism_bridge_v21 import (
    build_embodiment_state,
    handle_audio_tone,
    handle_chat_locked,
    handle_select_speaker,
    handle_sleep,
    handle_touch,
)
from spot_quadruped_sim_v24 import SpotQuadrupedPeripheralV24
from trpg_role_inference_v24 import TRPGSessionV24
from universal_trpg_player_v25 import PRESET_TEMPLATES, UniversalTRPGPlayerV25
from spatial_3d_drone_v26 import Spatial3DVoxelGroundingV26


BASE_DIR = Path(__file__).resolve().parent
MEM_DIR = BASE_DIR / "memories_v24_trpg"
MEM_DIR.mkdir(exist_ok=True)
HOST = "127.0.0.1"
PORT = 8789
API_CALL_TIMESTAMPS: list[float] = []


def allow_remote_call(priority: str = "background") -> bool:
    now = time.time()
    API_CALL_TIMESTAMPS[:] = [t for t in API_CALL_TIMESTAMPS if now - t < 60.0]
    limit = 14 if priority == "user" else 11
    if len(API_CALL_TIMESTAMPS) >= limit:
        return False
    API_CALL_TIMESTAMPS.append(now)
    return True


def draw_dot(buf: np.ndarray, cx: float, cy: float, rgb: Tuple[float, float, float], rad: int = 1, alpha: float = 1.0):
    ix, iy = int(round(cx)), int(round(cy))
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            px, py = ix + dx, iy + dy
            if 0 <= px < 32 and 0 <= py < 32:
                buf[py, px] = np.clip(buf[py, px] + np.array(rgb, dtype=np.float32) * alpha, 0.0, 1.0)


class WorldV5:
    def __init__(self):
        self.tick = 0
        # Distinct initial temperaments for genuine multi-agent council debates!
        self.agents = [
            FEPAgentCoreV5("A", 11.0, 12.0, caution=0.35, sociability=0.55),  # Bold/Curious
            FEPAgentCoreV5("B", 18.0, 12.0, caution=0.72, sociability=0.45),  # Cautious
            FEPAgentCoreV5("C", 11.0, 20.0, caution=0.48, sociability=0.75),  # Social/Empathetic
            FEPAgentCoreV5("D", 19.0, 20.0, caution=0.52, sociability=0.50),  # Observer
        ]
        self.danger = [7.0, 7.0, 0.44, 0.34]
        self.safe_zone = (25.0, 25.0)
        self.charge_zone = (5.0, 26.0)  # Step 6: Physical Charging Dock for embodied battery homeostasis
        self.wall = (15.5, 9.0, 22.0)  # Vertical obstacle wall at x=15.5, y in [9.0, 22.0]
        self.council_log: list[str] = []

    def has_line_of_sight(self, x1: float, y1: float, x2: float, y2: float) -> bool:
        wx, wy1, wy2 = self.wall
        if (x1 - wx) * (x2 - wx) >= 0:
            return True
        t = (wx - x1) / ((x2 - x1) + 1e-8)
        y_hit = y1 + t * (y2 - y1)
        return not (wy1 <= y_hit <= wy2)

    def sense_egocentric(self, ag: FEPAgentCoreV5) -> np.ndarray:
        buf = np.full((32, 32, 3), 0.02, dtype=np.float32)
        wx, wy1, wy2 = self.wall
        for wy in range(int(wy1), int(wy2) + 1):
            px, py = int(round(16 + (wx - ag.x))), int(round(16 + (wy - ag.y)))
            if 0 <= px < 32 and 0 <= py < 32:
                buf[py, px] = np.array([0.45, 0.48, 0.55], dtype=np.float32)
        if math.hypot(self.safe_zone[0] - ag.x, self.safe_zone[1] - ag.y) < 10.0 and self.has_line_of_sight(ag.x, ag.y, self.safe_zone[0], self.safe_zone[1]):
            draw_dot(buf, 16 + (self.safe_zone[0] - ag.x), 16 + (self.safe_zone[1] - ag.y), (0.15, 0.45, 0.95), 3, 0.55)
        if math.hypot(self.charge_zone[0] - ag.x, self.charge_zone[1] - ag.y) < 12.0 and self.has_line_of_sight(ag.x, ag.y, self.charge_zone[0], self.charge_zone[1]):
            draw_dot(buf, 16 + (self.charge_zone[0] - ag.x), 16 + (self.charge_zone[1] - ag.y), (0.15, 0.92, 0.45), 2, 0.85)
        if math.hypot(self.danger[0] - ag.x, self.danger[1] - ag.y) < 10.5 and self.has_line_of_sight(ag.x, ag.y, self.danger[0], self.danger[1]):
            draw_dot(buf, 16 + (self.danger[0] - ag.x), 16 + (self.danger[1] - ag.y), (1.0, 0.15, 0.2), 1, 1.0)
        draw_dot(buf, 16, 16, (1.0, 1.0, 1.0), 1, 1.0)
        return buf

    def step(self):
        self.tick += 1
        self.danger[0] += self.danger[2]
        self.danger[1] += self.danger[3]
        if self.danger[0] < 3 or self.danger[0] > 28:
            self.danger[2] *= -1
        if self.danger[1] < 3 or self.danger[1] > 28:
            self.danger[3] *= -1
        for ag in self.agents:
            ag.hunger = min(100.0, ag.hunger + 0.16)
            ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 1.5)
            ag.emotions["relief"] = max(0.0, ag.emotions["relief"] - 2.2)
            d_danger = math.hypot(self.danger[0] - ag.x, self.danger[1] - ag.y)
            d_safe = math.hypot(self.safe_zone[0] - ag.x, self.safe_zone[1] - ag.y)
            los_danger = self.has_line_of_sight(ag.x, ag.y, self.danger[0], self.danger[1])
            los_safe = self.has_line_of_sight(ag.x, ag.y, self.safe_zone[0], self.safe_zone[1])
            sees_danger = d_danger < 10.0 and los_danger
            sees_safe = d_safe < 10.0 and los_safe
            ag.update_spatial_memory(self.tick, "赤の危険", self.danger[0], self.danger[1], sees_danger, -0.8)
            ag.update_spatial_memory(self.tick, "安全地帯", self.safe_zone[0], self.safe_zone[1], sees_safe, 0.85)
            remembers_danger_behind_wall = (not sees_danger) and ag.spatial_memory.get("赤の危険", {}).get("occluded", False)
            if d_danger < 2.2:
                ag.hp = max(10.0, ag.hp - 12.0)
                ag.emotions["fear"] = 100.0
                ag.add_episode(self.tick, "hurt", "赤と接触し被弾")
            if d_safe < 3.4:
                ag.hp = min(100.0, ag.hp + 0.7)
                ag.emotions["relief"] = min(100.0, ag.emotions["relief"] + 15.0)
            s2 = "danger" if sees_danger else ("relief" if ag.emotions["relief"] > 20 else "safe")
            ag.active_slots = ("now", s2, "flee" if sees_danger else "approach")
            ag.last_utterance = (ag.lex1.pick_token("now"), ag.lex2.pick_token(s2), ag.lex3.pick_token(ag.active_slots[2]))
            # Reward accurate lexical naming of current state (positive reinforcement for truthful symbol grounding)
            ag.lex2.reinforce(s2, ag.last_utterance[1], 0.5)
            ag.train_visual_step(self.sense_egocentric(ag), s2)
            # v22 2-Layer Hierarchical MPPI (NO hard-coded 38% if-rule! Charger pull vs Bond pull compete inside MPPI)
            d_charge = math.hypot(self.charge_zone[0] - ag.x, self.charge_zone[1] - ag.y)
            at_charger = d_charge < 3.2
            tx, ty = self.charge_zone
            if (ag.x > self.wall[0] + 0.5) and (self.wall[1] - 1.0 <= ag.y <= self.wall[2] + 1.0):
                tx, ty = self.wall[0], self.wall[2] + 3.0
            c_norm = math.hypot(tx - ag.x, ty - ag.y) + 1e-6
            charger_dir = ((tx - ag.x) / c_norm, (ty - ag.y) / c_norm) if not at_charger else (0.0, 0.0)
            if ag.prev_mu is not None:
                ag.rollout_future(ag.prev_mu, horizon=3, num_samples=20, charger_dir=charger_dir, record_meta=True)
            ag.decay_hierarchical_urgency(rate=0.96)
            vx, vy = ag.continuous_action[0], ag.continuous_action[1]
            if sees_danger or remembers_danger_behind_wall:
                ang = math.atan2(self.safe_zone[1] - ag.y, self.safe_zone[0] - ag.x)
                vx = 0.55 * math.cos(ang) + 0.45 * vx
                vy = 0.55 * math.sin(ang) + 0.45 * vy
            nx = float(np.clip(ag.x + vx * 0.65, 2.0, 29.0))
            ny = float(np.clip(ag.y + vy * 0.65, 2.0, 29.0))
            # Physical wall collision guard
            if abs(nx - self.wall[0]) < 0.9 and (self.wall[1] <= ny <= self.wall[2]):
                nx = ag.x
            speed = math.hypot(nx - ag.x, ny - ag.y)
            ag.x, ag.y = nx, ny
            ag.step_embodied_battery(speed, at_charger=at_charger)


class SimStateV5:
    def __init__(self):
        self.lock = threading.Lock()
        self.world = WorldV5()
        self.spot = SpotQuadrupedPeripheralV24()
        self.last_spot_phys: Dict[str, Any] = self.spot.step_physics(0.0, 0.0, 0.0)
        self.last_spot_fb: Dict[str, Any] = {"spatial_vfe": 0.0, "error_vec": [0.0, 0.0, 0.0], "contact": False, "discovered_obstacle_cells": 0, "total_collisions": 0}
        self.vlm = VLMPerceptorV5()
        self.tom = SocialToMEngineV5()
        self.modulator = GroundedLLMModulatorV5()
        self.selected = "A"
        self.camera_mode = True
        self.last_cam_obs = None
        for ag in self.world.agents:
            ag.load_memory(MEM_DIR / f"memory_{ag.name}.json")
        for _ in range(4):
            self.world.step()
        self.last_speech = "準備できたよ。周囲を観察しているところ。" if self.modulator.backend == "ollama" else self.modulator.generate(self._get_agent())
        self.is_proactive = False
        self.last_client_ts = 0.0
        self.auto_ticks = 0
        self._llm_busy = False
        self._chat_in_flight = False
        self._last_chat_ts = 0.0
        self._active_tab_id: str | None = None
        self._active_tab_ts = 0.0
        self._vlm_busy = False
        self._reflect_busy = False
        self._last_vlm_ts = time.time() - 75.0  # Delay first heavy CPU VLM image encode by 45s after startup
        self._last_snapshot_bytes: bytes = b"{}"
        self.day_phase = "朝"
        self.world_event = "穏やかな朝"
        self.peer_chat_log: list[str] = []
        self.world.council_log = self.modulator.run_council_debate(self.world.agents, "初期環境を観察中。")
        # Pre-warm 768d neural gate prototypes once at startup so first user chat has zero cold-init wait
        try:
            from neural_gates_v21 import get_neural_gates
            get_neural_gates()._ensure_ready()
        except Exception:
            pass
        self.trpg = TRPGSessionV24(self)
        self.player = UniversalTRPGPlayerV25(self)
        self.spatial_3d = Spatial3DVoxelGroundingV26()
        self._refresh_snapshot_cache()
        threading.Thread(target=self._autonomous_life_loop, daemon=True).start()

    def _refresh_snapshot_cache(self) -> bytes:
        data = self.snapshot()
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._last_snapshot_bytes = raw
        return raw

    def _bg_analyze_vlm(self, z8: list[float], jpeg_b64: str, obs_np: np.ndarray):
        if self._vlm_busy or self._chat_in_flight or self._llm_busy or (time.time() - self._last_chat_ts < 45.0):
            return
        self._vlm_busy = True
        try:
            res = self.vlm.analyze(z8, jpeg_b64, call_remote=True)
            if res.get("backend") in ("ollama-vlm", "gemini-vlm", "openai-vlm"):
                with self.lock:
                    ag = self._get_agent()
                    ag.process_vlm_camera(self.world.tick, res, obs_np)
        finally:
            self._vlm_busy = False

    def _bg_generate_speech(self, ask_unknown: bool = False, proactive_goal: str | None = None, is_proactive: bool = False):
        # On CPU Ollama (-np 1), keep single slot 100% free for interactive user chat unless ENABLE_BG_OLLAMA=1
        if self.modulator.backend == "ollama" and os.getenv("ENABLE_BG_OLLAMA") != "1":
            return
        if self._llm_busy or self._chat_in_flight or (time.time() - self._last_chat_ts < 45.0):
            return
        self._llm_busy = True
        try:
            with self.lock:
                ag = self._get_agent()
            txt = self.modulator.generate(ag, ask_unknown=ask_unknown, proactive_goal=proactive_goal)
            with self.lock:
                self.last_speech = txt
                self.is_proactive = is_proactive
                self._refresh_snapshot_cache()
        finally:
            self._llm_busy = False

    def _bg_deep_reflection(self, topic: str):
        if self.modulator.backend == "ollama" and os.getenv("ENABLE_BG_OLLAMA") != "1":
            return
        if self._reflect_busy or self._llm_busy or self._chat_in_flight or (time.time() - self._last_chat_ts < 25.0):
            return
        self._reflect_busy = True
        try:
            with self.lock:
                ag = self._get_agent()
                peer = self.world.agents[1] if ag.name == "A" else self.world.agents[0]
            dlg = self.modulator.generate_deep_peer_dialogue(ag, peer, topic)
            nar = self.modulator.reflect_narrative_and_ethics(ag)
            with self.lock:
                if dlg:
                    self.peer_chat_log.insert(0, f"#{self.world.tick}[Ollama深層対話] {dlg}")
                    self.peer_chat_log = self.peer_chat_log[:8]
                if nar:
                    ag.narrative_identity = nar
                    ag.ethics_principles[0] = nar[:48]
        finally:
            self._reflect_busy = False

    def _autonomous_life_loop(self):
        """24/7 autonomous living & growing loop even when the user is away or browser is closed."""
        while True:
            time.sleep(2.5)
            if self._chat_in_flight or time.time() - self.last_client_ts < 3.5:
                continue
            trigger_speech = False
            with self.lock:
                self.auto_ticks += 1
                self.world.step()
                phases = ["朝", "昼", "夕方", "夜"]
                self.day_phase = phases[(self.world.tick // 25) % 4]
                mystery_items = [("光る石", 0.35), ("青い実", 0.55), ("古い木箱", 0.10), ("未知の音", -0.35), ("暖かい焚き火", 0.65)]
                item_name, item_val = mystery_items[(self.world.tick // 20) % len(mystery_items)]
                self.world_event = f"{self.day_phase}・空間に「{item_name}」が出現"
                if self.auto_ticks % 8 == 0:
                    ag_sel = self._get_agent()
                    ag_sel.register_dynamic_concepts(self.world.tick, [item_name], item_val, ag_sel.prev_mu or [0.1] * 32, affect_note=f"{self.day_phase}の自律探索で発見")
                    ag_sel.causal_graph.record_transition(self.world.tick, item_name, ag_sel.action_label, max(0.0, item_val * 12.0), max(0.0, -item_val * 12.0), -1.5 if item_val > 0 else 2.5)
                    ag_sel.induce_causal_rules()

                # Genuine autonomous peer dialogue when agents cross paths
                for i, a1 in enumerate(self.world.agents):
                    for a2 in self.world.agents[i + 1 :]:
                        if math.hypot(a1.x - a2.x, a1.y - a2.y) < 5.5:
                            a1.emotions["trust"] = min(1.0, a1.emotions["trust"] + 0.005)
                            a2.emotions["trust"] = min(1.0, a2.emotions["trust"] + 0.005)
                            if self.world.tick % 9 == 0:
                                transfer_note = a1.share_knowledge_with_peer(a2, self.world.tick)
                                tone1 = "少し安心したよ" if a1.emotions["relief"] >= a1.emotions["fear"] else "ちょっと警戒してるんだ"
                                tone2 = "私も落ち着いて見てるよ" if a2.self_model["caution"] >= 0.55 else "一緒に確かめてみよう！"
                                extra = f" [{transfer_note}]" if transfer_note else ""
                                line = f"#{self.world.tick}[{self.day_phase}] {a1.name}→{a2.name}:「{item_name}を見て{tone1}」 / {a2.name}:「{tone2}」{extra}"
                                self.peer_chat_log.insert(0, line)
                                self.peer_chat_log = self.peer_chat_log[:8]
                                a1.add_episode(self.world.tick, "relief", f"仲間{a2.name}と「{item_name}」について語り合った")
                                a2.add_episode(self.world.tick, "relief", f"仲間{a1.name}の話を聞いて信頼が深まった")
                for ag in self.world.agents:
                    trig = ag.step_physiology(self.world.tick, has_chat=False, is_novel=(ag.vfe > 65.0))
                    created = ag.step_higher_drives(self.world.tick, has_chat=False)
                    if self.world.tick % 6 == 0:
                        ag.default_mode_wander(self.world.tick)
                    if ag.name == self.selected and trig == "auto_sleep":
                        self.last_speech = "眠気が限界になったので、自分で眠って夢で記憶を整理したよ。"
                        self.is_proactive = True
                    elif ag.name == self.selected and created:
                        self.last_speech = f"内発的な創作欲で、{created['summary']} 見てみて！"
                        self.is_proactive = True
                if self.auto_ticks % 12 == 0:
                    self.world.council_log = self.modulator.run_council_debate(self.world.agents, "自律生活で周囲を探索中。")
                    self.save_all()
                if self.auto_ticks % 18 == 0:
                    trigger_speech = True
                if self.auto_ticks % 28 == 0:
                    threading.Thread(target=self._bg_deep_reflection, args=(item_name,), daemon=True).start()
            if trigger_speech:
                threading.Thread(target=self._bg_generate_speech, daemon=True).start()

    def _get_agent(self) -> FEPAgentCoreV5:
        for a in self.world.agents:
            if a.name == self.selected:
                return a
        return self.world.agents[0]

    def save_all(self):
        for ag in self.world.agents:
            ag.save_memory(MEM_DIR / f"memory_{ag.name}.json")

    def step_spot(self, steps: int = 1) -> Dict[str, Any]:
        """Step Spot quadruped peripheral sim driven ONLY by Meu's motor-agnostic spatial intent."""
        ag = self._get_agent()
        mu0 = ag.prev_mu if ag.prev_mu is not None else [0.05] * 32
        for _ in range(max(1, min(10, int(steps)))):
            self.world.tick += 1
            cdir = self.spot.charger_direction() if not self.last_spot_phys.get("at_charger", False) else (0.0, 0.0)
            ag.rollout_future(mu0, horizon=3, num_samples=20, charger_dir=cdir, record_meta=True)
            ag.decay_hierarchical_urgency(rate=0.96)

            # Motor-agnostic spatial velocity intent + learned Spatial-VFE tangent obstacle avoidance (ZERO wall cheat!)
            vx, vy = float(ag.continuous_action[0]), float(ag.continuous_action[1])
            hm_dec = ag.hierarchical_meta.get("decision", "stay_normal")
            if hm_dec == "override_stay_for_bond":
                pdx, pdy = self.spot.partner_direction()
                vx, vy = 0.25 * pdx, 0.25 * pdy
            ax, ay = ag.spatial_grounding.avoidance_vector(self.spot.x, self.spot.y, intent_xy=(vx, vy))
            vx = float(np.clip(vx + 0.95 * ax, -1.0, 1.0))
            vy = float(np.clip(vy + 0.95 * ay, -1.0, 1.0))

            reverb = float(ag.cortical_core.last_telemetry.get("threat_reverberation", 0.0))
            crouch = min(1.0, ag.emotions["fear"] / 85.0 + reverb * 0.75 + (0.35 if hm_dec == "override_stay_for_bond" else 0.0))
            phys = self.spot.step_physics(vx, vy, crouch_01=crouch)
            fb = ag.step_spatial_feedback(
                tuple(phys["predicted_pos_3d"]),
                tuple(phys["actual_pos_3d"]),
                bool(phys["contact"]),
                had_external_push=bool(phys["had_external_push"]),
                prev_pos=tuple(phys["prev_pos_3d"]),
            )
            ag.step_embodied_battery(float(phys["speed_mps"]) * 0.32, at_charger=bool(phys["at_charger"]))
            self.last_spot_phys = phys
            self.last_spot_fb = fb
        return self.spot_snapshot()

    def spot_snapshot(self) -> Dict[str, Any]:
        ag = self._get_agent()
        emb = build_embodiment_state(self)
        return {
            "api_version": "v1-spot",
            "tick": int(self.world.tick),
            "dark_mode": bool(self.spot.dark_mode),
            "world_layout": self.spot.world_layout(),
            "spot_physics": self.last_spot_phys,
            "spatial_feedback": self.last_spot_fb,
            "obstacle_belief_grid": np.round(ag.spatial_grounding.obstacle_belief, 2).tolist(),
            "embodiment": emb,
        }

    def snapshot(self) -> Dict[str, Any]:
        ag = self._get_agent()
        obs_np = self.last_cam_obs if (self.camera_mode and self.last_cam_obs is not None) else self.world.sense_egocentric(ag)
        with torch.no_grad():
            x = torch.from_numpy(obs_np).permute(2, 0, 1).unsqueeze(0).float().to(ag.device)
            recon_t, _, _, _ = ag.vae(x)
            recon_np = recon_t[0].permute(1, 2, 0).cpu().numpy()
            cname = ag.active_replay_concept
            if cname and cname in ag.dynamic_concepts and "latent" in ag.dynamic_concepts[cname]:
                replay_np = ag.vae.decode_latent(ag.dynamic_concepts[cname]["latent"])
                replay_label = f"動的記憶「{cname}」"
            else:
                replay_np = ag.vae.reverse_replay_from_concept(SLOT2_MEANINGS.index(ag.active_slots[1]))
                replay_label = ag.active_slots[1]

        wbuf = np.full((32, 32, 3), 0.02, dtype=np.float32)
        wx, wy1, wy2 = self.world.wall
        for wy in range(int(wy1), int(wy2) + 1):
            wbuf[wy, int(round(wx))] = np.array([0.55, 0.60, 0.70], dtype=np.float32)
        draw_dot(wbuf, self.world.safe_zone[0], self.world.safe_zone[1], (0.15, 0.45, 0.95), 3, 0.55)
        draw_dot(wbuf, self.world.charge_zone[0], self.world.charge_zone[1], (0.15, 0.92, 0.45), 2, 0.85)
        draw_dot(wbuf, self.world.danger[0], self.world.danger[1], (1.0, 0.15, 0.2), 1, 1.0)
        for a in self.world.agents:
            draw_dot(wbuf, a.x, a.y, (1.0, 1.0, 1.0) if a.name == ag.name else (0.3, 0.85, 1.0), 1, 1.0)

        obs_disp = obs_np
        if obs_np.shape[0] != 64:
            obs_t = torch.from_numpy(obs_np).permute(2, 0, 1).unsqueeze(0).float()
            obs_disp = torch.nn.functional.interpolate(obs_t, size=(64, 64), mode="bilinear", align_corners=False)[0].permute(1, 2, 0).numpy()

        return {
            "tick": self.world.tick,
            "selected": ag.name,
            "llm_backend": self.modulator.backend,
            "vlm": ag.vlm_perception,
            "img_size": 64,
            "world_rgb": (np.clip(wbuf, 0, 1) * 255).astype(np.uint8).flatten().tolist(),
            "obs_rgb": (np.clip(obs_disp, 0, 1) * 255).astype(np.uint8).flatten().tolist(),
            "recon_rgb": (np.clip(recon_np, 0, 1) * 255).astype(np.uint8).flatten().tolist(),
            "replay_rgb": (np.clip(replay_np, 0, 1) * 255).astype(np.uint8).flatten().tolist(),
            "replay_label": replay_label,
            "future_rgb": (np.clip(ag.last_future_rgb if ag.last_future_rgb is not None else replay_np, 0, 1) * 255).astype(np.uint8).flatten().tolist(),
            "future_plan": ag.future_plan,
            "continuous_action": ag.continuous_action,
            "action_label": ag.action_label,
            "causal_stats": ag.causal_graph.stats(),
            "skills": ag.causal_graph.get_skills(limit=5),
            "life_stage": ag.life_stage,
            "total_exp": ag.total_exp,
            "crystallized_traits": ag.crystallized_traits,
            "day_phase": self.day_phase,
            "world_event": self.world_event,
            "peer_chat_log": self.peer_chat_log,
            "chat_history": ag.chat_history[-8:],
            "peer_relationships": ag.peer_relationships,
            "audio_state": ag.audio_state,
            "vision_backend": getattr(ag.vae, "vision_backend", "mobilenet_v3_small"),
            "occluded_memories": ag.get_occluded_memories(),
            "belief_revisions": ag.belief_revisions,
            "counterfactual_insights": ag.counterfactual_insights,
            "multistep_plan": ag.multistep_plan,
            "drive_weights": ag.drive_weights,
            "cb5t": ag.get_cb5t_state(),
            "hierarchical_meta": ag.hierarchical_meta,
            "cortical_core": ag.cortical_core.last_telemetry,
            "role_card": ag.role_card.snapshot(),
            "battery": ag.battery,
            "charge_count": ag.charge_count,
            "active_speaker": ag.active_speaker,
            "partner_models": ag.partner_models,
            "neural_gate": self.modulator.last_gate_info,
            "causal_rules": ag.causal_rules,
            "ethics_principles": ag.ethics_principles,
            "long_term_goals": ag.long_term_goals,
            "narrative_identity": ag.narrative_identity,
            "relevant_knowledge": ag.get_relevant_knowledge(allow_remote_embed=False),
            "kb_size": ag.rag.stats()["semantic_count"],
            "rag_stats": ag.rag.stats(),
            "vfe": round(ag.vfe, 2),
            "conflict": round(ag.conflict, 1),
            "sleep_count": ag.sleep_count,
            "asking_unknown": ag.asking_unknown,
            "emotions": {k: round(v, 2) for k, v in ag.emotions.items()},
            "physiology": {k: round(v, 1) for k, v in ag.physiology.items()},
            "higher_drives": {k: round(v, 1) for k, v in ag.higher_drives.items()},
            "creation_svg": ag.sandbox.last_svg,
            "creation_melody": ag.sandbox.last_melody,
            "creation_history": ag.sandbox.history[:5],
            "creation_total": len(ag.sandbox.history),
            "head_pose": ag.head_pose,
            "dmn_thought": ag.dmn_thought,
            "idle_ticks": ag.idle_ticks,
            "self_model": ag.self_model,
            "active_slots": list(ag.active_slots),
            "last_utterance": list(ag.last_utterance),
            "episodes": [{"tick": e.tick, "imp": e.importance, "text": e.text} for e in ag.episodes],
            "total_episodes": len(ag.long_episodes),
            "mid_summaries": ag.mid_summaries,
            "core_identity": ag.core_identity,
            "dynamic_concepts": {
                k: {
                    "count": v.get("count", 1),
                    "valence": v.get("valence", 0.0),
                    "attachment": v.get("attachment", 0.0),
                    "arousal": v.get("arousal", 0.25),
                    "emotion_label": v.get("emotion_label", "中立"),
                    "affect_note": v.get("affect_note", ""),
                }
                for k, v in ag.dynamic_concepts.items()
            },
            "active_goals": ag.active_goals,
            "partner_model": ag.get_or_create_partner(ag.active_speaker),
            "tom": ag.last_tom,
            "social_policy_jp": SOCIAL_POLICY_JP.get(ag.last_social_policy, "共有"),
            "council_log": self.world.council_log,
            "speech": self.last_speech,
            "is_proactive": self.is_proactive,
        }


SIM = SimStateV5()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def _send_raw_json(self, body: bytes, code: int = 200):
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def _send_json(self, data: Dict[str, Any], code: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        if code == 200 and isinstance(data, dict) and "tick" in data:
            SIM._last_snapshot_bytes = body
        self._send_raw_json(body, code=code)

    def _read_json(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(n).decode("utf-8")) if n > 0 else {}

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/index"):
            html = (BASE_DIR / "web_ui_v5.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == "/player" or self.path.startswith("/player/"):
            p_file = BASE_DIR / "clients" / "trpg_player_ui.html"
            if p_file.exists():
                html = p_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self.send_error(404)
        elif self.path == "/api/v1/player_state":
            if SIM.lock.acquire(blocking=False):
                try:
                    st = SIM.player.state()
                finally:
                    SIM.lock.release()
                self._send_json(st)
            else:
                self._send_json(SIM.player.state())
        elif self.path == "/trpg" or self.path.startswith("/trpg/"):
            trpg_file = BASE_DIR / "clients" / "trpg_ui.html"
            if trpg_file.exists():
                html = trpg_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self.send_error(404)
        elif self.path == "/api/v1/trpg_state":
            if SIM.lock.acquire(blocking=False):
                try:
                    st = SIM.trpg.state()
                finally:
                    SIM.lock.release()
                self._send_json(st)
            else:
                self._send_json(SIM.trpg.state())
        elif self.path == "/spot" or self.path.startswith("/spot/"):
            spot_file = BASE_DIR / "clients" / "spot_quadruped_ui.html"
            if spot_file.exists():
                html = spot_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self.send_error(404)
        elif self.path == "/api/v1/spot_state":
            if SIM.lock.acquire(blocking=False):
                try:
                    st = SIM.spot_snapshot()
                finally:
                    SIM.lock.release()
                self._send_json(st)
            else:
                self._send_json(SIM.spot_snapshot())
        elif self.path == "/pet" or self.path.startswith("/pet/"):
            pet_file = BASE_DIR / "clients" / "pet_game_ui.html"
            if pet_file.exists():
                html = pet_file.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            else:
                self.send_error(404)
        elif self.path == "/api/v1/state":
            # Lightweight embodiment-agnostic state for Game & Robot clients (fast, non-blocking)
            if SIM.lock.acquire(blocking=False):
                try:
                    st = build_embodiment_state(SIM)
                finally:
                    SIM.lock.release()
                self._send_json(st)
            else:
                self._send_json(build_embodiment_state(SIM))
        elif self.path == "/api/state":
            # Non-blocking fast state read: never stalls behind camera/training threads!
            if SIM.lock.acquire(blocking=False):
                try:
                    raw = SIM._refresh_snapshot_cache()
                finally:
                    SIM.lock.release()
                self._send_raw_json(raw)
            else:
                self._send_raw_json(SIM._last_snapshot_bytes)
        else:
            self.send_error(404)

    def do_POST(self):
        data = self._read_json()
        # Drop redundant polling frames & yield CPU completely to Ollama while user chat is generating!
        if self.path in ("/api/camera_frame", "/api/step"):
            if SIM._chat_in_flight or not SIM.lock.acquire(blocking=False):
                self._send_raw_json(SIM._last_snapshot_bytes)
                return
            try:
                self._handle_post_locked(data)
            finally:
                SIM.lock.release()
            return
        with SIM.lock:
            self._handle_post_locked(data)

    def _handle_post_locked(self, data: Dict[str, Any]):
        if True:
            if self.path == "/api/camera_frame":
                # Multi-tab guard: ignore hidden/background duplicate tabs overwriting the active tab's camera view
                now_ts = time.time()
                cid = str(data.get("client_id", "") or "")
                vis = bool(data.get("visible", True))
                force_tab = bool(data.get("force", False))
                if not vis:
                    self._send_raw_json(SIM._last_snapshot_bytes)
                    return
                if cid:
                    if SIM._active_tab_id and SIM._active_tab_id != cid and (now_ts - SIM._active_tab_ts < 2.5) and not force_tab:
                        self._send_raw_json(SIM._last_snapshot_bytes)
                        return
                    SIM._active_tab_id = cid
                    SIM._active_tab_ts = now_ts
                SIM.last_client_ts = now_ts
                SIM.camera_mode = True
                SIM.world.tick += 1
                ag = SIM._get_agent()
                z8 = [float(v) for v in data.get("z8", [0.2] * 8)]
                if data.get("rgb128_b64"):
                    raw = base64.b64decode(data["rgb128_b64"])
                    obs_np = np.frombuffer(raw, dtype=np.uint8).reshape(128, 128, 3).astype(np.float32) / 255.0
                else:
                    obs_np = np.array(data.get("rgb32", [5] * 3072), dtype=np.float32).reshape(32, 32, 3) / 255.0
                vlm_res = SIM.vlm.analyze(z8, None, call_remote=False)
                # Disable heavy 896x896 Ollama mtmd CPU image encoding by default (prevents 110s slot lockups on CPU!);
                # local MobileNetV3-Small(576d) + local semantic VLM runs <20ms/frame. Opt-in via ENABLE_OLLAMA_VLM=1 for GPU.
                allow_remote_vlm = (SIM.modulator.backend != "ollama") or (os.getenv("ENABLE_OLLAMA_VLM") == "1")
                vlm_interval = 120.0 if SIM.modulator.backend == "ollama" else 18.0
                if (
                    allow_remote_vlm
                    and data.get("jpeg_b64")
                    and (time.time() - SIM._last_vlm_ts >= vlm_interval)
                    and not SIM._vlm_busy
                    and not SIM._chat_in_flight
                    and not SIM._llm_busy
                    and (time.time() - SIM._last_chat_ts >= 45.0)
                ):
                    SIM._last_vlm_ts = time.time()
                    threading.Thread(target=SIM._bg_analyze_vlm, args=(z8, data["jpeg_b64"], obs_np.copy()), daemon=True).start()
                SIM.last_cam_obs = obs_np
                ag.process_vlm_camera(SIM.world.tick, vlm_res, obs_np)
                if isinstance(data.get("audio"), dict):
                    ag.process_audio_tone(SIM.world.tick, data["audio"])
                phys_trig = ag.step_physiology(
                    SIM.world.tick,
                    has_chat=False,
                    is_novel=(ag.vfe > 65.0),
                    sees_friendly=(vlm_res.get("intent_cue") == "親和的"),
                )
                ag.step_higher_drives(SIM.world.tick, has_chat=False)
                if SIM.world.tick % 8 == 0:
                    ag.default_mode_wander(SIM.world.tick)
                if phys_trig == "auto_sleep":
                    SIM.last_speech = "眠気が限界になったので、自分で少し眠って夢で記憶を整理したよ。"
                    SIM.is_proactive = True
                    SIM.save_all()
                elif phys_trig == "proactive_lonely":
                    SIM.last_speech = "ねえ、しばらく静かだったから少し寂しくなったよ。今なにしてるの？"
                    SIM.is_proactive = True
                elif phys_trig == "proactive_bored":
                    SIM.last_speech = "ちょっと退屈してきたな…何か新しいものを見せてくれない？"
                    SIM.is_proactive = True

                if SIM.world.tick % 36 == 0 and allow_remote_call("background"):
                    SIM.world.council_log = SIM.modulator.run_council_debate(SIM.world.agents, vlm_res.get("scene_summary", ""))

                if ag.asking_unknown and SIM.world.tick % 12 == 0:
                    threading.Thread(target=SIM._bg_generate_speech, kwargs={"ask_unknown": True, "is_proactive": True}, daemon=True).start()
                elif SIM.world.tick % 24 == 0 and any(not g["done"] for g in ag.active_goals):
                    goal = next(g["text"] for g in ag.active_goals if not g["done"])
                    threading.Thread(target=SIM._bg_generate_speech, kwargs={"proactive_goal": goal, "is_proactive": True}, daemon=True).start()
                elif SIM.world.tick % 20 == 0:
                    threading.Thread(target=SIM._bg_generate_speech, daemon=True).start()

                if SIM.world.tick % 50 == 0:
                    ag.sleep_and_consolidate(SIM.world.tick)
                    SIM.save_all()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/sleep":
                ag = SIM._get_agent()
                ag.sleep_and_consolidate(SIM.world.tick)
                SIM.last_speech = f"睡眠と夢リプレイを終えて、記憶を整理したよ。（{ag.core_identity}）"
                SIM.save_all()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/council":
                ag = SIM._get_agent()
                SIM.world.council_log = SIM.modulator.run_council_debate(SIM.world.agents, ag.vlm_perception.get("scene_summary", ""))
                self._send_json(SIM.snapshot())

            elif self.path == "/api/replay_concept":
                SIM._get_agent().active_replay_concept = data.get("name")
                self._send_json(SIM.snapshot())

            elif self.path == "/api/step":
                SIM.last_client_ts = time.time()
                SIM.camera_mode = False
                for _ in range(max(1, min(10, int(data.get("steps", 1))))):
                    SIM.world.step()
                ag = SIM._get_agent()
                ag.step_physiology(SIM.world.tick, has_chat=False, is_novel=(ag.vfe > 65.0))
                if SIM.world.tick % 16 == 0:
                    ag.default_mode_wander(SIM.world.tick)
                    threading.Thread(target=SIM._bg_generate_speech, daemon=True).start()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/chat":
                msg = str(data.get("message", "")).strip()
                speaker_id = str(data.get("speaker_id", "") or "").strip() or SIM._get_agent().active_speaker
                if not msg:
                    self._send_json(SIM.snapshot())
                    return
                ag = SIM._get_agent()
                pm = ag.get_or_create_partner(speaker_id)
                tom = SIM.tom.infer_user_mind(msg, pm)
                ag.last_tom = tom
                ag.last_social_policy = SIM.tom.select_social_policy(tom, ag.emotions, ag.self_model)
                pm = ag.update_speaker_tom(SIM.world.tick, speaker_id, msg, tom)

                ue, ui = tom.get("user_emotion", "中立"), tom.get("user_intent", "雑談")
                if ue in ("喜び", "好意"):
                    ag.emotions["trust"] = min(1.0, ag.emotions["trust"] + 0.08)
                    ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 12.0)
                elif ue == "不安" or ui == "警告":
                    ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 18.0)

                completed = ag.check_goal_completion(SIM.world.tick, msg)
                if ui == "命名" or (ag.asking_unknown and len(msg) <= 18):
                    clean = msg.replace("これは", "").replace("だよ", "").replace("名前は", "").strip("。！! 、")
                    if 1 <= len(clean) <= 10 and "、" not in clean:
                        ag.register_dynamic_concepts(SIM.world.tick, [clean], 0.5, ag.prev_mu or [0.1] * 32, affect_note="対話で名前を教えてもらった", attachment_delta=0.15)
                        ag.asking_unknown = False

                updated_concepts = ag.reinforce_concepts_from_chat(SIM.world.tick, msg, tom, completed_goal=completed)
                if any(k in msg for k in ("大丈夫", "安全", "怖くない", "平気", "心配ない")):
                    ag.metacognitive_belief_revision(
                        SIM.world.tick, list(ag.dynamic_concepts.keys()), ag.vfe, "親和的", "笑顔", user_reassure=True
                    )
                for uc in updated_concepts:
                    cname = uc.split("(")[0]
                    if cname not in pm["shared_topics"]:
                        pm["shared_topics"].insert(0, cname)
                        pm["shared_topics"] = pm["shared_topics"][:8]
                if ui == "約束" or any(k in msg for k in ("大切", "約束", "覚え", "あとで")):
                    ag.learned_values.append(msg[:24])
                    ag.add_goal(SIM.world.tick, "promise", msg[:28], trigger_kw=msg[:2])

                ag.step_physiology(SIM.world.tick, has_chat=True)
                ag.step_higher_drives(SIM.world.tick, has_chat=True, user_msg=msg)
                ag.evolve_ethics_principles()
                ag.update_hierarchical_urgency(msg, speaker_id=speaker_id, tom=tom, record_event=True)
                # Release lock while generating LLM reply (record user episode AFTER reply so current question doesn't self-hit episodic RAG!)
                SIM._chat_in_flight = True
                SIM._last_chat_ts = time.time()
                SIM.lock.release()
                try:
                    reply = SIM.modulator.generate(ag, user_message=msg, completed_goal=completed, speaker_id=speaker_id)
                finally:
                    SIM.lock.acquire()
                    SIM._chat_in_flight = False
                    SIM._last_chat_ts = time.time()
                ag.add_episode(SIM.world.tick, "human", f"[{speaker_id}]({ue}/{ui})「{msg}」")
                ag.chat_history.append({"role": speaker_id, "text": msg[:120]})
                ag.chat_history.append({"role": ag.name, "text": reply[:180]})
                ag.chat_history = ag.chat_history[-10:]
                SIM.last_speech = reply
                SIM.is_proactive = False
                SIM.save_all()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/select":
                name = data.get("name", "A")
                if name in ("A", "B", "C", "D"):
                    SIM.selected = name
                    threading.Thread(target=SIM._bg_generate_speech, daemon=True).start()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/select_speaker":
                spk = str(data.get("speaker_id", "") or "").strip()
                if spk:
                    ag = SIM._get_agent()
                    ag.active_speaker = spk
                    ag.get_or_create_partner(spk)
                self._send_json(SIM.snapshot())

            elif self.path == "/api/create_now":
                ag = SIM._get_agent()
                res = ag.step_higher_drives(SIM.world.tick, force_create=True)
                if res:
                    SIM.last_speech = f"いまの気分で、{res['summary']}"
                    SIM.is_proactive = True
                    SIM.save_all()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/import_kb":
                items = data.get("facts", {})
                added = 0
                if isinstance(items, dict) and items:
                    ag = SIM._get_agent()
                    added = ag.rag.bulk_import_facts(items)
                self._send_json({"added": added, "rag_stats": SIM._get_agent().rag.stats()})

            elif self.path == "/api/reset":
                SIM.world = WorldV5()
                for ag_r in SIM.world.agents:
                    ag_r.rag.clear_episodes()
                    ag_r.causal_graph.clear_all()
                SIM.last_cam_obs = None
                SIM.save_all()
                SIM.last_speech = "個体記憶と経験的因果テーブルを初期化し（中立一般知識526語は保持）、新しく観察を始めたよ。"
                self._send_json(SIM.snapshot())

            elif self.path == "/api/set_key":
                prov = data.get("provider", "gemini")
                key = str(data.get("key", "")).strip()
                if prov == "ollama":
                    os.environ["OLLAMA_MODEL"] = key or "gemma3:4b"
                    SIM.modulator = GroundedLLMModulatorV5()
                    threading.Thread(target=SIM._bg_generate_speech, daemon=True).start()
                elif key:
                    os.environ.pop("OLLAMA_MODEL", None)
                    if prov == "gemini":
                        os.environ["GEMINI_API_KEY"] = key
                    elif prov == "openai":
                        os.environ["OPENAI_API_KEY"] = key
                    SIM.modulator = GroundedLLMModulatorV5()
                    threading.Thread(target=SIM._bg_generate_speech, daemon=True).start()
                self._send_json(SIM.snapshot())

            elif self.path == "/api/v1/spot_step":
                res = SIM.step_spot(steps=int(data.get("steps", 1)))
                self._send_json(res)

            elif self.path == "/api/v1/spot_push":
                SIM.spot.inject_external_push(float(data.get("px", -0.45)), float(data.get("py", 0.30)))
                res = SIM.step_spot(steps=1)
                SIM.last_speech = "びくっ…！急に外から押されて空間の予測が大きくズレたよ。少し警戒して体勢を低くしているよ。"
                self._send_json(res)

            elif self.path == "/api/v1/spot_mode":
                act = str(data.get("action", "")).strip()
                ag = SIM._get_agent()
                if act == "toggle_dark":
                    SIM.spot.dark_mode = not SIM.spot.dark_mode
                elif act == "crisis_28":
                    for t in range(1, 5):
                        ag.update_speaker_tom(SIM.world.tick + t, "優しい人", "ありがとう、安心するよ", {"user_emotion": "喜び", "user_intent": "説明"})
                    ag.active_speaker = "優しい人"
                    ag.battery = 28.0
                    ag.update_hierarchical_urgency("今すごく辛いんだ、お願いだからそばにいて", speaker_id="優しい人", tom={"user_emotion": "不安", "user_intent": "雑談"}, record_event=True)
                    SIM.last_speech = "電池は28%まで減っているけれど、今すごく辛いんだよね…充電を少し我慢して、そばに踏みとどまるよ。"
                elif act == "reset":
                    SIM.spot.reset()
                    ag.spatial_grounding.reset()
                    ag.battery = 88.0
                    ag.emotions["fear"] = 8.0
                    SIM.last_speech = "4足ボディの空間地図と姿勢を初期化して、周囲の探索を始めたよ。"
                self._send_json(SIM.step_spot(steps=1))

            elif self.path == "/api/v1/spatial_error_3d":
                # Full 3D Voxel Spatial-VFE + 3D Wind Estimation + Deterministic Safety Watchdog (PX4 / ROS 2 ready!)
                pred = tuple(float(v) for v in data.get("predicted_pos_3d", [0.0, 0.0, 1.5])[:3])
                meas = tuple(float(v) for v in data.get("measured_pos_3d", pred)[:3])
                goal_intent = tuple(float(v) for v in data.get("goal_intent_3d", [0.0, 0.0, 0.0])[:3])
                bat = float(data.get("battery", SIM._get_agent().battery))
                hb_age = float(data.get("heartbeat_age_sec", 0.0))
                fb3 = SIM.spatial_3d.step_3d_feedback(
                    predicted_pos_3d=pred,
                    measured_pos_3d=meas,
                    contact=bool(data.get("contact", False)),
                    battery_pct=bat,
                    heartbeat_age_sec=hb_age,
                )
                cmd3 = SIM.spatial_3d.avoidance_and_wind_compensation_3d(meas, goal_intent)
                self._send_json({
                    "ok": True,
                    "spatial_3d_feedback": fb3,
                    "safe_cmd_3d": [round(cmd3[0], 4), round(cmd3[1], 4), round(cmd3[2], 4)],
                })

            elif self.path == "/api/v1/spatial_error":
                # External physical robot endpoint: push ONLY predicted vs actual 3D spatial position (zero servo RPMs!)
                ag = SIM._get_agent()
                pred = tuple(float(v) for v in data.get("predicted_pos_3d", [0.0, 0.0, 0.0])[:3])
                actp = tuple(float(v) for v in data.get("actual_pos_3d", [0.0, 0.0, 0.0])[:3])
                fb = ag.step_spatial_feedback(pred, actp, bool(data.get("contact", False)), bool(data.get("had_external_push", False)))
                self._send_json({"ok": True, "spatial_feedback": fb, "state": build_embodiment_state(SIM)})

            elif self.path == "/api/v1/touch":
                res = handle_touch(
                    SIM,
                    zone=str(data.get("zone", "head")),
                    intensity=float(data.get("intensity", 0.8)),
                    speaker_id=data.get("speaker_id"),
                )
                self._send_json(res)

            elif self.path == "/api/v1/audio_tone":
                res = handle_audio_tone(
                    SIM,
                    volume=float(data.get("volume", 0.15)),
                    pitch=float(data.get("pitch", 0.35)),
                    roughness=float(data.get("roughness", 0.05)),
                    speaker_id=data.get("speaker_id"),
                )
                self._send_json(res)

            elif self.path == "/api/v1/speaker":
                res = handle_select_speaker(SIM, str(data.get("speaker_id", "")))
                self._send_json(res)

            elif self.path == "/api/v1/sleep":
                res = handle_sleep(SIM)
                self._send_json(res)

            elif self.path == "/api/v1/player_load_ho":
                preset_key = str(data.get("preset", "") or "").strip()
                keep_mem = bool(data.get("keep_persistent_memories", True))
                if preset_key and preset_key in PRESET_TEMPLATES:
                    cfg = dict(PRESET_TEMPLATES[preset_key])
                else:
                    cfg = data
                res = SIM.player.load_handout(cfg, keep_persistent_memories=keep_mem)
                self._send_json(res)

            elif self.path == "/api/v1/player_ingest":
                raw_txt = str(data.get("raw_text", "") or "")
                def_role = str(data.get("default_role", "auto") or "auto")
                spk = str(data.get("speaker_name", "相棒PL") or "相棒PL")
                use_llm = bool(data.get("use_llm", False))
                auto_roll = bool(data.get("auto_roll", False))
                res = SIM.player.ingest_table_log(
                    raw_txt,
                    default_role=def_role,
                    speaker_name=spk,
                    use_llm=use_llm,
                    auto_roll=auto_roll,
                    lock_held=True,
                )
                SIM.save_all()
                self._send_json(res)

            elif self.path == "/api/v1/player_recover":
                res = SIM.player.rest_and_recover()
                SIM.save_all()
                self._send_json(res)

            elif self.path == "/api/v1/player_roll":
                cmd = data.get("command")
                san_fail = int(data.get("san_loss_fail", 3))
                res = SIM.player.roll_bcdice(command=cmd, san_loss_fail=san_fail)
                SIM.save_all()
                self._send_json(res)

            elif self.path == "/api/v1/trpg_choose":
                res = SIM.trpg.choose(
                    choice_id=str(data.get("choice_id", "") or ""),
                    free_text=data.get("free_text"),
                    use_llm=bool(data.get("use_llm", False)),
                    lock_held=True,
                )
                self._send_json(res)

            elif self.path == "/api/v1/trpg_reset":
                res = SIM.trpg.reset_session()
                self._send_json(res)

            elif self.path == "/api/v1/role_clue":
                ag = SIM._get_agent()
                clue_id = str(data.get("clue_id", "") or "").strip()
                free_txt = str(data.get("free_text", "") or "").strip()
                if not clue_id and free_txt:
                    clue_id = ag.role_card.infer_clue_from_free_text(free_txt) or "normal_patrol_log"
                openness_O = float(ag.get_cb5t_state()["traits"]["O"])
                snap = ag.role_card.observe_clue(clue_id or "normal_patrol_log", openness_O=openness_O, agent=ag)
                self._send_json({"ok": True, "role_card": snap, "state": build_embodiment_state(SIM)})

            elif self.path == "/api/v1/chat":
                res = handle_chat_locked(
                    SIM,
                    message=str(data.get("message", "")),
                    speaker_id=data.get("speaker_id"),
                )
                self._send_json(res)

            else:
                self.send_error(404)


if __name__ == "__main__":
    print(f"Meu TRPG Player Studio: http://{HOST}:{PORT}/player | 5-Scene Demo: http://{HOST}:{PORT}/trpg | Spot 3D: http://{HOST}:{PORT}/spot")
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    srv.serve_forever()
