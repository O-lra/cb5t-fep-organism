"""
PyTorch 4-Composite Core v5:
- Goal Completion & Self-Efficacy Loop
- Sleep & Dream Replay Consolidation (Importance-weighted forgetting + PyTorch VAE offline replay)
- Epistemic Questioning when VFE is high / unknown scene
- Distinct Agent Temperaments for Multi-Agent Inner Council
"""

from __future__ import annotations
from dataclasses import asdict
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from memory_summarizer_v5 import Episode, HierarchicalMemorySummarizerV5
from knowledge_base_v12 import SemanticKnowledgeBase
from rag_store_v14 import DualRAGStoreV14
from causal_graph_v16 import DynamicCausalGraphV16
from pretrained_vision_v19 import extract_pretrained_features
from digital_sandbox_v20 import DigitalActionSandboxV20
from cb5t_engine_v21 import compute_cb5t_state
from hierarchical_meta_v22 import (
    detect_relational_urgency,
    evaluate_hierarchical_meta,
    init_hierarchical_meta_state,
)
from cortical_microcircuit_v23 import CanonicalCorticalMicrocircuitV23, CorticalProfileV23
from spot_quadruped_sim_v24 import SpatialGroundingCoreV24
from trpg_role_inference_v24 import RoleCardBayesianCoreV24


SLOT1_MEANINGS = ["now", "past", "if_risk", "together"]
SLOT2_MEANINGS = ["danger", "food", "safe", "hurt", "relief"]
SLOT3_MEANINGS = ["flee", "approach", "share", "wait"]

SLOT1_TOKENS = ["ki", "mu", "ro", "so"]
SLOT2_TOKENS = ["pa", "ti", "ku", "mo", "re"]
SLOT3_TOKENS = ["na", "va", "ze", "lo"]
POLICIES = ["explore", "forage", "shelter", "follow"]


class BidirectionalVisualVAE(nn.Module):
    """High-resolution 128x128 RGB Encoder -> 32-dim latent -> 64x64 Decoder."""
    def __init__(self, latent_dim: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=4, stride=2, padding=1),   # 128 -> 64
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # 64 -> 32
            nn.ReLU(),
            nn.Conv2d(32, 48, kernel_size=4, stride=2, padding=1),  # 32 -> 16
            nn.ReLU(),
            nn.Conv2d(48, 64, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 4 * 4 + 576, latent_dim)
        self.fc_logvar = nn.Linear(64 * 4 * 4 + 576, latent_dim)
        self.vision_backend = "mobilenet_v3_small+cnn128"
        self.concept_proj = nn.Linear(len(SLOT2_MEANINGS), latent_dim)
        self.decoder_fc = nn.Linear(latent_dim, 64 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 48, kernel_size=4, stride=2, padding=1),  # 4 -> 8
            nn.ReLU(),
            nn.ConvTranspose2d(48, 32, kernel_size=4, stride=2, padding=1),  # 8 -> 16
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 16 -> 32
            nn.ReLU(),
            nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),   # 32 -> 64
            nn.Sigmoid(),
        )

    def _prep_128(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (128, 128):
            return F.interpolate(x, size=(128, 128), mode="bilinear", align_corners=False)
        return x

    def encode(self, x: torch.Tensor):
        x128 = self._prep_128(x)
        h_cnn = self.encoder(x128)
        f_pre, bname = extract_pretrained_features(x128)
        if f_pre is None:
            f_pre = torch.zeros(x128.size(0), 576, device=x128.device)
        self.vision_backend = bname
        h = torch.cat([h_cnn, f_pre], dim=-1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor):
        h = F.relu(self.decoder_fc(z)).view(-1, 64, 4, 4)
        return self.decoder(h)  # 64x64

    def forward(self, x: torch.Tensor, concept_onehot: Optional[torch.Tensor] = None):
        x128 = self._prep_128(x)
        mu, logvar = self.encode(x128)
        std = torch.exp(0.5 * logvar)
        z = mu + torch.randn_like(std) * std
        recon64 = self.decode(z)
        x64 = F.interpolate(x128, size=(64, 64), mode="bilinear", align_corners=False)
        recon_loss = F.mse_loss(recon64, x64, reduction="sum") / (x.size(0) * 4.0)
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
        vfe = recon_loss + 0.1 * kl_loss
        concept_loss = torch.tensor(0.0, device=x.device)
        if concept_onehot is not None:
            concept_loss = F.mse_loss(self.concept_proj(concept_onehot), mu.detach())
        return recon64, mu, vfe, concept_loss

    @torch.no_grad()
    def decode_latent(self, latent_vec: List[float]) -> np.ndarray:
        vec = (list(latent_vec) + [0.0] * self.latent_dim)[: self.latent_dim]
        z = torch.tensor(vec, dtype=torch.float32, device=next(self.parameters()).device).unsqueeze(0)
        return self.decode(z)[0].permute(1, 2, 0).cpu().numpy()

    @torch.no_grad()
    def reverse_replay_from_concept(self, concept_idx: int) -> np.ndarray:
        onehot = torch.zeros(1, len(SLOT2_MEANINGS), device=next(self.parameters()).device)
        onehot[0, concept_idx] = 1.0
        return self.decode(self.concept_proj(onehot))[0].permute(1, 2, 0).cpu().numpy()


class TransitionWorldModel(nn.Module):
    """Continuous-action transition model: (z_t [32], a_t [5]) -> (z_{t+1}, pred_val, pred_vfe)."""
    def __init__(self, latent_dim: int = 32, action_dim: int = 5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
        )
        self.fc_next_z = nn.Linear(64, latent_dim)
        self.fc_val = nn.Linear(64, 1)
        self.fc_vfe = nn.Linear(64, 1)

    def forward(self, z: torch.Tensor, action_vec: torch.Tensor):
        h = self.net(torch.cat([z, action_vec], dim=-1))
        next_z = z + 0.35 * torch.tanh(self.fc_next_z(h))
        pred_val = torch.tanh(self.fc_val(h))
        pred_vfe = F.softplus(self.fc_vfe(h))
        return next_z, pred_val, pred_vfe


class CompositionalLexicon:
    def __init__(self, meanings: List[str], tokens: List[str]):
        self.meanings = meanings
        self.tokens = tokens
        self.weights = {m: {t: 1.0 + float(np.random.rand() * 0.08) for t in tokens} for m in meanings}

    def pick_token(self, meaning: str) -> str:
        row = self.weights[meaning]
        return max(self.tokens, key=lambda t: row[t] + float(np.random.rand() * 0.12))

    def reinforce(self, meaning: str, token: str, reward: float):
        if meaning in self.weights and token in self.weights[meaning]:
            w = self.weights[meaning][token]
            self.weights[meaning][token] = float(np.clip(w + 0.08 * reward, 0.2, 5.0))


class FEPAgentCoreV5:
    def __init__(self, name: str, x: float, y: float, caution: float = 0.5, sociability: float = 0.5, device: str = "cpu", db_dir: Optional[Path] = None):
        self.name = name
        self.x = x
        self.y = y
        self.device = torch.device(device)
        self.hp = 100.0
        self.hunger = 20.0
        self.emotions = {"fear": 0.0, "relief": 0.0, "anxiety": 0.0, "trust": 0.25}
        self.physiology = {"energy": 88.0, "sleepiness": 12.0, "boredom": 15.0, "loneliness": 20.0}
        self.head_pose = {"yaw": 0.0, "pitch": 0.0}
        self.idle_ticks = 0
        self.dmn_thought = "静かに周囲の気配を感じている…"
        self.self_model = {
            "caution": caution, "sociability": sociability,
            "hurt_count": 0, "food_count": 0, "coop_count": 0,
            "empathy_count": 0, "accomplishments": 0,
        }
        self.unvisited = np.ones((16, 16), dtype=np.float32)

        self.episodes: List[Episode] = []
        self.long_episodes: List[Episode] = []
        self.mid_summaries: List[str] = []
        self.core_identity: str = "私はまだ自分自身の性格を形作っている途中だ。"
        self.unsummarized_count = 0
        self.learned_values: List[str] = []
        self.summarizer = HierarchicalMemorySummarizerV5()

        self.dynamic_concepts: Dict[str, Dict[str, Any]] = {}
        self.kb = SemanticKnowledgeBase()
        mem_root = db_dir or (Path(__file__).resolve().parent / "memories_v21")
        self.rag = DualRAGStoreV14(name, mem_root)
        self.causal_graph = DynamicCausalGraphV16(name, mem_root)
        self.sandbox = DigitalActionSandboxV20(name, mem_root)
        self.higher_drives: Dict[str, float] = {
            "aesthetics": 44.0,
            "creativity": 40.0,
            "pride": 36.0,
            "autonomy_drive": 32.0,
        }
        # Step 5: Adaptive Meta-Motivation weights learned online from experience & counterfactual regret
        self.drive_weights: Dict[str, float] = {
            "curiosity": 1.0,
            "safety": 1.0,
            "social": 1.0,
            "creation": 1.0,
            "autonomy": 1.0,
        }
        # Step 6: Virtual Embodied Homeostasis battery coupled directly to physiology['energy']
        self.battery: float = 88.0
        self.charge_count: int = 0
        self.battery_deaths: int = 0
        self._prev_ctx: str = "環境"
        self.counterfactual_insights: List[str] = []
        self.multistep_plan: Dict[str, Any] = {}
        self.active_speaker: str = "ユーザーA"
        self.last_audio_speaker: Optional[str] = None
        self.cb5t_state: Dict[str, Any] = {}
        self.latest_creation: Dict[str, Any] = {}
        self.continuous_action: List[float] = [0.0, 0.0, 0.0, 0.0, 0.0]
        self.best_trajectory_3step: List[List[float]] = [[0.0] * 5 for _ in range(3)]
        self.action_label: str = "周囲探索"
        self.life_stage: str = "幼年期"
        self.total_exp: int = 0
        self.crystallized_traits: List[str] = []
        self.chat_history: List[Dict[str, str]] = []
        self.peer_relationships: Dict[str, Dict[str, Any]] = {}
        self.audio_state: Dict[str, Any] = {"volume": 0.0, "pitch": 0.0, "roughness": 0.0, "tone_label": "静寂"}
        self._prev_emotions: Dict[str, float] = {"fear": 0.0, "relief": 0.0}
        self._prev_vfe: float = 0.0
        self.relevant_knowledge: List[str] = []
        self.active_replay_concept: Optional[str] = None
        self.active_goals: List[Dict[str, Any]] = []
        self.partner_models: Dict[str, Dict[str, Any]] = {
            "ユーザーA": {
                "interactions": 0, "warmth": 0.55, "trust": 0.40, "caution_toward": 0.25,
                "humor": 0.1, "relation_style": "まだ探り合い", "shared_topics": [], "promises": [],
                "teach_count": 0, "last_emotion": "中立",
            }
        }
        self.conflict: float = 0.0
        self.hierarchical_meta: Dict[str, Any] = init_hierarchical_meta_state()
        self.cortical_core = CanonicalCorticalMicrocircuitV23(n_units=24, seed=42)
        self.spatial_grounding = SpatialGroundingCoreV24(grid_size=16, world_half=4.0)
        self.role_card = RoleCardBayesianCoreV24()
        self.sleep_count: int = 0
        self.asking_unknown: bool = False
        self.belief_revisions: List[str] = []
        self.causal_rules: List[Dict[str, Any]] = []
        self.ethics_principles: List[str] = [
            "相手との約束や信頼関係を大切にする",
            "過去の思い込みだけで決めつけず、現実と照合して見直す",
            "見えない空間や数手先の未来を思い描き、自分と仲間の安全を守る",
        ]
        self.long_term_goals: List[Dict[str, Any]] = []
        self.narrative_identity: str = "私はこれから世界と人との関わりの中で、自分だけの物語を紡いでいく。"

        self.last_tom: Dict[str, str] = {"user_emotion": "中立", "user_intent": "雑談", "expected_stance": "説明"}
        self.last_social_policy: str = "share"
        self.policy = "explore"
        self.vfe = 0.0
        self.last_utterance = ("--", "--", "--")
        self.active_slots = ("now", "safe", "wait")
        self.vlm_perception: Dict[str, Any] = {
            "backend": "local-semantic", "objects": ["環境"], "expression": "なし",
            "intent_cue": "中立", "scene_summary": "周囲を観察中。"
        }

        self.lex1 = CompositionalLexicon(SLOT1_MEANINGS, SLOT1_TOKENS)
        self.lex2 = CompositionalLexicon(SLOT2_MEANINGS, SLOT2_TOKENS)
        self.lex3 = CompositionalLexicon(SLOT3_MEANINGS, SLOT3_TOKENS)
        self.vae = BidirectionalVisualVAE(latent_dim=32).to(self.device)
        self.optimizer = torch.optim.Adam(self.vae.parameters(), lr=1.5e-3)
        self.transition_net = TransitionWorldModel(32, 5).to(self.device)
        self.trans_opt = torch.optim.Adam(self.transition_net.parameters(), lr=3e-3)
        self.prev_mu: Optional[List[float]] = None
        self.spatial_memory: Dict[str, Dict[str, Any]] = {}
        self.future_plan: Dict[str, Any] = {
            "trajectory": ["explore", "explore", "explore"],
            "pred_valence": 0.0,
            "pred_vfe": 35.0,
            "rollout_scores": {p: 0.0 for p in POLICIES},
            "summary": "3手先: 周囲の安全を確かめながら探索する情景",
        }
        self.last_future_rgb: Optional[np.ndarray] = None

    def update_hierarchical_urgency(
        self,
        message: str,
        speaker_id: Optional[str] = None,
        tom: Optional[Dict[str, str]] = None,
        record_event: bool = False,
    ) -> Dict[str, Any]:
        """Update v22 relational crisis urgency & re-evaluate 2-layer meta-precision competition."""
        sid = speaker_id or self.active_speaker
        u = detect_relational_urgency(message, tom=tom)
        if u >= 0.30:
            self.hierarchical_meta["relational_urgency"] = u
            self.hierarchical_meta["urgency_speaker"] = sid
        elif u <= 0.10 and self.hierarchical_meta.get("urgency_speaker") == sid:
            self.hierarchical_meta["relational_urgency"] = 0.0
        self.cb5t_state = compute_cb5t_state(self)
        return evaluate_hierarchical_meta(self, self.cb5t_state, speaker_id=sid, record_event=record_event)

    def decay_hierarchical_urgency(self, rate: float = 0.92) -> None:
        self.hierarchical_meta["relational_urgency"] = round(
            float(self.hierarchical_meta.get("relational_urgency", 0.0)) * rate, 4
        )
        if self.hierarchical_meta["relational_urgency"] < 0.05:
            self.hierarchical_meta["relational_urgency"] = 0.0

    def step_spatial_feedback(
        self,
        pred_pos: Tuple[float, float, float],
        actual_pos: Tuple[float, float, float],
        contact: bool,
        had_external_push: bool = False,
        prev_pos: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        """Feed pure spatial prediction error (actual - predicted) into Meu's VFE, emotions, stride gain & obstacle map."""
        fb = self.spatial_grounding.observe_spatial_feedback(pred_pos, actual_pos, contact, prev_pos=prev_pos)
        svfe = float(fb["spatial_vfe"])
        self.vfe = round(max(float(self.vfe) * 0.65, svfe * 140.0), 2)
        if had_external_push:
            self.emotions["fear"] = min(100.0, self.emotions["fear"] + min(45.0, 22.0 + svfe * 55.0))
            self.emotions["relief"] = max(0.0, self.emotions["relief"] - 14.0)
        elif contact and svfe > 0.14:
            self.emotions["fear"] = min(100.0, self.emotions["fear"] + min(18.0, svfe * 35.0))
        else:
            self.emotions["fear"] = max(0.0, self.emotions["fear"] - 2.2)
            self.emotions["relief"] = min(100.0, self.emotions["relief"] + 0.8)
        return fb

    def add_episode(self, tick: int, kind: str, text: str):
        if self.episodes and self.episodes[0].kind == kind and tick - self.episodes[0].tick < 10:
            return
        imp = abs(self.emotions["fear"] - self.emotions["relief"]) * 0.4 + self.conflict * 0.4
        if kind in ("human", "goal"):
            imp += 35.0
        elif kind == "hurt":
            imp += 25.0
        ep = Episode(tick, kind, text, int(round(self.x)), int(round(self.y)), round(imp, 1))
        self.episodes.insert(0, ep)
        self.long_episodes.insert(0, ep)
        self.rag.add_episode(
            tick, kind, text, ep.x, ep.y, ep.importance,
            self.emotions["fear"], self.emotions["relief"],
            (self.emotions["relief"] - self.emotions["fear"]) / 100.0,
        )
        self.unsummarized_count += 1
        if len(self.long_episodes) > 150:
            self.long_episodes.pop()
        if len(self.episodes) > 6:
            self.episodes.pop()
        if self.unsummarized_count >= 6:
            self.summarize_now()

    def summarize_now(self):
        mid = self.summarizer.summarize_mid(self.name, self.long_episodes, self.self_model, self.learned_values)
        if self.dynamic_concepts:
            top_c = max(self.dynamic_concepts.items(), key=lambda kv: abs(float(kv[1].get("valence", 0.0))) + float(kv[1].get("attachment", 0.0)))
            mid = f"{mid}（印象対象: {top_c[0]}[{top_c[1].get('emotion_label', '中立')}]）"
        if not self.mid_summaries or self.mid_summaries[0] != mid:
            self.mid_summaries.insert(0, mid)
            if len(self.mid_summaries) > 6:
                self.mid_summaries.pop()
        self.unsummarized_count = 0
        self.induce_causal_rules()
        self.core_identity = self.summarizer.integrate_core_identity(
            self.name, self.mid_summaries, self.self_model, self.learned_values, len(self.dynamic_concepts)
        )
        self.update_long_term_goals()
        self.evolve_ethics_principles()
        self.build_narrative_identity()

    def sleep_and_consolidate(self, tick: int) -> str:
        """Offline dream replay: prune low-importance memories, consolidate PyTorch VAE latents."""
        self.sleep_count += 1
        if len(self.long_episodes) > 25:
            # Keep top 25 most important episodes + 5 most recent
            recent = self.long_episodes[:5]
            rest = sorted(self.long_episodes[5:], key=lambda e: e.importance, reverse=True)[:25]
            self.long_episodes = recent + rest

        # Dream replay of learned dynamic concept latents inside PyTorch VAE
        replayed = 0
        for cname, cdata in list(self.dynamic_concepts.items())[:4]:
            if "latent" in cdata:
                z = torch.tensor(cdata["latent"], dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    dream_img = self.vae.decode(z)
                self.optimizer.zero_grad()
                recon, _, vfe, _ = self.vae(dream_img)
                vfe.backward()
                self.optimizer.step()
                replayed += 1

        self.summarize_now()
        fstats = self.rag.apply_forgetting_and_compress(tick)
        self.emotions["fear"] = max(0.0, self.emotions["fear"] * 0.6)
        self.emotions["anxiety"] = max(0.0, self.emotions["anxiety"] * 0.6)
        self.physiology["energy"] = min(100.0, self.physiology["energy"] + 45.0)
        self.battery = max(self.battery, min(100.0, self.battery + 15.0))
        self.physiology["sleepiness"] = max(0.0, self.physiology["sleepiness"] - 75.0)
        self.physiology["boredom"] = max(0.0, self.physiology["boredom"] - 25.0)
        comp_note = f"・記憶圧縮{fstats['pruned']}→{fstats['compressed']}件" if fstats.get("compressed") else ""
        self.add_episode(tick, "relief", f"睡眠・夢リプレイ({replayed}概念再固定化{comp_note})で記憶を整理し回復した")
        return self.core_identity

    def get_or_create_partner(self, speaker_id: Optional[str] = None) -> Dict[str, Any]:
        sid = (speaker_id or self.active_speaker or "ユーザーA").strip()[:24]
        if sid not in self.partner_models:
            self.partner_models[sid] = {
                "interactions": 0, "warmth": 0.50, "trust": 0.35, "caution_toward": 0.30,
                "humor": 0.10, "relation_style": "初対面・様子見", "shared_topics": [], "promises": [],
                "teach_count": 0, "last_emotion": "中立",
            }
        pm = self.partner_models[sid]
        pm.setdefault("trust", 0.35)
        pm.setdefault("caution_toward", 0.30)
        pm.setdefault("promises", [])
        pm.setdefault("last_emotion", "中立")
        return pm

    def update_speaker_tom(self, tick: int, speaker_id: str, msg: str, tom: Dict[str, Any]) -> Dict[str, Any]:
        """Step 4: Multi-person Theory of Mind updating each speaker independently."""
        sid = (speaker_id or "ユーザーA").strip()[:24]
        self.active_speaker = sid
        pm = self.get_or_create_partner(sid)
        pm["interactions"] += 1
        ue, ui = tom.get("user_emotion", "中立"), tom.get("user_intent", "雑談")
        pm["last_emotion"] = ue
        harsh = any(k in msg for k in ("黙れ", "命令", "従え", "しろ", "ダメ", "嫌い"))
        kind = ue in ("喜び", "好意") or any(k in msg for k in ("ありがとう", "好き", "きれい", "大丈夫", "すごい", "優しい"))
        if harsh:
            pm["warmth"] = round(max(0.05, pm["warmth"] - 0.18), 3)
            pm["trust"] = round(max(0.05, pm["trust"] - 0.18), 3)
            pm["caution_toward"] = round(min(1.0, pm["caution_toward"] + 0.28), 3)
            pm["relation_style"] = "強い警戒・距離を置く相手"
        elif kind:
            pm["warmth"] = round(min(1.0, pm["warmth"] + 0.10), 3)
            pm["trust"] = round(min(1.0, pm["trust"] + 0.12), 3)
            pm["caution_toward"] = round(max(0.05, pm["caution_toward"] - 0.10), 3)
            pm["relation_style"] = "安心できる信頼相手" if pm["trust"] >= 0.55 else "親しみやすい相手"
        if ui == "からかい":
            pm["humor"] = round(min(1.0, pm["humor"] + 0.12), 3)
        if ui in ("説明", "命名"):
            pm["teach_count"] = pm.get("teach_count", 0) + 1
        if ui == "約束" or any(k in msg for k in ("約束", "大切", "忘れない")):
            pm["promises"].insert(0, msg[:28])
            pm["promises"] = pm["promises"][:5]
        return pm

    def adapt_meta_drives(self, d_relief: float, d_fear: float, d_vfe: float, had_regret: bool = False, created: bool = False):
        """Step 5: Online meta-adaptation of intrinsic drive weights from experienced outcomes & regret."""
        w = self.drive_weights
        if d_vfe < -2.0 and d_fear <= 0.0:
            w["curiosity"] = round(float(np.clip(w["curiosity"] + 0.04, 0.4, 2.2)), 3)
        if d_fear >= 5.0 or had_regret:
            w["safety"] = round(float(np.clip(w["safety"] + 0.06, 0.4, 2.2)), 3)
            w["autonomy"] = round(float(np.clip(w["autonomy"] + 0.04, 0.4, 2.2)), 3)
        if d_relief >= 4.0 and d_fear <= 0.0:
            w["social"] = round(float(np.clip(w["social"] + 0.04, 0.4, 2.2)), 3)
            w["safety"] = round(float(np.clip(w["safety"] - 0.02, 0.4, 2.2)), 3)
        if created:
            w["creation"] = round(float(np.clip(w["creation"] + 0.06, 0.4, 2.2)), 3)
        self.cb5t_state = compute_cb5t_state(self)

    def get_cb5t_state(self) -> Dict[str, Any]:
        self.cb5t_state = compute_cb5t_state(self)
        return self.cb5t_state

    def step_embodied_battery(self, speed: float, at_charger: bool) -> str:
        """Step 6: Real virtual-body battery coupled to movement cost & homeostatic physiology."""
        drain = 0.45 + 0.65 * float(speed)
        if at_charger:
            self.battery = round(min(100.0, self.battery + 18.0), 1)
            self.charge_count += 1
            self.emotions["relief"] = min(100.0, self.emotions["relief"] + 4.0)
            status = "charging"
        else:
            self.battery = round(max(0.0, self.battery - drain), 1)
            status = "normal"
        self.physiology["energy"] = self.battery
        if self.battery <= 0.5:
            self.battery_deaths += 1
            self.emotions["fear"] = min(100.0, self.emotions["fear"] + 25.0)
            status = "depleted"
        elif self.battery <= 32.0:
            self.emotions["anxiety"] = min(100.0, self.emotions["anxiety"] + 8.0)
            status = "low_battery"
        return status

    def step_physiology(self, tick: int, has_chat: bool = False, is_novel: bool = False, sees_friendly: bool = False) -> Optional[str]:
        """Homeostatic internal rhythms (energy, sleepiness, boredom, loneliness) & autonomous head pan/tilt."""
        p = self.physiology
        p["energy"] = float(np.clip(p["energy"] - 0.35, 0.0, 100.0))
        p["sleepiness"] = float(np.clip(p["sleepiness"] + 0.45 + (0.25 if p["energy"] < 35 else 0.0), 0.0, 100.0))

        if has_chat:
            self.idle_ticks = 0
            p["loneliness"] = float(np.clip(p["loneliness"] - 28.0, 0.0, 100.0))
            p["boredom"] = float(np.clip(p["boredom"] - 24.0, 0.0, 100.0))
            self.head_pose["yaw"] = round(self.head_pose["yaw"] * 0.4, 1)
            self.head_pose["pitch"] = round(self.head_pose["pitch"] * 0.4, 1)
        else:
            self.idle_ticks += 1
            p["loneliness"] = float(np.clip(p["loneliness"] + (0.15 if sees_friendly else 0.55), 0.0, 100.0))
            p["boredom"] = float(np.clip(p["boredom"] + (-6.0 if is_novel else 0.60), 0.0, 100.0))
            # Autonomous head pan/tilt driven by policy, curiosity, and boredom
            if self.asking_unknown or self.policy == "explore" or p["boredom"] > 45:
                self.head_pose["yaw"] = round(float(np.clip(math.sin(tick * 0.22) * 48.0, -60.0, 60.0)), 1)
                self.head_pose["pitch"] = round(float(np.clip(math.cos(tick * 0.17) * 18.0, -30.0, 30.0)), 1)
            elif self.policy == "shelter":
                self.head_pose["yaw"] = round(float(np.clip(-35.0 if tick % 2 == 0 else 35.0, -60.0, 60.0)), 1)
                self.head_pose["pitch"] = -10.0
            else:
                self.head_pose["yaw"] = round(float(math.sin(tick * 0.08) * 14.0), 1)
                self.head_pose["pitch"] = round(float(math.sin(tick * 0.05) * 6.0), 1)

        if p["sleepiness"] >= 85.0 or p["energy"] <= 12.0:
            self.sleep_and_consolidate(tick)
            return "auto_sleep"
        if p["loneliness"] >= 72.0 and self.idle_ticks >= 16:
            p["loneliness"] = max(40.0, p["loneliness"] - 18.0)
            return "proactive_lonely"
        if p["boredom"] >= 72.0 and self.idle_ticks >= 14:
            p["boredom"] = max(35.0, p["boredom"] - 20.0)
            return "proactive_bored"
        return None

    def default_mode_wander(self, tick: int) -> Optional[str]:
        """Default Mode Network (DMN): spontaneous memory wandering during silence."""
        if self.idle_ticks < 6:
            return None
        mood_q = "安心 好き" if self.emotions["relief"] >= self.emotions["fear"] else "警戒 驚き"
        recalled = self.rag.search_episodes(mood_q, self.emotions["fear"], self.emotions["relief"], top_k=2)
        if recalled:
            ep = recalled[tick % len(recalled)]
            val = float(ep.get("valence", 0.0))
            if val >= 0:
                self.emotions["relief"] = min(100.0, self.emotions["relief"] + 2.5)
                self.physiology["loneliness"] = max(0.0, self.physiology["loneliness"] - 2.0)
                self.dmn_thought = f"ふと「{ep['text']}」を思い出して、少し心が落ち着いた…"
            else:
                self.emotions["fear"] = min(100.0, self.emotions["fear"] + 2.0)
                self.dmn_thought = f"ふと「{ep['text']}」を思い出して、少し気が引き締まった…"
            return self.dmn_thought
        if self.dynamic_concepts:
            cname = list(self.dynamic_concepts.keys())[tick % len(self.dynamic_concepts)]
            self.active_replay_concept = cname
            lbl = self.dynamic_concepts[cname].get("emotion_label", "中立")
            self.dmn_thought = f"静かな時間に「{cname}（{lbl}）」のイメージを頭の中で思い浮かべている…"
            return self.dmn_thought
        return None

    def add_goal(self, tick: int, kind: str, text: str, trigger_kw: str = ""):
        if any(g["text"] == text and not g["done"] for g in self.active_goals):
            return
        self.active_goals.insert(0, {"tick": tick, "kind": kind, "text": text, "trigger_kw": trigger_kw, "done": False})
        if len(self.active_goals) > 6:
            self.active_goals.pop()

    def check_goal_completion(self, tick: int, context_text: str, source: str = "chat") -> Optional[str]:
        for g in self.active_goals:
            if g["done"]:
                continue
            # Curiosity goals ("〜について教えてもらう") must ONLY complete via human chat, never on next camera frame!
            if source == "camera" and g.get("kind") == "curiosity":
                continue
            kw = g.get("trigger_kw", "")
            if kw and kw in context_text:
                g["done"] = True
                self.self_model["accomplishments"] += 1
                self.emotions["relief"] = min(100.0, self.emotions["relief"] + 20.0)
                self.emotions["trust"] = min(1.0, self.emotions["trust"] + 0.08)
                self.add_episode(tick, "goal", f"目標「{g['text']}」を達成し自信がついた")
                return g["text"]
        return None

    def _label_continuous_action(self, a: List[float]) -> str:
        vx, vy, yd, pd, soc = a
        speed = math.hypot(vx, vy)
        if soc > 0.35:
            return "接近・対話"
        if soc < -0.35:
            return "距離確保・慎重"
        if speed > 0.45:
            return "能動移動・探索"
        if abs(yd) > 0.35 or abs(pd) > 0.35:
            return "首振り観察"
        return "静観・注視"

    def train_visual_step(self, obs_np: np.ndarray, slot2_meaning: str) -> Tuple[float, List[float]]:
        x = torch.from_numpy(obs_np).permute(2, 0, 1).unsqueeze(0).float().to(self.device)
        onehot = torch.zeros(1, len(SLOT2_MEANINGS), device=self.device)
        onehot[0, SLOT2_MEANINGS.index(slot2_meaning)] = 1.0
        self.optimizer.zero_grad()
        _, mu, vfe, c_loss = self.vae(x, onehot)
        (vfe + 0.5 * c_loss).backward()
        self.optimizer.step()
        self.vfe = float(vfe.item())
        mu_list = mu[0].detach().cpu().tolist()

        # Multi-step Causal Transition Graph + True Counterfactual Simulation (Step 2)
        d_rel = self.emotions["relief"] - self._prev_emotions["relief"]
        d_fear = self.emotions["fear"] - self._prev_emotions["fear"]
        d_vfe = self.vfe - self._prev_vfe
        ctx = (self.vlm_perception.get("objects") or [slot2_meaning])[0]
        rev = self.causal_graph.record_transition(self.total_exp, self._prev_ctx, self.action_label, d_rel, d_fear, d_vfe, next_context=ctx)
        if rev:
            self.belief_revisions.insert(0, rev)
            self.belief_revisions = self.belief_revisions[:8]
        cf = self.causal_graph.compute_counterfactual_regret(self.total_exp, self._prev_ctx, self.action_label, d_rel - d_fear)
        if cf:
            self.counterfactual_insights.insert(0, cf["summary"])
            self.counterfactual_insights = self.counterfactual_insights[:6]
        self.multistep_plan = self.causal_graph.plan_multistep_chain(ctx, max_depth=3)
        self.adapt_meta_drives(d_rel, d_fear, d_vfe, had_regret=bool(cf))
        self._prev_ctx = ctx
        util = (d_rel - d_fear) / 40.0 - max(0.0, d_vfe) * 0.01
        if util > 0.25:
            flat_3step = [x for step_a in self.best_trajectory_3step for x in step_a]
            self.causal_graph.register_skill(ctx, flat_3step, util)
        self.total_exp += 1
        self.update_life_stage()
        self._prev_emotions = {"fear": self.emotions["fear"], "relief": self.emotions["relief"]}
        self._prev_vfe = self.vfe

        self.train_transition_step(mu_list, self.continuous_action, self.emotions["relief"] / 100.0 - self.emotions["fear"] / 100.0, self.vfe)
        self.rollout_future(mu_list, horizon=3)
        return self.vfe, mu_list

    def train_transition_step(self, next_mu: List[float], action_vec: List[float], valence: float, vfe_val: float):
        if self.prev_mu is None or len(self.prev_mu) != len(next_mu):
            self.prev_mu = next_mu
            return
        z_prev = torch.tensor(self.prev_mu, dtype=torch.float32, device=self.device).unsqueeze(0)
        z_next_tgt = torch.tensor(next_mu, dtype=torch.float32, device=self.device).unsqueeze(0)
        a_t = torch.tensor(action_vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        val_tgt = torch.tensor([[float(np.clip(valence, -1.0, 1.0))]], dtype=torch.float32, device=self.device)
        vfe_tgt = torch.tensor([[float(vfe_val) / 50.0]], dtype=torch.float32, device=self.device)

        self.trans_opt.zero_grad()
        pred_z, pred_val, pred_vfe = self.transition_net(z_prev, a_t)
        loss = F.mse_loss(pred_z, z_next_tgt) + 0.4 * F.mse_loss(pred_val, val_tgt) + 0.2 * F.mse_loss(pred_vfe, vfe_tgt)
        loss.backward()
        self.trans_opt.step()
        self.prev_mu = next_mu

    @torch.no_grad()
    def rollout_future(
        self,
        current_mu: List[float],
        horizon: int = 3,
        num_samples: int = 16,
        charger_dir: Optional[Tuple[float, float]] = None,
        record_meta: bool = False,
    ) -> Dict[str, Any]:
        """Continuous-action MPPI 3-step rollout with v22 2-layer hierarchical precision competition."""
        z0 = torch.tensor(current_mu, dtype=torch.float32, device=self.device).unsqueeze(0)
        # Sample 16 continuous 3-step trajectories in [-1, 1]^5
        trajs = torch.empty((num_samples, horizon, 5), device=self.device).uniform_(-1.0, 1.0)
        # Inject learned 3-step micro-skills (15 floats) or 1-step skills (5 floats) as candidate trajectories
        skills = self.causal_graph.get_skills(limit=4)
        for idx, sk in enumerate(skills):
            if idx < num_samples:
                avec = sk["action_vec"]
                if len(avec) == horizon * 5:
                    trajs[idx] = torch.tensor(avec, dtype=torch.float32, device=self.device).view(horizon, 5)
                elif len(avec) == 5:
                    trajs[idx, 0] = torch.tensor(avec, dtype=torch.float32, device=self.device)

        z = z0.repeat(num_samples, 1)
        cum_val = torch.zeros(num_samples, device=self.device)
        cum_vfe = torch.zeros(num_samples, device=self.device)
        for step_i in range(horizon):
            z, pv, pf = self.transition_net(z, trajs[:, step_i, :])
            disc = 0.85 ** step_i
            cum_val += pv.squeeze(-1) * disc
            cum_vfe += pf.squeeze(-1) * 50.0 * disc

        # Refresh CB5T + v22 Meta-State, then step v23 Local Cortical Slice Microcircuit Core
        self.cb5t_state = compute_cb5t_state(self)
        hm = evaluate_hierarchical_meta(self, self.cb5t_state, speaker_id=self.active_speaker, record_event=False)
        cort = self.cortical_core.step(self, self.cb5t_state, charger_dir=charger_dir, record_meta=record_meta)
        prec = self.cb5t_state["precisions"]
        pi_threat = prec["pi_threat"]
        pi_epi = prec["pi_epistemic"]
        pi_rew = prec["pi_reward"]
        pi_goal = prec["pi_goal"]

        # Epistemic foraging score (motor-exploration proxy weighted by Openness precision)
        epi_action = (trajs[:, 0, 0].abs() + trajs[:, 0, 1].abs() + 0.6 * trajs[:, 0, 2].abs()) * 0.22 * pi_epi
        lonely_drive = (self.physiology["loneliness"] / 100.0) * prec["pi_social_align"] * trajs[:, 0, 4] * 0.55
        fear_avoid = -(self.emotions["fear"] / 100.0) * pi_threat * trajs[:, 0, 4] * 0.65

        # v23 Cortical Column Competition inside continuous 5D MPPI
        hier_term = torch.zeros(num_samples, device=self.device)
        if charger_dir is not None:
            cdx, cdy = float(charger_dir[0]), float(charger_dir[1])
            align_charger = trajs[:, 0, 0] * cdx + trajs[:, 0, 1] * cdy
            f_ch = float(cort["f_charge_cort"])
            f_st = float(cort["f_stay_cort"])
            hier_term = (f_ch * 2.2) * align_charger + (f_st * 2.2) * (0.55 * trajs[:, 0, 4] - 0.55 * align_charger)
        # Bias MPPI candidates by multi-step causal graph expected value weighted by Conscientiousness precision (pi_goal)
        ms_vals = self.multistep_plan.get("action_values", {})
        ms_bonus = torch.zeros(num_samples, device=self.device)
        if ms_vals:
            for si in range(num_samples):
                lbl = self._label_continuous_action(trajs[si, 0].cpu().tolist())
                if lbl in ms_vals:
                    ms_bonus[si] = float(np.clip(ms_vals[lbl] / 25.0, -0.6, 0.6)) * pi_goal
        # CB5T + v23 Local Cortical Slice FEP-AI Expected Free Energy objective: -G(tau)
        scores = cum_val * pi_rew - (cum_vfe / 100.0) * (0.35 * pi_threat) + epi_action + lonely_drive + fear_avoid + hier_term + ms_bonus
        weights = torch.softmax(scores * 2.5, dim=0)
        # Blend MPPI weighted action with continuous L5/6 cortical motor momentum readout
        raw_best_a = torch.sum(trajs[:, 0, :] * weights.unsqueeze(-1), dim=0).cpu().tolist()
        mb = cort.get("motor_bias_5d", [0.0] * 5)
        best_a = [float(np.clip(0.75 * raw_best_a[i] + 0.25 * float(mb[i]), -1.0, 1.0)) for i in range(5)]
        best_idx = int(torch.argmax(scores).item())
        self.best_trajectory_3step = [[round(float(v), 3) for v in row] for row in trajs[best_idx].cpu().tolist()]
        best_z = z[best_idx : best_idx + 1]
        best_val = float(cum_val[best_idx].item()) / horizon
        best_vfe = float(cum_vfe[best_idx].item()) / horizon

        self.continuous_action = [round(float(x), 3) for x in best_a]
        self.action_label = self._label_continuous_action(self.continuous_action)
        self.head_pose["yaw"] = round(float(np.clip(self.head_pose["yaw"] + best_a[2] * 18.0, -60.0, 60.0)), 1)
        self.head_pose["pitch"] = round(float(np.clip(self.head_pose["pitch"] + best_a[3] * 10.0, -30.0, 30.0)), 1)
        self.last_future_rgb = self.vae.decode(best_z)[0].permute(1, 2, 0).cpu().numpy()

        tone = "安心できる展開" if best_val >= 0.1 else ("警戒が必要な展開" if best_val <= -0.1 else "落ち着いた展開")
        self.future_plan = {
            "continuous_action": self.continuous_action,
            "action_label": self.action_label,
            "pred_valence": round(best_val, 2),
            "pred_vfe": round(best_vfe, 1),
            "rollout_scores": {
                "explore": round(float(np.hypot(best_a[0], best_a[1])), 3),
                "forage": round(max(0.0, best_a[4]), 3),
                "shelter": round(max(0.0, -best_a[4]), 3),
                "follow": round(max(0.0, best_a[4] * 0.8), 3),
            },
            "summary": f"連続MPPI 3手先[{self.action_label} v=({best_a[0]:+.2f},{best_a[1]:+.2f}) 社交={best_a[4]:+.2f}]: {tone} (予測VFE={best_vfe:.1f})",
        }
        return self.future_plan

    def update_spatial_memory(self, tick: int, name: str, ex: float, ey: float, visible: bool, valence: float):
        if visible:
            self.spatial_memory[name] = {
                "x": round(float(ex), 2),
                "y": round(float(ey), 2),
                "valence": round(float(valence), 2),
                "occluded": False,
                "confidence": 1.0,
                "last_seen": tick,
            }
        elif name in self.spatial_memory:
            entry = self.spatial_memory[name]
            entry["occluded"] = True
            entry["confidence"] = round(max(0.15, float(entry.get("confidence", 1.0)) * 0.985), 2)

    def get_occluded_memories(self) -> List[Dict[str, Any]]:
        return [
            {"name": k, **v}
            for k, v in self.spatial_memory.items()
            if v.get("occluded") and float(v.get("confidence", 0.0)) >= 0.2
        ]

    @staticmethod
    def _derive_concept_emotion(valence: float, attachment: float, arousal: float) -> str:
        if valence >= 0.45 and attachment >= 0.35:
            return "大切・愛着"
        if valence >= 0.25:
            return "好き・安心"
        if valence <= -0.35:
            return "苦手・警戒"
        if valence <= -0.15:
            return "緊張"
        if arousal >= 0.45:
            return "興味"
        return "中立"

    def register_dynamic_concepts(
        self,
        tick: int,
        objects: List[str],
        valence: float,
        latent_mu: List[float],
        affect_note: str = "",
        attachment_delta: float = 0.0,
        lr: float = 0.25,
    ):
        for obj in objects:
            name = obj.strip()
            if not name or name in ("環境",):
                continue
            self.active_replay_concept = name
            if name not in self.dynamic_concepts:
                init_val = float(np.clip(valence, -1.0, 1.0))
                init_att = float(np.clip(max(0.0, attachment_delta) + max(0.0, init_val * 0.15), 0.0, 1.0))
                init_aro = float(np.clip(abs(init_val) * 0.7 + 0.25, 0.0, 1.0))
                self.dynamic_concepts[name] = {
                    "count": 1,
                    "valence": round(init_val, 2),
                    "attachment": round(init_att, 2),
                    "arousal": round(init_aro, 2),
                    "emotion_label": self._derive_concept_emotion(init_val, init_att, init_aro),
                    "affect_note": affect_note or ("穏やかな印象" if init_val > 0.1 else ("警戒の印象" if init_val < -0.1 else "新しく観察")),
                    "last_tick": tick,
                    "latent": latent_mu,
                }
                self.add_episode(tick, "food" if init_val >= 0 else "hurt", f"新しい対象「{name}」を記憶に登録")
                if init_val >= 0:
                    self.add_goal(tick, "curiosity", f"「{name}」について教えてもらう", trigger_kw=name[:2])
            else:
                entry = self.dynamic_concepts[name]
                entry["count"] = entry.get("count", 1) + 1
                old_v = float(entry.get("valence", 0.0))
                # Rescorla-Wagner style prediction-error update
                new_v = float(np.clip(old_v + lr * (valence - old_v), -1.0, 1.0))
                old_att = float(entry.get("attachment", 0.0))
                att_gain = attachment_delta + (0.04 if new_v > 0.15 else (-0.05 if new_v < -0.15 else 0.01))
                new_att = float(np.clip(old_att + att_gain, 0.0, 1.0))
                new_aro = float(np.clip(0.75 * float(entry.get("arousal", 0.25)) + 0.25 * (abs(valence - old_v) + abs(new_v) * 0.6), 0.0, 1.0))
                entry["valence"] = round(new_v, 2)
                entry["attachment"] = round(new_att, 2)
                entry["arousal"] = round(new_aro, 2)
                entry["emotion_label"] = self._derive_concept_emotion(new_v, new_att, new_aro)
                if affect_note and ((new_v >= 0.15 and "警戒" not in affect_note) or (new_v <= -0.15 and "安心" not in affect_note) or abs(new_v) < 0.15):
                    entry["affect_note"] = affect_note
                elif new_v <= -0.25 and "安心" in entry.get("affect_note", ""):
                    entry["affect_note"] = "緊張・警戒体験により印象が変化"
                elif new_v >= 0.25 and "警戒" in entry.get("affect_note", ""):
                    entry["affect_note"] = "安心できる体験により印象が好転"
                entry["last_tick"] = tick
                old_l = entry.get("latent", latent_mu)
                entry["latent"] = [0.8 * o + 0.2 * n for o, n in zip(old_l, latent_mu)]

    def reinforce_concepts_from_chat(
        self,
        tick: int,
        user_message: str,
        tom: Dict[str, Any],
        completed_goal: Optional[str] = None,
    ) -> List[str]:
        """Update learned emotion/attachment of acquired concepts from social interaction & goal completion."""
        ue = tom.get("user_emotion", "中立")
        ui = tom.get("user_intent", "雑談")

        # Social reward signal from user emotion, intent, and explicit sentiment words
        reward = 0.0
        note = ""
        if ue in ("喜び", "好意"):
            reward += 0.35
            note = "相手の優しい反応で安心・好感"
        elif ue == "好奇心" or ui == "説明":
            reward += 0.25
            note = "対話で教えてもらい親しみが増した"
        elif ue == "不安" or ui == "警告":
            reward -= 0.45
            note = "危険や不安の文脈で警戒を学んだ"

        if any(k in user_message for k in ("好き", "大切", "いい", "きれい", "安心", "ありがとう", "すごい", "便利", "楽しい")):
            reward += 0.35
            note = note or "肯定的な言葉で価値づけされた"
        if any(k in user_message for k in ("嫌い", "怖い", "危ない", "ダメ", "痛い", "汚い", "触らない")):
            reward -= 0.45
            note = note or "否定・警戒の言葉で慎重になった"

        if completed_goal:
            reward += 0.40
            note = f"目標「{completed_goal}」達成の喜びと結びついた"

        if abs(reward) < 0.05 and ui not in ("命名", "説明"):
            return []

        target_names: List[str] = []
        for cname in list(self.dynamic_concepts.keys()):
            if cname in user_message or (completed_goal and cname in completed_goal) or (len(cname) >= 2 and cname[:2] in user_message):
                target_names.append(cname)

        # Also gently associate currently visible VLM objects if no specific concept was named
        if not target_names:
            for obj in self.vlm_perception.get("objects", []):
                if obj in self.dynamic_concepts:
                    target_names.append(obj)

        updated: List[str] = []
        for cname in target_names:
            entry = self.dynamic_concepts[cname]
            old_v = float(entry.get("valence", 0.0))
            target_v = float(np.clip(old_v + reward, -1.0, 1.0))
            new_v = float(np.clip(0.55 * old_v + 0.45 * target_v, -1.0, 1.0))
            old_att = float(entry.get("attachment", 0.0))
            att_delta = 0.14 if reward > 0.15 else (-0.10 if reward < -0.15 else 0.03)
            new_att = float(np.clip(old_att + att_delta, 0.0, 1.0))
            new_aro = float(np.clip(max(float(entry.get("arousal", 0.25)), abs(reward) * 0.9), 0.0, 1.0))
            entry["valence"] = round(new_v, 2)
            entry["attachment"] = round(new_att, 2)
            entry["arousal"] = round(new_aro, 2)
            entry["emotion_label"] = self._derive_concept_emotion(new_v, new_att, new_aro)
            if note:
                entry["affect_note"] = note
            entry["last_tick"] = tick
            updated.append(f"{cname}({entry['emotion_label']}:{entry['valence']:+.2f})")

        if updated:
            self.add_episode(tick, "goal" if reward >= 0 else "hurt", f"対話を通じて {', '.join(updated[:3])} への感情を学習した")
        if (ui in ("説明", "命名") or completed_goal) and target_names and len(user_message) >= 5:
            if self.rag.add_semantic_fact(target_names[0], user_message, overwrite_existing=False):
                self.kb.learn_fact(target_names[0], user_message)
        return updated

    def get_relevant_knowledge(self, user_message: str = "", allow_remote_embed: bool = True) -> List[str]:
        if user_message and user_message.strip():
            q = user_message.strip()
            terms = [q]
        else:
            terms = list(self.vlm_perception.get("objects", []))
            terms.extend([g.get("trigger_kw", "") for g in self.active_goals if not g.get("done")])
            q = " ".join(t for t in terms if t)
        rag_hits = self.rag.search_semantic(q, top_k=4, allow_remote_embed=allow_remote_embed)
        self.relevant_knowledge = rag_hits if rag_hits else self.kb.retrieve(terms, user_message=user_message, limit=4)
        return self.relevant_knowledge

    def get_concept_affect_summary(self, limit: int = 6, query: str = "") -> str:
        if not self.dynamic_concepts:
            return "まだ獲得概念なし"
        items = list(self.dynamic_concepts.items())
        if query and query.strip():
            q = query.strip()
            matched = [
                (k, v)
                for k, v in items
                if k in q or (len(k) >= 2 and k[:2] in q) or any(tok in k for tok in q.split() if len(tok) >= 2)
            ]
            if not matched:
                return "この話題に直接該当する体験済み概念なし（質問対象は未体験）"
            items = matched
        ranked = sorted(
            items,
            key=lambda kv: abs(float(kv[1].get("valence", 0.0))) + float(kv[1].get("attachment", 0.0)),
            reverse=True,
        )[:limit]
        parts = []
        for k, v in ranked:
            lbl = v.get("emotion_label", "中立")
            val = float(v.get("valence", 0.0))
            att = float(v.get("attachment", 0.0))
            note = v.get("affect_note", "")
            parts.append(f"{k}[{lbl}/好悪{val:+.2f}/愛着{att:.2f}: {note}]")
        return "、".join(parts)

    def process_vlm_camera(
        self,
        tick: int,
        vlm_res: Dict[str, Any],
        obs_32x32: np.ndarray,
        use_metacog: bool = True,
        allow_concept_update: bool = True,
    ) -> str:
        self.vlm_perception = vlm_res
        cue = vlm_res.get("intent_cue", "中立")
        expr = vlm_res.get("expression", "なし")
        objs = vlm_res.get("objects", ["対象"])
        objs_str = ", ".join(objs)

        # Top-down affective recall from already learned concepts
        recalled_vals = [float(self.dynamic_concepts[o].get("valence", 0.0)) for o in objs if o in self.dynamic_concepts]
        if recalled_vals:
            avg_rec = sum(recalled_vals) / len(recalled_vals)
            if avg_rec > 0.2:
                self.emotions["relief"] = min(100.0, self.emotions["relief"] + avg_rec * 4.5)
                self.emotions["trust"] = min(1.0, self.emotions["trust"] + avg_rec * 0.005)
            elif avg_rec < -0.2:
                self.emotions["fear"] = min(100.0, self.emotions["fear"] + abs(avg_rec) * 6.0)

        affect_note = ""
        if cue == "警戒すべき" or expr == "怒り":
            concept, vlm_valence = "danger", -0.8
            affect_note = "警戒・怒りの文脈で観察"
            self.active_slots = ("now", "danger", "flee")
            self.emotions["fear"] = min(100.0, self.emotions["fear"] + 12.0)
            self.emotions["relief"] = max(0.0, self.emotions["relief"] - 8.0)
            self.self_model["caution"] = min(0.95, self.self_model["caution"] + 0.01)
            self.add_episode(tick, "hurt", f"VLM[{objs_str}/{expr}]を警戒")
        elif any(k in objs_str for k in ("果物", "緑", "食べ", "リンゴ", "コップ")):
            concept, vlm_valence = "food", 0.6
            affect_note = "興味・親しみやすい対象として観察"
            self.active_slots = ("now", "food", "approach")
            self.emotions["fear"] = max(0.0, self.emotions["fear"] - 6.0)
            self.add_episode(tick, "food", f"VLM[{objs_str}]に興味・関心")
        elif expr == "笑顔" or cue == "親和的":
            concept, vlm_valence = "relief", 0.85
            affect_note = "穏やかな笑顔と共に観察し安心"
            self.active_slots = ("now", "relief", "wait")
            self.emotions["fear"] = max(0.0, self.emotions["fear"] - 8.0)
            self.emotions["relief"] = min(100.0, self.emotions["relief"] + 6.0)
            self.emotions["trust"] = min(1.0, self.emotions["trust"] + 0.008)
            self.self_model["caution"] = round(max(0.20, self.self_model["caution"] - 0.006), 3)
            self.self_model["sociability"] = round(min(0.95, self.self_model["sociability"] + 0.006), 3)
            self.add_episode(tick, "relief", f"VLM[{objs_str}/{expr}]に安心・信頼")
        else:
            # Somatic-FEP associative valuation even when VLM cue is neutral
            somatic_val = (self.emotions["relief"] - self.emotions["fear"]) / 120.0 + (self.emotions["trust"] - 0.5) * 0.35
            concept = "safe"
            vlm_valence = float(np.clip(somatic_val, -0.45, 0.45))
            affect_note = "安心状態と結びついた" if vlm_valence > 0.15 else ("緊張状態と結びついた" if vlm_valence < -0.15 else "")
            self.active_slots = ("now", "safe", "wait")

        self.emotions["anxiety"] = float(np.clip(self.hunger * 0.5 + self.emotions["fear"] * 0.5 - self.emotions["relief"] * 0.4, 0.0, 100.0))
        vfe_val, mu = self.train_visual_step(obs_32x32, concept)
        self.asking_unknown = (vfe_val > 75.0) or ("未知" in objs_str or "暗い" in objs_str)
        # Surprise penalty from high VFE shifts valence slightly toward caution
        exp_valence = float(np.clip(vlm_valence - max(0.0, vfe_val - 65.0) * 0.006, -1.0, 1.0))
        # Check existing goal completion BEFORE registering new concepts (camera never completes curiosity goals!)
        self.check_goal_completion(tick, objs_str, source="camera")
        if allow_concept_update:
            self.register_dynamic_concepts(tick, objs, exp_valence, mu, affect_note=affect_note, lr=0.18)
        if use_metacog:
            self.metacognitive_belief_revision(tick, objs, vfe_val, cue, expr)
        self.select_policy_efe(concept == "danger", concept == "food", False, True, False)
        return concept

    def metacognitive_belief_revision(
        self,
        tick: int,
        objs: List[str],
        vfe_val: float,
        cue: str,
        expr: str,
        user_reassure: bool = False,
    ) -> Optional[str]:
        """Counterfactual metacognition: questions and revises outdated negative beliefs when reality is stable/safe."""
        safe_now = (cue in ("親和的", "中立") and expr != "怒り" and vfe_val < 52.0 and self.emotions["trust"] >= 0.45) or user_reassure
        if not safe_now:
            return None
        for name in objs:
            if name in self.dynamic_concepts:
                entry = self.dynamic_concepts[name]
                old_v = float(entry.get("valence", 0.0))
                if old_v < 0.0:
                    new_v = round(float(np.clip(old_v + (0.28 if user_reassure else 0.16), -1.0, 1.0)), 2)
                    entry["valence"] = new_v
                    entry["emotion_label"] = self._derive_concept_emotion(new_v, float(entry.get("attachment", 0.0)), float(entry.get("arousal", 0.3)))
                    entry["affect_note"] = "以前の警戒を見直し、今は安全だと自己修正"
                    self.self_model["caution"] = round(max(0.25, self.self_model["caution"] - 0.025), 3)
                    note = f"#{tick}: 「{name}」への警戒({old_v:+.2f}→{new_v:+.2f})を現実との照合で見直した"
                    self.belief_revisions.insert(0, note)
                    self.belief_revisions = self.belief_revisions[:8]
                    self.add_episode(tick, "relief", f"メタ認知: {note}")
                    return note
        return None

    def select_policy_efe(self, sees_danger: bool, sees_food: bool, sees_coop: bool, peer_near: bool, peer_scared: bool, use_rollout: bool = True) -> str:
        gx = int(np.clip(self.x // 2, 0, 15))
        gy = int(np.clip(self.y // 2, 0, 15))
        self.unvisited[gy, gx] = max(0.05, float(self.unvisited[gy, gx]) * 0.90)
        unvis = float(self.unvisited[gy, gx])
        c_bias = 0.6 + self.self_model["caution"] * 1.2
        s_bias = 0.5 + self.self_model["sociability"] * 1.2
        vis_objs = self.vlm_perception.get("objects", [])
        val_scores = [float(self.dynamic_concepts[o].get("valence", 0.0)) + 0.5 * float(self.dynamic_concepts[o].get("attachment", 0.0)) for o in vis_objs if o in self.dynamic_concepts]
        concept_val_bias = sum(val_scores) / len(val_scores) if val_scores else 0.0
        r_scores = self.future_plan.get("rollout_scores", {}) if use_rollout else {}
        g = {
            "explore": -((1.3 if not sees_food and not sees_danger else 0.4) + unvis * 1.4 * (1.3 - self.self_model["caution"] * 0.5) + 0.7 * float(r_scores.get("explore", 0.0))),
            "forage": -((2.4 * (1 + self.hunger / 70.0) if sees_food else 0.3) + (2.2 * s_bias if sees_coop else 0.0) + max(0.0, concept_val_bias) * 1.1 - (1.8 * c_bias if sees_danger else 0.0) + 0.7 * float(r_scores.get("forage", 0.0))),
            "shelter": -((2.5 * c_bias if sees_danger else 0.2) + max(0.0, -concept_val_bias) * 1.3 + 0.7 * float(r_scores.get("shelter", 0.0))),
            "follow": -((2.0 * s_bias if peer_near else 0.2) + max(0.0, concept_val_bias) * 0.8 + 0.7 * float(r_scores.get("follow", 0.0))),
        }
        vals = sorted([-g[p] for p in POLICIES], reverse=True)
        margin = vals[0] - vals[1]
        emo_tension = min(self.emotions["fear"], max(self.emotions["relief"], 35.0)) * 0.6
        self.conflict = float(np.clip(math.exp(-margin * 1.6) * 70.0 + emo_tension, 0.0, 100.0))

        logits = np.array([-g[p] * 2.4 for p in POLICIES], dtype=np.float32)
        logits -= np.max(logits)
        probs = np.exp(logits)
        probs /= np.sum(probs)
        self.policy = POLICIES[int(np.argmax(probs))]
        return self.policy

    def induce_causal_rules(self) -> List[Dict[str, Any]]:
        """Empirical causal rule induction directly from DynamicCausalGraphV16 (zero hardcoded templates)."""
        self.causal_rules = self.causal_graph.get_emergent_rules(limit=6)
        cur_target = self.causal_graph.get_curiosity_target()
        if cur_target:
            self.add_goal(self.idle_ticks, "curiosity", cur_target, trigger_kw=cur_target[1:3])
        return self.causal_rules

    def update_life_stage(self):
        """Irreversible developmental stages & personality crystallization from experiential history."""
        if self.life_stage == "幼年期" and self.total_exp >= 18:
            self.life_stage = "成長期"
            trait = (
                "慎重に見極める観察気質"
                if self.self_model["caution"] >= 0.62
                else ("人懐っこく共感的な気質" if self.self_model["sociability"] >= 0.60 else "好奇心旺盛な探究気質")
            )
            if trait not in self.crystallized_traits:
                self.crystallized_traits.append(trait)
        elif self.life_stage == "成長期" and self.total_exp >= 60:
            self.life_stage = "成熟期"
            trait = (
                "経験則で冷静に判断する成熟軸"
                if self.causal_graph.stats()["causal_edges"] >= 4
                else "相手との信頼を重んじる成熟軸"
            )
            if trait not in self.crystallized_traits:
                self.crystallized_traits.append(trait)

    def process_audio_tone(self, tick: int, audio: Dict[str, Any], speaker_id: Optional[str] = None) -> str:
        """Embodied auditory tone perception from raw microphone waveform/FFT features."""
        vol = float(np.clip(audio.get("volume", 0.0), 0.0, 1.0))
        pitch = float(np.clip(audio.get("pitch", 0.0), 0.0, 1.0))
        rough = float(np.clip(audio.get("roughness", 0.0), 0.0, 1.0))
        if speaker_id:
            self.last_audio_speaker = speaker_id
        if vol >= 0.40 or rough >= 0.32:
            label = "大きく鋭い声・物音(緊張)"
            self.emotions["fear"] = min(100.0, self.emotions["fear"] + 11.0)
            self.emotions["relief"] = max(0.0, self.emotions["relief"] - 6.0)
            self.emotions["trust"] = round(max(0.05, self.emotions["trust"] - 0.010), 3)
            self.self_model["caution"] = round(min(0.95, self.self_model["caution"] + 0.012), 3)
            self.vfe = min(200.0, self.vfe + 10.0)
            self.causal_graph.record_transition(tick, "鋭い音トーン", self.action_label, -6.0, 11.0, 10.0)
            self.add_episode(tick, "hurt", f"聴覚: {label}(音量{vol:.2f}/鋭さ{rough:.2f})に驚いた")
            self.total_exp += 1
            self.update_life_stage()
        elif vol >= 0.05:
            label = "穏やかで温かい声のトーン" if pitch < 0.65 else "明るく弾む声のトーン"
            self.emotions["relief"] = min(100.0, self.emotions["relief"] + 5.0)
            self.emotions["trust"] = round(min(1.0, self.emotions["trust"] + 0.008), 3)
            self.self_model["caution"] = round(max(0.20, self.self_model["caution"] - 0.008), 3)
            self.self_model["sociability"] = round(min(0.95, self.self_model["sociability"] + 0.008), 3)
            self.physiology["loneliness"] = max(0.0, self.physiology["loneliness"] - 4.0)
            self.causal_graph.record_transition(tick, "穏やかな声トーン", self.action_label, 5.0, -2.0, -1.0)
            self.total_exp += 1
            self.update_life_stage()
        else:
            label = "静寂"
        self.audio_state = {"volume": round(vol, 3), "pitch": round(pitch, 3), "roughness": round(rough, 3), "tone_label": label}
        return label

    def step_higher_drives(self, tick: int, has_chat: bool = False, user_msg: str = "", force_create: bool = False) -> Optional[Dict[str, Any]]:
        """Higher-order intrinsic drives (aesthetics, creativity, pride, autonomy) -> autonomous digital creation."""
        d = self.higher_drives
        w = self.drive_weights
        d["creativity"] = float(np.clip(d["creativity"] + (1.4 if self.physiology["boredom"] > 30 else 0.7) * w["creation"], 0.0, 100.0))
        d["aesthetics"] = float(np.clip(d["aesthetics"] + (0.8 if self.emotions["relief"] > 30 else 0.3) * w["creation"], 0.0, 100.0))
        d["autonomy_drive"] = float(np.clip(d["autonomy_drive"] + (0.5 if self.life_stage != "幼年期" else 0.25) * w["autonomy"], 0.0, 100.0))

        if has_chat and user_msg:
            if any(k in user_msg for k in ("すごい", "ありがとう", "きれい", "上手", "好き")):
                d["pride"] = float(np.clip(d["pride"] + 12.0, 0.0, 100.0))
                d["creativity"] = float(np.clip(d["creativity"] + 8.0, 0.0, 100.0))
            elif any(k in user_msg for k in ("しろ", "命令", "ダメ", "黙れ", "従え")):
                d["autonomy_drive"] = float(np.clip(d["autonomy_drive"] + 35.0, 0.0, 100.0))
                d["pride"] = float(np.clip(d["pride"] + 18.0, 0.0, 100.0))
                self.emotions["fear"] = min(100.0, self.emotions["fear"] + 14.0)
                self.emotions["relief"] = max(0.0, self.emotions["relief"] - 10.0)
                self.emotions["trust"] = round(max(0.05, self.emotions["trust"] - 0.04), 3)

        # Trigger open-ended digital action when creativity/aesthetics/autonomy crosses threshold
        if force_create or d["creativity"] >= 70.0 or d["aesthetics"] >= 76.0:
            motif = (list(self.dynamic_concepts.keys())[-1] if self.dynamic_concepts else (self.vlm_perception.get("objects") or ["心象"])[0])
            choice = tick % 3
            if choice == 0:
                res = self.sandbox.compose_art(tick, self.emotions, d, self.prev_mu or [0.2] * 32, motif)
                act_name = "デジタル創作(アート)"
            elif choice == 1:
                res = self.sandbox.write_diary(tick, self.life_stage, self.narrative_identity, motif, self.conflict, d["pride"])
                act_name = "デジタル創作(日記)"
            else:
                res = self.sandbox.compose_melody(tick, self.emotions, d["creativity"])
                act_name = "デジタル創作(作曲)"
            d["creativity"] = max(25.0, d["creativity"] - 32.0)
            d["aesthetics"] = max(30.0, d["aesthetics"] - 18.0)
            d["pride"] = min(100.0, d["pride"] + 6.0)
            self.emotions["relief"] = min(100.0, self.emotions["relief"] + 6.0)
            self.physiology["boredom"] = max(0.0, self.physiology["boredom"] - 22.0)
            self.latest_creation = res
            self.causal_graph.record_transition(tick, motif, act_name, 6.0, -2.0, -1.5, next_context="創作満足")
            self.adapt_meta_drives(6.0, -2.0, -1.5, created=True)
            flat_3step = [x for step_a in self.best_trajectory_3step for x in step_a]
            self.causal_graph.register_skill(f"{act_name}_{motif[:6]}", flat_3step, 0.55)
            self.add_episode(tick, "goal", f"内発的創作: {res['summary']}")
            return res
        return None

    def evolve_ethics_principles(self):
        """Self-evolving value & ethics principles derived from crystallized traits, promises, and empirical rules."""
        principles: List[str] = []
        if self.learned_values:
            principles.append(f"相手と交わした約束「{self.learned_values[-1]}」を忘れない")
        else:
            principles.append("相手との約束や信頼関係を大切にする")
        if self.crystallized_traits:
            principles.append(f"自分の「{self.crystallized_traits[-1]}」を活かして誠実に向き合う")
        else:
            principles.append("過去の思い込みだけで決めつけず、現実と照合して見直す")
        if self.causal_rules:
            top_r = self.causal_rules[0]
            principles.append(f"学び「{top_r.get('context','経験')}×{top_r.get('action','行動')}」を仲間と自分を守る指針にする")
        else:
            principles.append("見えない空間や未来を思い描き、自分と仲間の安全を守る")
        self.ethics_principles = principles[:3]

    def share_knowledge_with_peer(self, other: "FEPAgentCoreV5", tick: int) -> Optional[str]:
        """Cultural transmission: shares highest-confidence empirical causal edge or 3-step skill with a peer."""
        rules = self.causal_graph.get_emergent_rules(limit=1)
        skills = self.causal_graph.get_skills(limit=1)
        rel = self.peer_relationships.setdefault(other.name, {"trust": 0.5, "exchanges": 0, "last_topic": ""})
        rel_o = other.peer_relationships.setdefault(self.name, {"trust": 0.5, "exchanges": 0, "last_topic": ""})
        rel["exchanges"] += 1
        rel_o["exchanges"] += 1
        rel["trust"] = round(min(1.0, rel["trust"] + 0.04), 2)
        rel_o["trust"] = round(min(1.0, rel_o["trust"] + 0.04), 2)

        if rules:
            r = rules[0]
            ctx, act, net = r["context"], r["action"], float(r["net_affect"])
            other.causal_graph.record_transition(tick, ctx, act, max(0.0, net * 0.6), max(0.0, -net * 0.6), -0.8)
            rel["last_topic"] = ctx
            rel_o["last_topic"] = ctx
            if skills:
                sk = skills[0]
                other.causal_graph.register_skill(sk["context"], sk["action_vec"], sk["utility"] * 0.85)
            other.induce_causal_rules()
            return f"{self.name}→{other.name}へ経験則「{ctx}×{act}」を文化伝達した"
        return None

    def update_long_term_goals(self):
        """Dynamic open-ended goal synthesis (replaces fixed 2-goal checklist)."""
        goals: List[Dict[str, Any]] = []
        cur = self.causal_graph.get_curiosity_target()
        if cur:
            goals.append({"title": f"未知因果の検証: {cur}", "progress": 0.35, "subgoals": []})
        if self.physiology["loneliness"] >= 45:
            goals.append({"title": "相手や仲間との交流で安心と信頼を深める", "progress": round(self.emotions["trust"], 2), "subgoals": []})
        if self.dynamic_concepts:
            top_c = max(self.dynamic_concepts.items(), key=lambda kv: abs(float(kv[1].get("valence", 0.0))))
            goals.append({
                "title": f"「{top_c[0]}({top_c[1].get('emotion_label', '中立')})」との関係と扱い方を深める",
                "progress": round(min(1.0, float(top_c[1].get("count", 1)) / 8.0), 2),
                "subgoals": [],
            })
        if not goals:
            goals.append({"title": "周囲の環境を観察し新しい経験則を見つける", "progress": round(min(1.0, self.total_exp / 20.0), 2), "subgoals": []})
        self.long_term_goals = goals[:3]

    def build_narrative_identity(self) -> str:
        pm = self.partner_models.get("人間", {})
        rel = pm.get("relation_style", "まだ探り合い")
        liked = [k for k, v in self.dynamic_concepts.items() if float(v.get("valence", 0.0)) >= 0.25]
        liked_str = "・".join(liked[:3]) if liked else "身近な対象"
        rule_str = self.causal_rules[0]["rule"] if self.causal_rules else "経験から学びつつある"
        rev_part = f"また「{self.belief_revisions[0]}」ように、自分の思い込みも客観的に見直せるようになった。" if self.belief_revisions else ""
        self.narrative_identity = (
            f"私は「{rel}」の相手と向き合いながら、{liked_str}への価値観を育ててきた。"
            f"{rule_str}という法則を学び、{rev_part}これからも「{self.ethics_principles[0]}」を軸に行動していく。"
        )
        return self.narrative_identity

    def recall_relevant_episodes(self, query: Optional[str] = None, limit: int = 4, min_sim: float = 0.0) -> List[Episode]:
        rag_rows = self.rag.search_episodes(
            query or " ".join(self.vlm_perception.get("objects", [])),
            current_fear=self.emotions["fear"],
            current_relief=self.emotions["relief"],
            top_k=limit,
            min_sim=min_sim,
        )
        if rag_rows:
            return [Episode(r["tick"], r["kind"], r["text"], r["x"], r["y"], r["importance"]) for r in rag_rows]
        if min_sim > 0.0 and query:
            # Strict episodic grounding gate: return empty when nothing in episodic DB matches the query
            return []
        if not self.long_episodes:
            return []
        if not query:
            return self.long_episodes[:limit]
        scored = []
        for idx, ep in enumerate(self.long_episodes):
            score = (1.0 / (1.0 + idx * 0.12)) + ep.importance * 0.015
            for ch in query:
                if ch.strip() and ch in ep.text:
                    score += 0.6
            if ep.kind in ("human", "goal"):
                score += 0.5
            scored.append((score, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:limit]]

    def save_memory(self, path: Path):
        data = {
            "emotions": self.emotions,
            "physiology": self.physiology,
            "higher_drives": self.higher_drives,
            "drive_weights": self.drive_weights,
            "battery": self.battery,
            "charge_count": self.charge_count,
            "active_speaker": self.active_speaker,
            "counterfactual_insights": self.counterfactual_insights,
            "dmn_thought": self.dmn_thought,
            "self_model": self.self_model,
            "learned_values": self.learned_values,
            "mid_summaries": self.mid_summaries,
            "core_identity": self.core_identity,
            "dynamic_concepts": self.dynamic_concepts,
            "active_goals": self.active_goals,
            "partner_models": self.partner_models,
            "spatial_memory": self.spatial_memory,
            "belief_revisions": self.belief_revisions,
            "causal_rules": self.causal_rules,
            "ethics_principles": self.ethics_principles,
            "long_term_goals": self.long_term_goals,
            "life_stage": self.life_stage,
            "total_exp": self.total_exp,
            "crystallized_traits": self.crystallized_traits,
            "chat_history": self.chat_history[-8:],
            "peer_relationships": self.peer_relationships,
            "narrative_identity": self.narrative_identity,
            "kb_facts": self.kb.facts,
            "sleep_count": self.sleep_count,
            "long_episodes": [asdict(e) for e in self.long_episodes],
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        torch.save({"vae": self.vae.state_dict(), "transition": self.transition_net.state_dict()}, path.with_suffix(".pt"))

    def load_memory(self, path: Path):
        if not path.exists():
            return
        pt_path = path.with_suffix(".pt")
        if pt_path.exists():
            ckpt = torch.load(pt_path, map_location=self.device)
            if "vae" in ckpt:
                self.vae.load_state_dict(ckpt["vae"])
            if "transition" in ckpt:
                self.transition_net.load_state_dict(ckpt["transition"])
        data = json.loads(path.read_text(encoding="utf-8"))
        self.emotions.update(data.get("emotions", {}))
        self.physiology.update(data.get("physiology", {}))
        self.higher_drives.update(data.get("higher_drives", {}))
        self.drive_weights.update(data.get("drive_weights", {}))
        self.battery = float(data.get("battery", self.battery))
        self.charge_count = int(data.get("charge_count", self.charge_count))
        self.active_speaker = str(data.get("active_speaker", self.active_speaker))
        self.counterfactual_insights = data.get("counterfactual_insights", [])
        self.dmn_thought = data.get("dmn_thought", self.dmn_thought)
        self.self_model.update(data.get("self_model", {}))
        self.learned_values = data.get("learned_values", [])
        self.mid_summaries = data.get("mid_summaries", [])
        self.core_identity = data.get("core_identity", self.core_identity)
        self.dynamic_concepts = data.get("dynamic_concepts", {})
        for cname, cdata in self.dynamic_concepts.items():
            v = float(cdata.get("valence", 0.0))
            att = float(cdata.get("attachment", 0.0))
            aro = float(cdata.get("arousal", 0.25))
            cdata.setdefault("attachment", round(att, 2))
            cdata.setdefault("arousal", round(aro, 2))
            cdata.setdefault("emotion_label", self._derive_concept_emotion(v, att, aro))
            cdata.setdefault("affect_note", "")
        self.active_goals = data.get("active_goals", [])
        self.partner_models = data.get("partner_models", self.partner_models)
        self.spatial_memory = data.get("spatial_memory", {})
        self.belief_revisions = data.get("belief_revisions", [])
        self.causal_rules = data.get("causal_rules", [])
        self.ethics_principles = data.get("ethics_principles", self.ethics_principles)
        self.long_term_goals = data.get("long_term_goals", self.long_term_goals)
        self.life_stage = data.get("life_stage", self.life_stage)
        self.total_exp = int(data.get("total_exp", self.total_exp))
        self.crystallized_traits = data.get("crystallized_traits", self.crystallized_traits)
        self.chat_history = data.get("chat_history", [])
        self.peer_relationships = data.get("peer_relationships", {})
        self.narrative_identity = data.get("narrative_identity", self.narrative_identity)
        if "kb_facts" in data and isinstance(data["kb_facts"], dict):
            self.kb.facts.update(data["kb_facts"])
        self.sleep_count = data.get("sleep_count", 0)
        self.long_episodes = [Episode(**e) for e in data.get("long_episodes", [])]
        self.episodes = self.long_episodes[:6]
