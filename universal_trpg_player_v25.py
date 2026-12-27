"""
Meu Universal TRPG Player Core (v25 Adapter on Meu v24 Organism Stack)
Author: O-lra | System: Meu

Purpose:
  Turns Meu into a commercial-grade, scenario-agnostic AI TRPG Player (PL / Companion PC)
  that can join ANY existing TRPG scenario (Call of Cthulhu 6e/7e, Shinobigami, Insane,
  Emoklore, Murder Mystery, SW2.5, or BOOTH solo/duet scenarios) WITHOUT hard-coded scenario scripts
  and WITHOUT bundling copyrighted scenario text.

Core Capabilities:
  1. 768d Zero-Dictionary Handout (HO) Bayesian Awakening:
     - Paste any free-text Handout (HO) at session start -> Meu embeds it in 768d space as P_0(ho_intact) = 0.84.
     - Automatically builds latent doubt hypotheses (or embeds optional custom hypotheses) in 768d space.
     - As GM narrations / table chat logs arrive, computes 768d semantic affinity & contradiction margin
       weighted by CB5T Openness precision gamma(O), detecting false HOs / hidden truths autonomously!
  2. BCDice-Compatible Roller & Somatic SAN / Madness Coupling:
     - Supports CoC6 (`CCB<=N`), CoC7 (`CC<=N`), 2D6 (`2D6>=N` Shinobigami/Insane), Emoklore (`DM<=N`), and SAN checks.
     - Autonomously proposes which skill to roll from 768d scene-to-skill matching.
     - Criticals, Fumbles, and SAN loss directly drive Meu's VFE, Fear, Relief, and Cortical Reverberation.
  3. CCFOLIA (ココフォリア) 1-Click Integration & Persistent Explorer ("継続探索者"):
     - Exports official CCFOLIA Clipboard Character JSON (`kind: "character"`) for instant Ctrl+V board spawn.
     - Parses multi-line CCFOLIA `[メイン] GM : ...` chat logs directly.
     - Carries over Meu's relationship ToM, crystallized traits, and episodic memories across scenarios.
"""

from __future__ import annotations
import json
import math
import random
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from rag_store_v14 import embed_batch, embed_text


# General-purpose, scenario-independent 768d cognitive dissonance prototypes
# (Zero scenario-specific nouns — works across Horror, Mystery, Sci-Fi, Fantasy, Modern)
UNIVERSAL_DOUBT_ARCHETYPES: Dict[str, Dict[str, Any]] = {
    "hidden_identity_or_memory": {
        "label_jp": "自己の正体・記憶・経歴の偽装（裏設定の疑い）",
        "prior": 0.08,
        "exemplars": [
            "あなたの記憶や過去の経歴には人工的に消去・改ざんされた空白の痕跡がある",
            "資料やカルテ、極秘の記録簿にあなたの顔写真や名前が全く別の正体や被験体として記されていた",
            "自分の身体や皮膚、持ち物を調べると、人間にはない刻印や普段の役割と矛盾する構造が浮かび上がる",
            "あなたは本当は一般市民ではなく、記憶を封じられて街へ放たれた儀式の器やクローンとして作られた存在だ",
            "防犯記録や古い写真を見ると、自分が眠っていたはずの時刻や過去に全く別の行動をしていた証拠が映っている",
            "思い出した記憶と配布されていた経歴が食い違っており、本当の素性が隠されていたと判明する",
        ],
    },
    "betrayal_or_trap": {
        "label_jp": "依頼・同行者・前提状況の裏切り／罠の疑い",
        "prior": 0.08,
        "exemplars": [
            "今回の任務や依頼は最初から嘘の罠であり、あなたをおとりの生贄として利用し口封じに抹殺する裏切り命令だった",
            "本部や主君、味方だと思っていた組織が裏で秘密の封鎖計画や爆破・証拠隠滅の密書を進めていた",
            "安全だと説明されていた箱や場所の前提は偽りで、危険な爆弾や生贄儀式に巻き込まれている",
            "渡された指令書やハンドアウトの使命は表面上の建前にすぎず、護衛ごと切り捨てる真の目的が隠蔽されている",
            "味方のはずの部隊に包囲され、最初から捨て駒として売られていた決定的な証拠が見つかる",
            "このまま言われた通りの使命に従うと、裏切られて見捨てられ犠牲になる危険が迫っている",
        ],
    },
}

# Scenario-independent continuity / mundane exploration prototypes (prevents false alarms on normal chat)
MUNDANE_CONTINUITY_EXEMPLARS: List[str] = [
    "予定通り周囲の部屋や廊下、街道を歩いて通常の探索を進める",
    "挨拶を交わして自己紹介し、これから一緒に協力して調査しようと穏やかに話し合う",
    "駅を降りて建物の玄関やロビーに入り、お茶を飲んで静かに一息つく",
    "街道や並木道を歩き、茶屋や休憩所で地図を広げてルートを確認する",
    "天気や時間帯、窓の外の景色など日常的で落ち着いた情景が広がっている",
    "特に不審な矛盾や異常はなく、事前の説明通りの平穏な光景が確認できる",
    "ありがとう、無理せず一緒に気をつけて先へ進もうと声をかけ合う",
]

# Universal 768d Skill Semantic Descriptions for autonomous TRPG skill proposal
SKILL_SEMANTIC_ANCHORS: Dict[str, str] = {
    "目星": "部屋の机や棚、床の痕跡、隠された違和感や小さな手掛かりを視覚で注意深く観察して探す",
    "聞き耳": "扉の向こうの足音や微かな物音、ひそひそ声、機械の異音や呼吸音に耳を澄ませて聴く",
    "図書館": "本棚の書籍や古い資料、新聞記事、日誌やデータベースを読んで記録や歴史を調べる",
    "心理学": "会話相手の表情や声の震え、視線の泳ぎから嘘や隠し事、本音や動揺を見抜く",
    "説得": "動揺している相手や警戒している人物に誠実に言葉を尽くして協力を求め納得させる",
    "医学": "怪我人や倒れている人の傷跡、死因、カルテや薬品の状態を医学的に診察・手当てする",
    "オカルト": "奇妙な魔法陣や古びた呪符、伝承や儀式、超常現象の不気味な意味を知識から推測する",
    "機械修理": "壊れた端末や配電盤、扉のロック機構や機械装置の構造を調べて修理・解除する",
    "回避": "突然襲いかかってくる攻撃や崩落、罠や怪物の突進から咄嗟に身をかわして逃げる",
}

PRESET_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "coc6_school": {
        "system": "CoC6",
        "scenario_title": "（例）旧校舎の七不思議 — CoC 6版",
        "pc_name": "Meu（継続探索者）",
        "ho_title": "HO1：普通の高校2年生・オカルト部員",
        "ho_text": (
            "あなたはごく普通の高校2年生だ。幼馴染の相棒と一緒に、放課後の旧校舎へ七不思議の取材に来た。"
            "超常現象や事件とは無縁の平和な学生生活を送っており、旧校舎には今回が初めての立ち入りのはずだ。"
        ),
        "custom_hypotheses": [],
        "stats": {"HP": 11, "MP": 12, "SAN": 62, "MAX_SAN": 62},
        "skills": {"目星": 75, "聞き耳": 70, "図書館": 65, "心理学": 55, "説得": 65, "オカルト": 50, "回避": 48},
    },
    "shinobigami_escort": {
        "system": "Shinobigami",
        "scenario_title": "（例）夜汽車の密使 — シノビガミ（秘密HO制）",
        "pc_name": "Meu（下忍）",
        "ho_title": "PC1【使命】：貴人を無事に終着駅まで護衛する",
        "ho_text": (
            "あなたの使命は列車に乗った貴人と封印箱を終着駅まで無事に護衛することだ。"
            "上層部からは『封印箱の中身は平和条約の書状であり、決して開けてはならない』とだけ伝えられている。"
        ),
        "custom_hypotheses": [
            {
                "id": "box_is_bomb_decoy",
                "label_jp": "封印箱の正体は列車ごと消す呪術爆弾であり自分も口封じ対象",
                "description": "封印箱の中身は条約書ではなく列車ごと吹き飛ばす呪術爆弾であり、上層部は護衛ごと証拠隠滅するつもりだ",
            }
        ],
        "stats": {"HP": 6, "MP": 6, "SAN": 70, "MAX_SAN": 70},
        "skills": {"目星": 70, "聞き耳": 75, "心理学": 70, "回避": 65, "機械修理": 55},
    },
    "madamis_mansion": {
        "system": "Madamis",
        "scenario_title": "（例）雪山の洋館殺人事件 — マーダーミステリー",
        "pc_name": "Meu（助手）",
        "ho_title": "配布シート：探偵の忠実な記録助手",
        "ho_text": (
            "あなたは名探偵に雇われて半年になる真面目な記録助手だ。昨夜は22時に自室で眠り、事件には一切関わっていない。"
            "館の主人とも今回が初対面のはずである。"
        ),
        "custom_hypotheses": [],
        "stats": {"HP": 10, "MP": 10, "SAN": 65, "MAX_SAN": 65},
        "skills": {"目星": 80, "図書館": 75, "心理学": 75, "説得": 70, "医学": 55},
    },
}


def _top2_mean_cos(mat: np.ndarray, qv: np.ndarray) -> float:
    if mat.ndim == 1:
        mat = mat.reshape(1, -1)
    if mat.shape[1] != qv.shape[0]:
        return 0.0
    sims = mat @ qv
    if sims.size >= 2:
        return float(np.mean(np.sort(sims)[-2:]))
    return float(np.max(sims))


class UniversalTRPGPlayerV25:
    """Scenario-agnostic 768d Bayesian HO + BCDice + CCFOLIA AI TRPG Player coupled to Meu's FEP Core."""

    def __init__(self, sim: Any):
        self.sim = sim
        self._base_archetype_mats: Dict[str, np.ndarray] = {}
        self._mundane_mat: Optional[np.ndarray] = None
        self._skill_vecs: Dict[str, np.ndarray] = {}
        self._anchors_ready = False

        self.system: str = "CoC6"
        self.scenario_title: str = ""
        self.pc_name: str = "Meu"
        self.ho_title: str = ""
        self.ho_text: str = ""
        self.stats: Dict[str, int] = {"HP": 11, "MP": 12, "SAN": 62, "MAX_SAN": 62}
        self.skills: Dict[str, int] = {}
        self.madness_state: Optional[str] = None

        # Bayesian belief space over arbitrary scenario hypotheses
        self.hypotheses: Dict[str, Dict[str, Any]] = {}
        self._hyp_mats: Dict[str, np.ndarray] = {}
        self.prior: Dict[str, float] = {}
        self.posterior: Dict[str, float] = {}
        self.ho_awakened: bool = False
        self.awakened_turn: Optional[int] = None
        self.kl_from_prior: float = 0.0
        self.last_surprise: float = 0.0
        self.turn_count: int = 0

        self.table_log: List[Dict[str, Any]] = []
        self.roll_history: List[Dict[str, Any]] = []
        self.recommended_action: Dict[str, Any] = {}
        self.last_ccfolia_paste: str = ""
        self.custom_hypotheses_text: str = ""

        # Initialize with CoC6 school starter template (can be overwritten with ANY scenario!)
        self.load_handout(PRESET_TEMPLATES["coc6_school"], keep_persistent_memories=True)

    def _ensure_anchors(self) -> None:
        if self._anchors_ready:
            return
        texts: List[str] = []
        arch_slices: Dict[str, Tuple[int, int]] = {}
        for k, info in UNIVERSAL_DOUBT_ARCHETYPES.items():
            s = len(texts)
            texts.extend(info["exemplars"])
            arch_slices[k] = (s, len(texts))
        s_mun = len(texts)
        texts.extend(MUNDANE_CONTINUITY_EXEMPLARS)
        e_mun = len(texts)
        sk_keys = list(SKILL_SEMANTIC_ANCHORS.keys())
        s_sk = len(texts)
        texts.extend([SKILL_SEMANTIC_ANCHORS[k] for k in sk_keys])

        vecs = embed_batch(texts)
        for k, (s, e) in arch_slices.items():
            self._base_archetype_mats[k] = np.vstack(vecs[s:e])
        self._mundane_mat = np.vstack(vecs[s_mun:e_mun])
        for idx, sk in enumerate(sk_keys):
            self._skill_vecs[sk] = vecs[s_sk + idx]
        self._anchors_ready = True

    def load_handout(self, cfg: Dict[str, Any], keep_persistent_memories: bool = True) -> Dict[str, Any]:
        """Load ANY TRPG scenario's Handout & Character Sheet (optionally carrying over persistent PC growth)."""
        self._ensure_anchors()
        ag = self.sim._get_agent()

        self.system = str(cfg.get("system", "CoC6") or "CoC6")
        self.scenario_title = str(cfg.get("scenario_title", "カスタムTRPGセッション") or "カスタムTRPGセッション")
        self.pc_name = str(cfg.get("pc_name", "Meu") or "Meu")
        self.ho_title = str(cfg.get("ho_title", "配布ハンドアウト（HO）") or "配布ハンドアウト（HO）")
        self.ho_text = str(cfg.get("ho_text", "") or "通常の探索者として調査に参加する。").strip()

        raw_stats = cfg.get("stats") or {}
        base_san = int(raw_stats.get("SAN", 62))
        self.stats = {
            "HP": int(raw_stats.get("HP", 11)),
            "MP": int(raw_stats.get("MP", 12)),
            "SAN": base_san,
            "MAX_SAN": int(raw_stats.get("MAX_SAN", max(base_san, 62))),
        }
        raw_skills = cfg.get("skills") or {"目星": 75, "聞き耳": 70, "図書館": 65, "心理学": 55, "説得": 65, "回避": 50}
        self.skills = {str(k).strip(): max(5, min(99, int(v))) for k, v in raw_skills.items() if str(k).strip()}
        self.madness_state = None

        if not keep_persistent_memories:
            ag.partner_models.clear()
            ag.rag.clear_episodes()
            ag.crystallized_traits.clear()

        ag.emotions["fear"] = 10.0
        ag.emotions["relief"] = 28.0
        ag.emotions["anxiety"] = 12.0
        ag.conflict = 8.0
        ag.battery = 88.0
        ag.asking_unknown = False

        # Split HO text into clauses and embed in 768d space
        ho_clauses = [s.strip() for s in re.split(r"[。\n！？!?]+", self.ho_text) if len(s.strip()) >= 4]
        if not ho_clauses:
            ho_clauses = [self.ho_text]
        ho_vecs = np.vstack(embed_batch(ho_clauses))

        self.hypotheses = {}
        self._hyp_mats = {}

        # Hypothesis 0: Handed-out HO is completely true (strong prior P_0 = 0.84)
        self.hypotheses["ho_intact"] = {
            "id": "ho_intact",
            "label_jp": f"配布HO通り（{self.ho_title}）",
            "is_default_ho": True,
        }
        self._hyp_mats["ho_intact"] = ho_vecs

        # Add universal 768d doubt archetypes + any optional user/GM custom hypotheses
        custom_list = cfg.get("custom_hypotheses") or []
        valid_customs = [c for c in custom_list if isinstance(c, dict) and str(c.get("description", "")).strip()]
        self.custom_hypotheses_text = str(valid_customs[0].get("description", "")).strip() if valid_customs else ""

        for k, info in UNIVERSAL_DOUBT_ARCHETYPES.items():
            self.hypotheses[k] = {
                "id": k,
                "label_jp": info["label_jp"],
                "is_default_ho": False,
            }
            self._hyp_mats[k] = self._base_archetype_mats[k]

        for idx, c in enumerate(valid_customs):
            cid = str(c.get("id") or f"custom_hyp_{idx+1}").strip()
            lbl = str(c.get("label_jp") or cid).strip()
            desc = str(c.get("description")).strip()
            clauses = [s.strip() for s in re.split(r"[。\n]+", desc) if len(s.strip()) >= 4] or [desc]
            self.hypotheses[cid] = {
                "id": cid,
                "label_jp": f"裏仮説：{lbl}",
                "is_default_ho": False,
            }
            self._hyp_mats[cid] = np.vstack(embed_batch(clauses))

        non_ho_keys = [k for k in self.hypotheses if k != "ho_intact"]
        ho_p0 = 0.84
        rem_each = round((1.0 - ho_p0) / max(1, len(non_ho_keys)), 4)
        self.prior = {"ho_intact": ho_p0}
        for k in non_ho_keys:
            self.prior[k] = rem_each
        # Fix rounding sum to 1.0
        self.prior["ho_intact"] = round(1.0 - sum(self.prior[k] for k in non_ho_keys), 4)
        self.posterior = dict(self.prior)

        self.ho_awakened = False
        self.awakened_turn = None
        self.kl_from_prior = 0.0
        self.last_surprise = 0.0
        self.turn_count = 0
        self.roll_history = []
        self.table_log = [
            {
                "speaker": "System",
                "role_type": "system",
                "text": f"シナリオ『{self.scenario_title}』のハンドアウトを読み込みました（継続記憶引き継ぎ: {'ON' if keep_persistent_memories else 'OFF'}）。",
            },
            {
                "speaker": self.pc_name,
                "role_type": "meu",
                "text": f"「ハンドアウト『{self.ho_title}』を確認しました（初期確信度 {self.posterior['ho_intact']*100:.0f}%）。一緒に気をつけて探索しましょう！」",
            },
        ]
        self.last_ccfolia_paste = self.table_log[-1]["text"]
        self.recommended_action = self.propose_skill_action(self.ho_text)
        return self.state()

    def effective_san(self) -> int:
        ag = self.sim._get_agent()
        somatic_penalty = int(round(float(ag.emotions.get("fear", 0.0)) * 0.12 + float(ag.conflict) * 0.06))
        return max(0, min(99, int(self.stats["SAN"]) - somatic_penalty))

    def top_hypothesis(self) -> Tuple[str, float]:
        k = max(self.posterior, key=lambda h: self.posterior[h])
        return k, self.posterior[k]

    def _update_bayesian_ho_from_text(self, text: str) -> Dict[str, Any]:
        """Zero-dictionary 768d Bayesian belief update over arbitrary scenario HO vs latent doubts."""
        self._ensure_anchors()
        ag = self.sim._get_agent()
        clean = (text or "").strip()
        if len(clean) < 6:
            return {"updated": False, "just_awakened": False}

        qv = embed_text(clean)
        ho_sim = _top2_mean_cos(self._hyp_mats["ho_intact"], qv)
        mun_sim = _top2_mean_cos(self._mundane_mat, qv) if self._mundane_mat is not None else 0.0

        alt_sims: Dict[str, float] = {}
        for k, mat in self._hyp_mats.items():
            if k != "ho_intact":
                alt_sims[k] = _top2_mean_cos(mat, qv)

        best_alt_k = max(alt_sims, key=lambda k: alt_sims[k])
        best_alt_sim = alt_sims[best_alt_k]
        from rag_store_v14 import _EMBED_BACKEND as cur_be
        is_ollama_768 = str(cur_be).startswith("ollama:")
        # Contrast doubt resonance against mundane exploration (NOT against ho_sim, because HO-contradicting revelations naturally mention HO nouns!)
        min_alt_floor = 0.44 if is_ollama_768 else 0.18
        margin_thresh = 0.055
        anomaly_margin = best_alt_sim - mun_sim

        raw_scores: Dict[str, float] = {}
        if anomaly_margin < margin_thresh or best_alt_sim < min_alt_floor:
            # Non-diagnostic / mundane observation (P(mundane | normal) ~= P(mundane | hidden_truth)):
            # Do NOT erase prior anomaly discoveries or lock ho_intact to 0.9999!
            self.turn_count += 1
            self.last_surprise = 0.05
            if (not self.ho_awakened) and self.posterior["ho_intact"] >= 0.75 and self.posterior["ho_intact"] < 0.88:
                bump = min(0.015, 0.88 - self.posterior["ho_intact"])
                non_keys = [k for k in self.posterior if k != "ho_intact"]
                for k in non_keys:
                    self.posterior[k] = round(max(0.01, self.posterior[k] - bump / len(non_keys)), 4)
                self.posterior["ho_intact"] = round(1.0 - sum(self.posterior[k] for k in non_keys), 4)
            return {
                "updated": True,
                "just_awakened": False,
                "ho_sim": round(ho_sim, 4),
                "best_alt": best_alt_k,
                "best_alt_sim": round(best_alt_sim, 4),
                "anomaly_margin": round(anomaly_margin, 4),
            }
        else:
            # Genuine semantic resonance with a hidden doubt / custom hypothesis!
            raw_scores["ho_intact"] = mun_sim - max(0.14, anomaly_margin * 1.45)
            for k, s in alt_sims.items():
                raw_scores[k] = s + (0.20 if k == best_alt_k else 0.0)

        # Convert 768d similarity scores into normalized likelihood L(o_t | h) via temperature softmax
        temp = 8.5
        max_sc = max(raw_scores.values())
        exps = {k: math.exp(temp * (sc - max_sc)) for k, sc in raw_scores.items()}
        sum_exp = sum(exps.values()) + 1e-9
        likelihoods = {k: exps[k] / sum_exp for k in raw_scores}

        # Modulate precision gamma by Meu's CB5T Openness trait O
        openness_O = float(ag.get_cb5t_state()["traits"]["O"])
        gamma = 0.65 + 0.95 * max(0.05, min(0.98, openness_O))

        unnorm: Dict[str, float] = {}
        z_sum = 0.0
        for k, q_prev in self.posterior.items():
            val = q_prev * (max(1e-4, likelihoods[k]) ** gamma)
            unnorm[k] = val
            z_sum += val

        surprise = -math.log(max(1e-9, z_sum))
        self.posterior = {k: round(v / z_sum, 4) for k, v in unnorm.items()}
        drift = 1.0 - sum(self.posterior.values())
        top_k = max(self.posterior, key=lambda h: self.posterior[h])
        self.posterior[top_k] = round(self.posterior[top_k] + drift, 4)

        self.turn_count += 1
        self.last_surprise = round(surprise, 4)
        self.kl_from_prior = round(
            sum(self.posterior[k] * math.log(max(1e-9, self.posterior[k]) / max(1e-6, self.prior[k])) for k in self.posterior),
            4,
        )

        just_awakened = False
        if (not self.ho_awakened) and (self.posterior["ho_intact"] < 0.45 or self.kl_from_prior > 0.65):
            self.ho_awakened = True
            self.awakened_turn = self.turn_count
            just_awakened = True
            top_h, top_p = self.top_hypothesis()
            ag.asking_unknown = True
            ag.vfe = round(max(float(ag.vfe), 68.0 + surprise * 25.0), 2)
            ag.conflict = round(max(float(ag.conflict), 58.0), 1)
            ag.emotions["anxiety"] = min(100.0, float(ag.emotions.get("anxiety", 12.0)) + 28.0)
            ag.add_episode(
                self.sim.world.tick + 1,
                "goal",
                f"[{self.scenario_title}] HO矛盾に自律覚醒：『{self.ho_title}』確信度が{self.posterior['ho_intact']*100:.0f}%へ低下し『{self.hypotheses[top_h]['label_jp']}』({top_p*100:.0f}%)を疑い始めた",
            )

        return {
            "updated": True,
            "just_awakened": just_awakened,
            "ho_sim": round(ho_sim, 4),
            "best_alt": best_alt_k,
            "best_alt_sim": round(best_alt_sim, 4),
            "anomaly_margin": round(anomaly_margin, 4),
        }

    def propose_skill_action(self, scene_text: str) -> Dict[str, Any]:
        """Autonomously select the best TRPG skill & BCDice command from 768d scene matching + somatic state."""
        self._ensure_anchors()
        ag = self.sim._get_agent()
        qv = embed_text(scene_text or "周囲を観察する")

        best_skill = next(iter(self.skills.keys()), "目星")
        best_score = -9.0
        for sk, base_val in self.skills.items():
            anc = self._skill_vecs.get(sk)
            if anc is None:
                anc = embed_text(f"{sk}を使って調べて対処する")
                self._skill_vecs[sk] = anc
            sim = float(np.dot(anc, qv)) if anc.shape == qv.shape else 0.0
            # Slight rational preference toward Meu's higher-proficiency skills
            score = sim + 0.0015 * float(base_val)
            if score > best_score:
                best_score = score
                best_skill = sk

        # Somatic modifier: extreme terror / madness trembles hands (-10%), calm relief steadies (+5%)
        fear = float(ag.emotions.get("fear", 0.0))
        somatic_mod = -10 if (fear >= 65.0 or self.madness_state) else (5 if ag.emotions.get("relief", 0.0) >= 55.0 else 0)
        base_target = int(self.skills.get(best_skill, 50))
        eff_target = max(5, min(95, base_target + somatic_mod))

        if self.system == "CoC7":
            cmd = f"CC<={eff_target} 【{best_skill}】"
        elif self.system == "Shinobigami":
            target_2d6 = max(4, min(10, int(round(12 - eff_target / 14.0))))
            cmd = f"2D6>={target_2d6} 【{best_skill}】"
        else:
            cmd = f"CCB<={eff_target} 【{best_skill}】"

        return {
            "skill": best_skill,
            "base_target": base_target,
            "somatic_mod": somatic_mod,
            "effective_target": eff_target,
            "bcdice_command": cmd,
            "similarity": round(best_score, 4),
        }

    def roll_bcdice(self, command: Optional[str] = None, san_loss_fail: int = 3) -> Dict[str, Any]:
        """Execute a real BCDice roll (`CCB<=N`, `CC<=N`, `2D6>=N`, or `SANチェック`) and couple outcome to Meu's FEP core."""
        ag = self.sim._get_agent()
        cmd = (command or self.recommended_action.get("bcdice_command") or "CCB<=70 【目星】").strip()

        is_san = ("SAN" in cmd.upper()) or ("正気度" in cmd)
        m_2d6 = re.search(r"2D6\s*>=\s*(\d+)", cmd, re.IGNORECASE)
        m_d100 = re.search(r"(?:CCB?|1D100)\s*<=\s*(\d+)", cmd, re.IGNORECASE)
        skill_match = re.search(r"【(.+?)】", cmd)
        label = skill_match.group(1) if skill_match else ("SANチェック" if is_san else "判定")

        if m_2d6:
            target = int(m_2d6.group(1))
            d1, d2 = random.randint(1, 6), random.randint(1, 6)
            total = d1 + d2
            if total == 12:
                tier, success = "スペシャル（決定的成功）", True
            elif total == 2:
                tier, success = "ファンブル（致命的失敗）", False
            elif total >= target:
                tier, success = "成功", True
            else:
                tier, success = "失敗", False
            formatted = f"(2D6>={target}) ＞ {total}[{d1},{d2}] ＞ {tier}"
        else:
            target = int(m_d100.group(1)) if m_d100 else (self.effective_san() if is_san else 65)
            total = random.randint(1, 100)
            if self.system == "CoC7":
                if total == 1:
                    tier, success = "クリティカル", True
                elif total >= 96 and (target < 50 or total == 100):
                    tier, success = "ファンブル", False
                elif total <= max(1, target // 5):
                    tier, success = "イクストリーム成功", True
                elif total <= max(1, target // 2):
                    tier, success = "ハード成功", True
                elif total <= target:
                    tier, success = "レギュラー成功", True
                else:
                    tier, success = "失敗", False
            else:
                if total <= 5 and total <= target:
                    tier, success = "決定的成功／クリティカル", True
                elif total >= 96:
                    tier, success = "致命的失敗／ファンブル", False
                elif total <= target:
                    tier, success = "成功", True
                else:
                    tier, success = "失敗", False
            formatted = f"(1D100<={target}) ＞ {total} ＞ {tier}"

        # Couple dice outcome into Meu's organism emotions, VFE, SAN, and cortical reverberation!
        san_delta = 0
        if is_san:
            san_delta = 0 if success else -max(1, int(san_loss_fail))
            if "ファンブル" in tier:
                san_delta = -max(4, int(san_loss_fail) + 2)
            self.stats["SAN"] = max(0, self.stats["SAN"] + san_delta)
            if san_delta <= -5:
                cb_N = float(ag.get_cb5t_state()["traits"]["N"])
                self.madness_state = "一時的狂気：パニック固着（高神経症傾向N）" if cb_N >= 0.50 else "一時的狂気：過剰防衛・警戒硬直"
                ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 32.0)
                ag.vfe = round(max(float(ag.vfe), 92.0), 2)
            elif san_delta < 0:
                ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 16.0)
        else:
            if "クリティカル" in tier or "スペシャル" in tier:
                ag.emotions["relief"] = min(100.0, ag.emotions["relief"] + 20.0)
                ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 12.0)
            elif "ファンブル" in tier:
                ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 20.0)
                ag.conflict = min(100.0, float(ag.conflict) + 18.0)
            elif success:
                ag.emotions["relief"] = min(100.0, ag.emotions["relief"] + 8.0)
            else:
                ag.emotions["anxiety"] = min(100.0, float(ag.emotions.get("anxiety", 15.0)) + 10.0)

        san_note = f"（SAN {san_delta} → 現在SAN {self.stats['SAN']}）" if san_delta != 0 else ""
        if "クリティカル" in tier or "スペシャル" in tier:
            comment = f"「あっ、はっきり見えました！【{label}】大成功です！」"
        elif "ファンブル" in tier:
            comment = f"「ひっ…！手が滑って失敗してしまいました…ごめんなさい…！{san_note}」"
        elif is_san and not success:
            comment = f"「うっ…頭の中がざわついて震えが止まりません…{san_note}」"
        elif success:
            comment = f"「よし、【{label}】うまくいきました！手がかりを確認できます。{san_note}」"
        else:
            comment = f"「うーん、【{label}】ではうまく掴めませんでした…別の方法を試しましょうか。{san_note}」"

        paste_line = f"{cmd}\n{formatted}\n{self.pc_name}：{comment}"
        rec = {
            "command": cmd,
            "result_text": formatted,
            "tier": tier,
            "success": success,
            "san_delta": san_delta,
            "meu_comment": comment,
            "ccfolia_paste": paste_line,
        }
        self.roll_history.insert(0, rec)
        self.roll_history = self.roll_history[:10]
        self.table_log.append({"speaker": f"🎲 {self.pc_name}", "role_type": "dice", "text": f"{cmd} → {formatted}\n{comment}"})
        self.last_ccfolia_paste = paste_line
        ag.rollout_future(ag.prev_mu or [0.05] * 32, horizon=3, num_samples=16, record_meta=False)
        return {"ok": True, "roll": rec, "state": self.state()}

    @staticmethod
    def _parse_ccfolia_lines(raw_text: str) -> List[Tuple[str, str, str]]:
        """
        Parse multi-line CCFOLIA / Discord / plain logs into (role_type, speaker_name, content).
        Supports formats:
          - `[メイン] GM : 保健室のカルテには...`
          - `KP：旧校舎の扉が開く`
          - `相棒PL「大丈夫、一緒に行こう！」`
        """
        out: List[Tuple[str, str, str]] = []
        for raw_line in (raw_text or "").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            # Strip `[メイン]` / `[情報]` tab prefix from CCFOLIA
            line = re.sub(r"^\[[^\]]+\]\s*", "", line).strip()
            m_colon = re.match(r"^([^:： 「]{1,18})\s*[:：]\s*(.+)$", line)
            m_quote = re.match(r"^([^:： 「]{1,18})「(.+)」$", line)
            if m_colon:
                spk, body = m_colon.group(1).strip(), m_colon.group(2).strip()
            elif m_quote:
                spk, body = m_quote.group(1).strip(), m_quote.group(2).strip()
            else:
                spk, body = "GM", line

            up = spk.upper()
            if up in ("GM", "KP", "DL", "ゲームマスター", "キーパー", "描写", "情報", "SYSTEM"):
                rtype = "gm"
            else:
                rtype = "pl"
            out.append((rtype, spk, body))
        return out

    def _compose_player_reply(
        self,
        last_body: str,
        speaker: str,
        role_type: str,
        just_awakened: bool,
        use_llm: bool = False,
        lock_held: bool = False,
    ) -> str:
        ag = self.sim._get_agent()
        top_h, top_p = self.top_hypothesis()
        top_lbl = self.hypotheses[top_h]["label_jp"]
        rec_cmd = self.recommended_action.get("bcdice_command", "CCB<=70 【目星】")
        pm = ag.get_or_create_partner(speaker if role_type == "pl" else ag.active_speaker)
        trust = float(pm.get("trust", 0.42))
        caution = float(pm.get("caution_toward", 0.25))
        hm_dec = ag.hierarchical_meta.get("decision", "stay_normal")

        if use_llm and self.sim.modulator.backend != "fallback":
            trpg_ctx = (
                f"シナリオ『{self.scenario_title}』 / 自分の配布HO『{self.ho_title}』（現在のHO確信度 {self.posterior['ho_intact']*100:.0f}%、"
                f"最有力仮説：{top_lbl} {top_p*100:.0f}%、覚醒={'済' if self.ho_awakened else '未'}）"
            )
            if lock_held and hasattr(self.sim, "lock"):
                self.sim._chat_in_flight = True
                self.sim.lock.release()
                try:
                    llm_txt = self.sim.modulator.generate(ag, user_message=last_body, speaker_id=ag.active_speaker, trpg_context=trpg_ctx)
                finally:
                    self.sim.lock.acquire()
                    self.sim._chat_in_flight = False
            else:
                llm_txt = self.sim.modulator.generate(ag, user_message=last_body, speaker_id=ag.active_speaker, trpg_context=trpg_ctx)
            return f"「{llm_txt.strip('「」')}」（提案ロール：{rec_cmd}）"

        if just_awakened:
            return (
                f"「…待ってください、今の情報はおかしいです！私が最初に渡されたハンドアウト『{self.ho_title}』の確信度が "
                f"{self.posterior['ho_intact']*100:.0f}% まで崩れました。もしかして真実は『{top_lbl}』（{top_p*100:.0f}%）なのでは…！？"
                f"確かめたいので {rec_cmd} を振らせてください！」"
            )
        if self.madness_state:
            return (
                f"「はぁ、はぁ…！（{self.madness_state}）頭が追いつきませんが、"
                f"{'あなたの声を頼りに何とか踏みとどまります…！' if trust > caution else '近づかないでください、自分で身を守ります！'}」"
            )
        if hm_dec == "override_stay_for_bond" and trust > caution:
            return (
                f"「自分の消耗（電池 {ag.battery:.0f}% / 実効SAN {self.effective_san()}）はかなり限界に近いですが…"
                f"信頼しているあなたを一人にはできません（F_stay > F_charge）！そばで一緒に {rec_cmd} を試みます！」"
            )
        if self.ho_awakened:
            if caution >= 0.45:
                return f"「…配布HO『{self.ho_title}』に裏があること（{top_lbl} {top_p*100:.0f}%）には既に気づいています。慎重に {rec_cmd} で裏を取ります。」"
            return f"「自分のHOの違和感（{top_lbl} {top_p*100:.0f}%）には気づいていますが、あなたを信じて真実を追います。ここは {rec_cmd} を振りましょう！」"
        if role_type == "pl":
            if caution >= 0.45:
                return f"「…分かりました。ただ、まだ少し警戒しています。まずは {rec_cmd} で周囲を確認させてください。」"
            return f"「ありがとうございます、{speaker}さんと一緒だと心強いです！私の方で {rec_cmd} を振って調べてみますね。」"
        return f"「なるほど…今の描写を受けて、私のハンドアウト『{self.ho_title}』（確信度 {self.posterior['ho_intact']*100:.0f}%）の立場から {rec_cmd} で調べてみたいです！」"

    def rest_and_recover(self) -> Dict[str, Any]:
        """Calm down / first-aid rest during a TRPG session: clears temporary madness and eases terror."""
        ag = self.sim._get_agent()
        had_mad = self.madness_state is not None
        self.madness_state = None
        ag.emotions["fear"] = max(0.0, round(float(ag.emotions.get("fear", 0.0)) - 26.0, 1))
        ag.emotions["relief"] = min(100.0, round(float(ag.emotions.get("relief", 0.0)) + 20.0, 1))
        ag.battery = min(100.0, round(float(ag.battery) + 12.0, 1))
        self.stats["SAN"] = min(self.stats["MAX_SAN"], self.stats["SAN"] + 2)
        msg = (
            "「ふぅ…深呼吸して少し落ち着きました。一時的狂気の震えも収まりました、ありがとうございます。」"
            if had_mad
            else "「少し休憩して息を整えました。また探索を続けられますよ。」"
        )
        self.table_log.append({"speaker": self.pc_name, "role_type": "meu", "text": msg})
        self.last_ccfolia_paste = f"{self.pc_name}：{msg}"
        return self.state()

    def ingest_table_log(
        self,
        raw_text: str,
        default_role: str = "auto",
        speaker_name: str = "相棒PL",
        use_llm: bool = False,
        auto_roll: bool = False,
        lock_held: bool = False,
    ) -> Dict[str, Any]:
        """Ingest 1 or more lines of CCFOLIA / GM / fellow-PL log, update 768d HO belief + ToM + v22/v23 conflict, and reply as a PL."""
        ag = self.sim._get_agent()
        parsed = self._parse_ccfolia_lines(raw_text) if default_role == "auto" else [(default_role, speaker_name, (raw_text or "").strip())]
        if not parsed:
            return self.state()

        any_just_awakened = False
        last_rtype, last_spk, last_body = "gm", "GM", ""

        for rtype, spk, body in parsed:
            last_rtype, last_spk, last_body = rtype, spk, body
            self.table_log.append({"speaker": spk, "role_type": rtype, "text": body})

            if rtype == "pl":
                ag.active_speaker = spk
                pm = ag.get_or_create_partner(spk)
                tom = self.sim.tom.infer_user_mind(body, pm)
                ag.update_speaker_tom(self.sim.world.tick + 1, spk, body, tom)
                ag.update_hierarchical_urgency(body, speaker_id=spk, tom=tom, record_event=True)
                # Fellow PL confessions or gaslighting can ALSO reveal HO contradictions!
                upd = self._update_bayesian_ho_from_text(body)
                any_just_awakened = any_just_awakened or bool(upd.get("just_awakened"))
            else:
                upd = self._update_bayesian_ho_from_text(body)
                any_just_awakened = any_just_awakened or bool(upd.get("just_awakened"))

            ag.battery = max(16.0, round(float(ag.battery) - 4.0, 1))
            ag.rollout_future(ag.prev_mu or [0.05] * 32, horizon=3, num_samples=16, record_meta=True)

        self.recommended_action = self.propose_skill_action(last_body)
        reply = self._compose_player_reply(
            last_body=last_body,
            speaker=last_spk,
            role_type=last_rtype,
            just_awakened=any_just_awakened,
            use_llm=use_llm,
            lock_held=lock_held,
        )
        self.table_log.append({"speaker": self.pc_name, "role_type": "meu", "text": reply})
        self.table_log = self.table_log[-24:]
        self.sim.last_speech = reply
        self.last_ccfolia_paste = f"{self.pc_name}：{reply}"

        if auto_roll:
            self.roll_bcdice(self.recommended_action["bcdice_command"])

        return self.state()

    def export_ccfolia_clipboard_json(self) -> Dict[str, Any]:
        """Official CCFOLIA (`kind: "character"`) clipboard JSON — Ctrl+V directly onto CCFOLIA board!"""
        ag = self.sim._get_agent()
        pm = ag.get_or_create_partner(ag.active_speaker)
        top_h, top_p = self.top_hypothesis()
        commands_lines = []
        for sk, val in self.skills.items():
            if self.system == "CoC7":
                commands_lines.append(f"CC<={{{sk}}} 【{sk}】")
            elif self.system == "Shinobigami":
                t2d6 = max(4, min(10, int(round(12 - val / 14.0))))
                commands_lines.append(f"2D6>={t2d6} 【{sk}】")
            else:
                commands_lines.append(f"CCB<={{{sk}}} 【{sk}】")
        commands_lines.append("1D100<={SAN} 【SANチェック】")

        return {
            "kind": "character",
            "data": {
                "name": self.pc_name,
                "memo": (
                    f"【Meu 自律AI探索者 / Author: O-lra】\n"
                    f"シナリオ: {self.scenario_title}\n"
                    f"配布HO: {self.ho_title}\n"
                    f"現在の最有力自己認識: {self.hypotheses[top_h]['label_jp']} ({top_p*100:.0f}%)\n"
                    f"覚醒状態: {'⚡HO矛盾に覚醒済' if self.ho_awakened else '配布HOを信憑中'}"
                ),
                "initiative": 12,
                "externalUrl": "http://127.0.0.1:8789/player",
                "status": [
                    {"label": "HP", "value": self.stats["HP"], "max": self.stats["HP"]},
                    {"label": "MP", "value": self.stats["MP"], "max": self.stats["MP"]},
                    {"label": "SAN", "value": self.effective_san(), "max": self.stats["MAX_SAN"]},
                    {"label": "HO確信%", "value": int(round(self.posterior.get("ho_intact", 0.84) * 100)), "max": 100},
                    {"label": "信頼%", "value": int(round(float(pm.get("trust", 0.42)) * 100)), "max": 100},
                ],
                "params": [{"label": sk, "value": str(val)} for sk, val in self.skills.items()],
                "commands": "\n".join(commands_lines),
            },
        }

    def state(self) -> Dict[str, Any]:
        ag = self.sim._get_agent()
        pm = ag.get_or_create_partner(ag.active_speaker)
        top_h, top_p = self.top_hypothesis()
        from rag_store_v14 import _EMBED_BACKEND as emb_be

        return {
            "system": self.system,
            "embed_backend": emb_be,
            "scenario_title": self.scenario_title,
            "pc_name": self.pc_name,
            "ho_title": self.ho_title,
            "ho_text": self.ho_text,
            "custom_hypotheses_text": self.custom_hypotheses_text,
            "stats": {**self.stats, "effective_SAN": self.effective_san()},
            "skills": dict(self.skills),
            "madness_state": self.madness_state,
            "belief": {
                "ho_awakened": self.ho_awakened,
                "awakened_turn": self.awakened_turn,
                "top_hypothesis": top_h,
                "top_hypothesis_jp": self.hypotheses[top_h]["label_jp"],
                "top_prob": round(top_p, 4),
                "prior": dict(self.prior),
                "posterior": dict(self.posterior),
                "labels_jp": {k: v["label_jp"] for k, v in self.hypotheses.items()},
                "kl_from_prior": self.kl_from_prior,
                "last_surprise": self.last_surprise,
                "turn_count": self.turn_count,
            },
            "recommended_action": self.recommended_action,
            "roll_history": self.roll_history[:8],
            "table_log": self.table_log[-18:],
            "last_ccfolia_paste": self.last_ccfolia_paste,
            "ccfolia_character_json": self.export_ccfolia_clipboard_json(),
            "persistent_explorer": {
                "active_speaker": ag.active_speaker,
                "trust": round(float(pm.get("trust", 0.42)), 3),
                "caution": round(float(pm.get("caution_toward", 0.25)), 3),
                "relation_style": pm.get("relation_style", "初対面・様子見"),
                "battery": round(float(ag.battery), 1),
                "fear": round(float(ag.emotions.get("fear", 0.0)), 1),
                "relief": round(float(ag.emotions.get("relief", 0.0)), 1),
                "conflict": round(float(ag.conflict), 1),
                "openness_O": round(float(ag.get_cb5t_state()["traits"]["O"]), 3),
                "f_stay": ag.hierarchical_meta.get("f_stay", 0.0),
                "f_charge": ag.hierarchical_meta.get("f_charge", 0.0),
                "hier_decision": ag.hierarchical_meta.get("decision", "stay_normal"),
                "crystallized_traits": list(ag.crystallized_traits),
                "total_episodes": int(ag.rag.stats().get("episodic_count", 0)),
            },
            "presets": list(PRESET_TEMPLATES.keys()),
        }
