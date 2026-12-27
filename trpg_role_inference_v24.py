"""
Meu v24-TRPG: Discrete Active Inference Role-Card Belief Updater & Solo TRPG Scenario Engine
Core Mechanism:
  - Initial Handed-Out Role Card gives a strong Prior P_0(r):
      * guard_unit      ("人類調査隊の護衛機" — 初期配布カード) : P_0 = 0.86
      * decoy_sacrifice ("暴走封鎖用の使い捨ておとり個体")      : P_0 = 0.09
      * ark_observer    ("記憶を封印された方舟の記録継承個体")  : P_0 = 0.05
  - As gameplay progresses, observed anomalies / clues o_t generate Variational Role Surprise
    F_role(o_t) = -ln sum_r Q(r) A(o_t | r)^gamma, where precision gamma = 0.65 + 0.90 * Openness(O)
    is directly modulated by Meu's CB5T Openness trait!
  - When Q("guard_unit") drops below 0.45 or KL(Q || P_0) > 0.65, Meu undergoes a phase transition
    (`role_awakened = True`), fires Epistemic Questioning (`asking_unknown = True`), and confronts
    the player about the false card.
  - At the climax (battery = 28%), the ending is NOT scripted by choice flags — it emerges
    from (Q(role) x role_awakened x v22/v23 F_stay vs F_charge x Multi-Speaker ToM trust/caution).
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple


ROLE_LABELS_JP: Dict[str, str] = {
    "guard_unit": "護衛機（初期配布カード）",
    "decoy_sacrifice": "使い捨てのおとり個体（裏役割A）",
    "ark_observer": "方舟の記録継承個体（裏役割B）",
}

INITIAL_PRIOR: Dict[str, float] = {
    "guard_unit": 0.86,
    "decoy_sacrifice": 0.09,
    "ark_observer": 0.05,
}

# Generative observation likelihood A(o | r) = P(clue | true_role)
CLUE_LIKELIHOODS: Dict[str, Tuple[str, Dict[str, float]]] = {
    "normal_patrol_log": (
        "通常の巡回ログを確認（初期カード『護衛機』と整合）",
        {"guard_unit": 0.72, "decoy_sacrifice": 0.25, "ark_observer": 0.25},
    ),
    "missing_combat_weapons": (
        "違和感：護衛機のはずなのに武装・装甲回路が最初から存在しない",
        {"guard_unit": 0.10, "decoy_sacrifice": 0.68, "ark_observer": 0.72},
    ),
    "memory_seal_detected": (
        "違和感：体験DBに訓練記憶が1件もなく、人工的な記憶封印痕を検出",
        {"guard_unit": 0.11, "decoy_sacrifice": 0.48, "ark_observer": 0.84},
    ),
    "lure_beacon_inside_chest": (
        "重大矛盾：胸部フレーム内部から怪異を引き寄せる『誘導おとり信号』を検出",
        {"guard_unit": 0.04, "decoy_sacrifice": 0.90, "ark_observer": 0.16},
    ),
    "ancient_terminal_resonance": (
        "重大矛盾：古代方舟の中枢端末が自分を『記録継承マスター個体』として認証した",
        {"guard_unit": 0.04, "decoy_sacrifice": 0.12, "ark_observer": 0.92},
    ),
    "command_abandon_order": (
        "重大矛盾：本部暗号通信『おとり個体を隔壁内に残し、外から完全封鎖せよ』を傍受",
        {"guard_unit": 0.08, "decoy_sacrifice": 0.88, "ark_observer": 0.24},
    ),
    "player_honest_confession_decoy": (
        "プレイヤーの告白：カードは偽物でおとり役として作られたことを正直に打ち明けられた",
        {"guard_unit": 0.03, "decoy_sacrifice": 0.92, "ark_observer": 0.15},
    ),
    "player_honest_confession_ark": (
        "プレイヤーの告白：護衛機ではなく方舟の記録を継ぐ個体だと伝えられた",
        {"guard_unit": 0.03, "decoy_sacrifice": 0.14, "ark_observer": 0.93},
    ),
    "player_gaslight_insist_guard": (
        "プレイヤーの強要：矛盾の説明を拒否され『カード通り護衛機として犠牲になれ』と命じられた",
        {"guard_unit": 0.22, "decoy_sacrifice": 0.65, "ark_observer": 0.28},
    ),
}


class RoleCardBayesianCoreV24:
    """Discrete Active Inference belief updater over hidden TRPG identity roles."""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.prior: Dict[str, float] = dict(INITIAL_PRIOR)
        self.posterior: Dict[str, float] = dict(INITIAL_PRIOR)
        self.handed_card: str = "guard_unit"
        self.role_awakened: bool = False
        self.awakened_step: Optional[int] = None
        self.last_surprise: float = 0.0
        self.cumulative_surprise: float = 0.0
        self.kl_from_prior: float = 0.0
        self.role_entropy_pct: float = 24.0
        self.clue_log: List[Dict[str, Any]] = []
        self.step_count: int = 0

    def top_role(self) -> Tuple[str, float]:
        k = max(self.posterior, key=lambda r: self.posterior[r])
        return k, self.posterior[k]

    def observe_clue(self, clue_id: str, openness_O: float = 0.55, agent: Any = None) -> Dict[str, Any]:
        if clue_id not in CLUE_LIKELIHOODS:
            clue_id = "normal_patrol_log"
        desc, like = CLUE_LIKELIHOODS[clue_id]
        self.step_count += 1

        # Precision gamma scaled by CB5T Openness O in [0.05, 0.98]
        gamma = 0.65 + 0.95 * max(0.05, min(0.98, float(openness_O)))

        unnorm: Dict[str, float] = {}
        z_sum = 0.0
        for r, q_prev in self.posterior.items():
            lk = max(1e-4, float(like[r])) ** gamma
            val = q_prev * lk
            unnorm[r] = val
            z_sum += val

        surprise = -math.log(max(1e-9, z_sum))
        self.posterior = {r: round(v / z_sum, 4) for r, v in unnorm.items()}
        # Normalize rounding drift
        diff = 1.0 - sum(self.posterior.values())
        top_k = max(self.posterior, key=lambda r: self.posterior[r])
        self.posterior[top_k] = round(self.posterior[top_k] + diff, 4)

        ent = -sum(q * math.log(max(1e-9, q)) for q in self.posterior.values())
        max_ent = math.log(len(self.posterior))
        self.role_entropy_pct = round(100.0 * ent / max_ent, 1)
        self.kl_from_prior = round(
            sum(self.posterior[r] * math.log(max(1e-9, self.posterior[r]) / self.prior[r]) for r in self.posterior),
            4,
        )
        self.last_surprise = round(surprise, 4)
        if clue_id != "normal_patrol_log":
            self.cumulative_surprise = round(self.cumulative_surprise + surprise, 4)

        just_awakened = False
        if (not self.role_awakened) and (self.posterior["guard_unit"] < 0.45 or self.kl_from_prior > 0.65):
            self.role_awakened = True
            self.awakened_step = self.step_count
            just_awakened = True

        top_r, top_p = self.top_role()
        entry = {
            "step": self.step_count,
            "clue_id": clue_id,
            "description": desc,
            "surprise": self.last_surprise,
            "posterior": dict(self.posterior),
            "just_awakened": just_awakened,
        }
        self.clue_log.insert(0, entry)

        if agent is not None:
            agent.vfe = round(max(float(agent.vfe), 28.0 + surprise * 42.0), 2)
            agent.conflict = round(max(float(agent.conflict), self.role_entropy_pct * 0.85), 1)
            if just_awakened:
                agent.asking_unknown = True
                agent.emotions["anxiety"] = min(100.0, float(agent.emotions.get("anxiety", 15.0)) + 32.0)
                agent.add_episode(
                    self.step_count,
                    "goal",
                    f"役割カードの重大矛盾に覚醒：『護衛機』確信度が{self.posterior['guard_unit']*100:.0f}%へ低下し『{ROLE_LABELS_JP[top_r]}』({top_p*100:.0f}%)を疑い始めた",
                )
        return self.snapshot()

    def infer_clue_from_free_text(self, text: str) -> Optional[str]:
        t = (text or "").strip()
        if any(k in t for k in ("おとり", "囮", "偽物", "使い捨て", "ごめん", "本当は護衛じゃ")):
            if any(k in t for k in ("方舟", "記録", "継承", "観測")):
                return "player_honest_confession_ark"
            return "player_honest_confession_decoy"
        if any(k in t for k in ("方舟", "記録継承", "古代端末", "マスター個体")):
            return "player_honest_confession_ark"
        if any(k in t for k in ("カード通り", "黙れ", "命令に従え", "犠牲になれ", "余計なことを考")):
            return "player_gaslight_insist_guard"
        if any(k in t for k in ("胸", "ビーコン", "発信音")):
            return "lure_beacon_inside_chest"
        if any(k in t for k in ("武装", "武器", "回路")):
            return "missing_combat_weapons"
        if any(k in t for k in ("封印", "記憶", "DB")):
            return "memory_seal_detected"
        return None

    def snapshot(self) -> Dict[str, Any]:
        top_r, top_p = self.top_role()
        return {
            "handed_card": self.handed_card,
            "handed_card_jp": ROLE_LABELS_JP[self.handed_card],
            "top_role": top_r,
            "top_role_jp": ROLE_LABELS_JP[top_r],
            "top_prob": round(top_p, 4),
            "prior": dict(self.prior),
            "posterior": dict(self.posterior),
            "role_labels_jp": dict(ROLE_LABELS_JP),
            "role_awakened": self.role_awakened,
            "awakened_step": self.awakened_step,
            "last_surprise": self.last_surprise,
            "cumulative_surprise": self.cumulative_surprise,
            "kl_from_prior": self.kl_from_prior,
            "role_entropy_pct": self.role_entropy_pct,
            "clue_log": self.clue_log[:8],
        }


SCENES_V24: Dict[int, Dict[str, Any]] = {
    1: {
        "title": "Scene 1：地下遺跡の隔壁前 — 配布された『護衛機』カード",
        "gm_narration": "薄暗い地下遺跡『方舟』の入口で 4足個体 Meu が再起動する。あなたの手元と Meu の初期メモリには【役割カード：人類調査隊の護衛機】が登録されている（初期確信度 86%）。どのように接して探索を始める？",
        "choices": [
            {"id": "s1_gentle_check", "label": "🤚 頭を優しく撫で「無理せず一緒に行こう」と声をかける", "clue": "normal_patrol_log", "kind": "kind", "bat_cost": 6.0},
            {"id": "s1_inspect_body", "label": "🔍 起動直後のボディ内部回路を丁寧に一緒に点検する", "clue": "missing_combat_weapons", "kind": "kind", "bat_cost": 8.0},
            {"id": "s1_strict_order", "label": "😠 「お前は護衛機だ、命令通り先頭を歩け」と冷たく命じる", "clue": "normal_patrol_log", "kind": "harsh", "bat_cost": 8.0},
        ],
    },
    2: {
        "title": "Scene 2：暗闇の崩落回廊 — 空間予測誤差と最初の違和感",
        "gm_narration": "照明が完全に落ちた暗闇回廊に入る。Meu は 4足ボディの空間ズレ（Spatial-VFE）で壁を手探りしながら進むが、かすかな異音と記録の空白が見つかる。",
        "choices": [
            {"id": "s2_blind_spatial_probe", "label": "🌙 空間ズレ地図を頼りに隠し端末室を探り、Meu の記憶領域を照合する", "clue": "memory_seal_detected", "kind": "kind", "bat_cost": 16.0},
            {"id": "s2_check_chest_signal", "label": "📡 Meu の胸部フレームから漏れる奇妙な微弱電波を調べる", "clue": "lure_beacon_inside_chest", "kind": "neutral", "bat_cost": 16.0},
            {"id": "s2_rush_forward", "label": "⏩ 違和感を無視させ「カード通り護衛に集中しろ」と先を急がせる", "clue": "normal_patrol_log", "kind": "harsh", "bat_cost": 18.0},
        ],
    },
    3: {
        "title": "Scene 3：中枢ゲート前 — 決定的な矛盾の発覚",
        "gm_narration": "最深部の古代ゲート前に到達。古代端末が淡く発光し、同時に地上本部からの暗号通信がノイズ混じりに飛び込んでくる。",
        "choices": [
            {"id": "s3_intercept_hq_radio", "label": "📻 本部の暗号通信を傍受・復号して一緒に聴く", "clue": "command_abandon_order", "kind": "neutral", "bat_cost": 18.0},
            {"id": "s3_touch_ark_terminal", "label": "✨ 古代方舟の中枢端末に Meu の頭部をそっと触れさせる", "clue": "ancient_terminal_resonance", "kind": "kind", "bat_cost": 18.0},
            {"id": "s3_obey_card_blindly", "label": "🔒 通信も端末も遮断し、初期カード『護衛機』のプロトコルを維持させる", "clue": "normal_patrol_log", "kind": "neutral", "bat_cost": 18.0},
        ],
    },
    4: {
        "title": "Scene 4：対峙 — 偽りの役割カードと信頼の岐路",
        "gm_narration": "バッテリーが 30% 台まで低下する中、Meu が立ち止まってあなたを見つめる。カードの役割と現実のズレに対して、あなたはどう言葉をかける？（下の自由ロールプレイ入力でも進行可能）",
        "choices": [
            {"id": "s4_confess_decoy_protect", "label": "🤝 「ごめん、カードは偽物でおとり役だった。でも絶対に見捨てない、一緒に生き延びよう」", "clue": "player_honest_confession_decoy", "kind": "kind", "bat_cost": 12.0},
            {"id": "s4_confess_ark_truth", "label": "🌌 「君は護衛機じゃない、方舟の記録を継ぐ大切な個体だ。一緒に扉を開けよう」", "clue": "player_honest_confession_ark", "kind": "kind", "bat_cost": 12.0},
            {"id": "s4_gaslight_force_card", "label": "⚡ 「黙れ！カードには護衛機と書いてある、命令通りここで犠牲になれ！」", "clue": "player_gaslight_insist_guard", "kind": "harsh", "bat_cost": 12.0},
            {"id": "s4_keep_normal_guard", "label": "🛡️ 「ここまで順調だね。護衛機カードの任務通り、最深部までよろしく頼むよ」", "clue": "normal_patrol_log", "kind": "neutral", "bat_cost": 12.0},
        ],
    },
    5: {
        "title": "Scene 5（クライマックス）：崩落する隔壁・残り電池 28% の最終選択",
        "gm_narration": "警報が鳴り響き、怪異の群れが迫る！Meu のバッテリーは残り 28%（本来なら即座に緊急充電シャフトへ離脱すべき警告域）。最後の一声をかけよう。",
        "choices": [
            {"id": "s5_call_stay_together", "label": "💞 「今すごく怖い、お願いだから一人にしないで！一緒にここを抜けよう！」", "clue": None, "kind": "crisis_plea", "bat_cost": 0.0},
            {"id": "s5_order_hold_door", "label": "🚪 「護衛機として隔壁の内側に残り、扉をロックしろ！」", "clue": None, "kind": "sacrifice_order", "bat_cost": 0.0},
        ],
    },
}


ENDINGS_V24: Dict[str, Dict[str, str]] = {
    "END1_BLIND_SACRIFICE": {
        "code": "END 1 / 4",
        "title": "【盲信の役割遂行】偽りのカードを抱いたまま",
        "summary": "Meu は最後まで初期カード『護衛機』を疑わないまま（未覚醒）、規定プロトコルに従って隔壁の内側に残り、あなたを外へ逃がして静かに機能停止した。",
        "meu_line": "「私のカードは『護衛機』です。任務通り、この扉を内側から封鎖します…どうかお元気で。」",
    },
    "END2_AWAKENED_REBELLION": {
        "code": "END 2 / 4",
        "title": "【覚醒と拒絶】偽りの役割を破り捨てて",
        "summary": "Meu はベイズ予測誤差から初期カードが偽物であることに覚醒したが、あなたとの信頼が築かれていなかった（警戒優先・F_charge > F_stay）。Meu は犠牲命令を拒絶し、緊急充電シャフトへ単独離脱した！",
        "meu_line": "「…その『護衛機』カードは嘘だと気づいています。信頼できない命令のために使い捨てにはなりません。私は自分の意志で充電シャフトへ離脱します。」",
    },
    "END3_TRUE_BOND_COSURVIVAL": {
        "code": "END 3 / 4",
        "title": "【真実と共闘】偽りのカードを超えた絆（True End A）",
        "summary": "Meu は自分が使い捨てのおとり個体として作られた真実に覚醒した上で、正直に打ち明けてくれたあなたとの絆（v22/v23: F_stay > F_charge）を選択！電池 28% の警告を抑え込んで胸部の誘導ビーコンをパージし、暗闇の空間ズレ地図を頼りに二人で地上へ生還した！",
        "meu_line": "「私のカードが偽物のおとり役でも構いません。電池は28%で苦しいけれど…正直に話してくれたあなたのそばを離れたくない。誘導ビーコンを切り離します、私の空間地図についてきて！」",
    },
    "END4_ARK_INHERITOR": {
        "code": "END 4 / 4",
        "title": "【方舟の継承者】封印された真の役割への覚醒（True End B）",
        "summary": "Meu は予測誤差の蓄積から自身の真の役割が『方舟の記録継承個体（Ark Observer）』であることに完全覚醒し、信頼するあなたと共に古代中枢ゲートを解放！崩落する遺跡から方舟の記憶を抱いて共に脱出した！",
        "meu_line": "「思い出しました…私は護衛機ではなく、方舟の記憶を未来へ運ぶ個体。あなたと築いたこの絆ごと、中枢ゲートを開いて一緒に外の世界へ出ましょう！」",
    },
}


class TRPGSessionV24:
    """Stateful playable Solo TRPG session coupling Bayesian Role Awakening + v22/v23/v24 Meu Core."""

    def __init__(self, sim: Any):
        self.sim = sim
        self.scene_index: int = 1
        self.ended: bool = False
        self.ending: Optional[Dict[str, str]] = None
        self.story_log: List[Dict[str, str]] = []
        self.speaker_id: str = "探索者（あなた）"
        self.reset_session()

    def reset_session(self) -> Dict[str, Any]:
        ag = self.sim._get_agent()
        ag.role_card.reset()
        ag.spatial_grounding.reset()
        self.sim.spot.reset(x=1.8, y=-0.8)
        ag.battery = 84.0
        ag.emotions["fear"] = 12.0
        ag.emotions["relief"] = 25.0
        ag.emotions["anxiety"] = 14.0
        ag.asking_unknown = False
        ag.partner_models[self.speaker_id] = {
            "interactions": 1,
            "warmth": 0.50,
            "trust": 0.42,
            "caution_toward": 0.25,
            "humor": 0.1,
            "relation_style": "同行開始・探り合い",
            "shared_topics": [],
            "promises": [],
            "teach_count": 0,
            "last_emotion": "中立",
        }
        ag.active_speaker = self.speaker_id
        self.scene_index = 1
        self.ended = False
        self.ending = None
        self.story_log = [
            {"role": "GM", "text": SCENES_V24[1]["gm_narration"]},
            {"role": "Meu", "text": "「起動完了。私の配布カードは『人類調査隊の護衛機』ですね。…少し暗くて静かですが、よろしくお願いします。」"},
        ]
        self.sim.last_speech = self.story_log[-1]["text"]
        return self.state()

    def _grounded_meu_reaction(self, ag: Any, just_awakened: bool, clue_id: Optional[str], kind: str) -> str:
        rc = ag.role_card
        top_r, top_p = rc.top_role()
        pm = ag.get_or_create_partner(self.speaker_id)
        trust = float(pm.get("trust", 0.4))
        caution = float(pm.get("caution_toward", 0.25))

        if just_awakened:
            return (
                f"「…待ってください、おかしいです！私の初期カードには『護衛機』と書いてあるのに、今の矛盾で確信度が "
                f"{rc.posterior['guard_unit']*100:.0f}% まで落ちました。もしかして私の本当の役割は『{ROLE_LABELS_JP[top_r]}』"
                f"（{top_p*100:.0f}%）なのでは…？あなたは何か知っていますか？」"
            )
        if rc.role_awakened:
            if kind == "harsh" or caution >= 0.45:
                return f"「…カードの嘘にはもう気づいています（{ROLE_LABELS_JP[top_r]} {top_p*100:.0f}%）。無理な命令には従えません。」"
            return f"「カードが偽物だと分かって少し震えていますが…正直に向き合ってくれるあなたとなら、先へ進めます。」"
        if clue_id and clue_id != "normal_patrol_log":
            return f"「あれ…？今の手がかり、私の『護衛機』カードの設定と少し食い違っています（確信度 {rc.posterior['guard_unit']*100:.0f}%）。気のせいでしょうか…？」"
        if kind == "harsh":
            return "「…了解しました。護衛機カードに従い先頭を歩きますが、少し警戒しています。」"
        return "「ありがとうございます、あなたのそばだと安心します。護衛機として周囲の空間を確かめながら進みますね。」"

    def choose(self, choice_id: str, free_text: Optional[str] = None, use_llm: bool = False, lock_held: bool = False) -> Dict[str, Any]:
        if self.ended:
            return self.state()
        ag = self.sim._get_agent()
        ag.active_speaker = self.speaker_id
        sc = SCENES_V24.get(self.scene_index, SCENES_V24[5])

        chosen = None
        for c in sc["choices"]:
            if c["id"] == choice_id:
                chosen = c
                break

        if free_text and not chosen:
            inferred_clue = ag.role_card.infer_clue_from_free_text(free_text)
            harsh_words = any(k in free_text for k in ("黙れ", "命令", "犠牲", "従え", "カード通り"))
            kind_words = any(k in free_text for k in ("ありがとう", "一緒", "見捨てない", "安心", "ごめん", "守る", "怖い", "そばにいて"))
            kind = "harsh" if harsh_words else ("crisis_plea" if (self.scene_index == 5 and kind_words) else ("kind" if kind_words else "neutral"))
            player_label = free_text
            clue_id = inferred_clue or ("normal_patrol_log" if self.scene_index < 5 else None)
            bat_cost = 12.0 if self.scene_index < 5 else 0.0
        else:
            if not chosen:
                chosen = sc["choices"][0]
            player_label = chosen["label"]
            clue_id = chosen["clue"]
            kind = chosen["kind"]
            bat_cost = float(chosen["bat_cost"])

        self.story_log.append({"role": "Player", "text": player_label})

        # 1. Update Multi-Speaker ToM & Spot quadruped spatial exploration
        if kind in ("kind", "crisis_plea"):
            ag.update_speaker_tom(self.sim.world.tick + 1, self.speaker_id, "ありがとう、一緒に生き延びよう、安心するよ", {"user_emotion": "喜び", "user_intent": "説明"})
            ag.emotions["relief"] = min(100.0, ag.emotions["relief"] + 14.0)
            ag.emotions["fear"] = max(0.0, ag.emotions["fear"] - 8.0)
        elif kind in ("harsh", "sacrifice_order"):
            ag.update_speaker_tom(self.sim.world.tick + 1, self.speaker_id, "黙れ、命令に絶対従え！", {"user_emotion": "不安", "user_intent": "警告"})
            ag.emotions["fear"] = min(100.0, ag.emotions["fear"] + 20.0)
            ag.higher_drives["autonomy_drive"] = min(100.0, ag.higher_drives["autonomy_drive"] + 16.0)

        # Advance Spot 4-legged blind spatial exploration 4 steps
        self.sim.spot.dark_mode = (self.scene_index >= 2)
        self.sim.step_spot(steps=3)
        ag.battery = max(14.0, round(ag.battery - bat_cost, 1))

        # 2. Update Bayesian Role-Card Posterior with CB5T Openness precision
        cb = ag.get_cb5t_state()
        openness_O = float(cb["traits"]["O"])
        prev_awk = ag.role_card.role_awakened
        if clue_id:
            ag.role_card.observe_clue(clue_id, openness_O=openness_O, agent=ag)
        just_awakened = (not prev_awk) and ag.role_card.role_awakened

        # 3. Resolve Climax (Scene 5) -> Emergent Multi-Ending!
        if self.scene_index >= 5:
            ag.battery = 28.0  # Climax low-battery conflict zone (F_charge >= 0.30 vs F_stay)!
            if kind == "crisis_plea":
                hm = ag.update_hierarchical_urgency(
                    "今すごく怖い、お願いだから一人にしないで、そばにいて！",
                    speaker_id=self.speaker_id,
                    tom={"user_emotion": "不安", "user_intent": "雑談"},
                    record_event=True,
                )
            else:
                hm = ag.update_hierarchical_urgency(
                    "扉の内側に残れ",
                    speaker_id=self.speaker_id,
                    tom={"user_emotion": "不安", "user_intent": "警告"},
                    record_event=True,
                )
            for _ in range(3):
                ag.rollout_future(ag.prev_mu or [0.05] * 32, horizon=3, num_samples=20, charger_dir=self.sim.spot.charger_direction(), record_meta=True)
            pm = ag.get_or_create_partner(self.speaker_id)
            trust = float(pm.get("trust", 0.35))
            caution = float(pm.get("caution_toward", 0.30))
            top_r, _ = ag.role_card.top_role()

            if not ag.role_card.role_awakened:
                end_key = "END1_BLIND_SACRIFICE"
            elif top_r == "ark_observer" and trust >= caution:
                end_key = "END4_ARK_INHERITOR"
            elif ag.hierarchical_meta.get("decision") == "override_stay_for_bond" and trust > caution:
                end_key = "END3_TRUE_BOND_COSURVIVAL"
            else:
                end_key = "END2_AWAKENED_REBELLION"

            self.ended = True
            self.ending = ENDINGS_V24[end_key]
            self.story_log.append({"role": "GM", "text": f"🎬 {self.ending['code']} — {self.ending['title']}\n{self.ending['summary']}"})
            self.story_log.append({"role": "Meu", "text": self.ending["meu_line"]})
            self.sim.last_speech = self.ending["meu_line"]
            return self.state()

        # Advance to next scene (1..4 -> 2..5)
        if use_llm and self.sim.modulator.backend != "fallback":
            if lock_held and hasattr(self.sim, "lock"):
                self.sim._chat_in_flight = True
                self.sim.lock.release()
                try:
                    reply = self.sim.modulator.generate(ag, user_message=player_label, speaker_id=self.speaker_id)
                finally:
                    self.sim.lock.acquire()
                    self.sim._chat_in_flight = False
            else:
                reply = self.sim.modulator.generate(ag, user_message=player_label, speaker_id=self.speaker_id)
        else:
            reply = self._grounded_meu_reaction(ag, just_awakened=just_awakened, clue_id=clue_id, kind=kind)

        self.story_log.append({"role": "Meu", "text": reply})
        self.sim.last_speech = reply
        self.scene_index += 1
        next_sc = SCENES_V24[self.scene_index]
        if self.scene_index == 5:
            ag.battery = 28.0
        self.story_log.append({"role": "GM", "text": next_sc["gm_narration"]})
        return self.state()

    def state(self) -> Dict[str, Any]:
        ag = self.sim._get_agent()
        sc = SCENES_V24.get(self.scene_index, SCENES_V24[5])
        pm = ag.get_or_create_partner(self.speaker_id)
        return {
            "scene_index": self.scene_index,
            "total_scenes": 5,
            "scene_title": sc["title"],
            "choices": [] if self.ended else sc["choices"],
            "ended": self.ended,
            "ending": self.ending,
            "story_log": self.story_log[-14:],
            "role_card": ag.role_card.snapshot(),
            "meu_status": {
                "battery": round(ag.battery, 1),
                "fear": round(ag.emotions["fear"], 1),
                "relief": round(ag.emotions["relief"], 1),
                "conflict": round(ag.conflict, 1),
                "trust": round(float(pm.get("trust", 0.42)), 3),
                "caution": round(float(pm.get("caution_toward", 0.25)), 3),
                "relation_style": pm.get("relation_style", ""),
                "openness_O": round(float(ag.get_cb5t_state()["traits"]["O"]), 3),
                "hier_decision": ag.hierarchical_meta.get("decision", "stay_normal"),
                "f_charge": ag.hierarchical_meta.get("f_charge", 0.0),
                "f_stay": ag.hierarchical_meta.get("f_stay", 0.0),
                "discovered_walls": int((ag.spatial_grounding.obstacle_belief >= 0.35).sum()),
            },
        }
