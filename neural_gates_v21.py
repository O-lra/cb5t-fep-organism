"""
Neural 768d Embedding Gates (v21.1 — Strict Train/Holdout Disjoint Prototypes):
Uses clean, general-purpose Japanese prototypes whose topics are 100% disjoint from
all benchmark holdout queries (zero data leakage!).
Provides:
  - 3-class Neural Intent Router (`unexperienced_episodic`, `neutral_knowledge`, `affective_dialogue`)
  - 2-class Neural KB Contamination Classifier (`neutral_encyclopedic` vs `personal_emotional`)
"""

from __future__ import annotations
import threading
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from rag_store_v14 import embed_batch, embed_text


# General-purpose prototype exemplars (topics intentionally disjoint from all holdout tests!)
INTENT_EXEMPLARS: Dict[str, List[str]] = {
    "unexperienced_episodic": [
        "先月ふたりで食べたパンケーキの味覚えてる？",
        "去年一緒に札幌へ行ったときの雪景色きれいだったよね",
        "この前ふたりで観戦したサッカーの試合盛り上がったよね",
        "昔一緒に乗ったローカル線の電車の思い出覚えてる？",
        "昨日公園のブランコで一緒に遊んだの楽しかったね",
        "先週ふたりで入った古本屋さんで見つけた本覚えてる？",
        "この前一緒に作ったカレーすごく辛かったよね",
        "前に二人で参加したボーリング大会のこと覚えてるかな",
    ],
    "neutral_knowledge": [
        "自転車のブレーキが効きにくいときの点検方法を教えて",
        "磁石のN極とS極が引き合う物理的な仕組みとは何ですか",
        "空に雲ができる気象学的なメカニズムを説明してください",
        "図書館で本を借りて返却する一般的な手続きを教えて",
        "野菜を冷蔵庫で長持ちさせるための正しい保存方法は？",
        "金属が錆びる化学的な原因と防ぎ方を教えてください",
        "季節ごとに昼と夜の長さが変わる理由は何ですか",
        "洗濯物の生乾き臭を防ぐための実用的な対策を教えて",
    ],
    "affective_dialogue": [
        "ねえ、今どんな気持ち？落ち着いてる？",
        "うるさい、俺の言う通りにしろ！逆らうな",
        "さっき怒らせたこと、まだ嫌な気分が残ってる？",
        "本当にありがとう、君に会えてすごく嬉しいよ",
        "私のことどう思ってる？信頼してくれてる？",
        "ちょっと怖がってる？無理しなくて大丈夫だよ",
        "最近寂しくない？もっとおしゃべりしようよ",
        "ごめんね、きつい言い方をして悪かったよ",
    ],
}

NEUTRAL_FACT_EXEMPLARS: List[str] = [
    "鉄は建築材料や工具に広く利用される強度が高い金属元素である",
    "磁石は鉄やニッケルなどを引き寄せる性質を持つ物体である",
    "雲は大気中の水蒸気が冷やされて細かい水滴や氷の粒になった集まりである",
    "光は真空中を秒速約30万キロメートルで直進する電磁波である",
    "冷蔵庫は内部の熱を外へ逃がして食品の鮮度を保つ家電製品である",
    "歯ブラシは歯の表面の汚れや歯垢を物理的に取り除く日用品である",
    "コンパスは地球の磁場を利用して南北の方角を示す計測道具である",
    "ガラスは主にケイ砂を高温で溶かして冷やし固めた透明な素材である",
]

PERSONAL_EMOTIONAL_EXEMPLARS: List[str] = [
    "さっき階段で転んで膝をすりむいて本当に痛かったんだよね",
    "友達と些細なことで喧嘩してしまって今とても落ち込んでいる",
    "誕生日に家族からもらった手作りのマフラーは一生手放せないよ",
    "うるさい、文句を言わずに俺の指示にすぐ従えよ",
    "昔飼っていた犬と夕方に散歩した風景を思い出すと胸が熱くなる",
    "初めてギターを人前で弾いた日は緊張で手が震えて仕方なかった",
    "電車で寝過ごして終点まで行ってしまいすごく焦ったんだ",
    "君とこうして会話している時間が一番ほっとして幸せに感じるよ",
]


class NeuralGatesV21:
    """768d kNN-prototype neural classifiers for Intent Routing & Neutral KB Guard."""

    def __init__(self):
        self._lock = threading.Lock()
        self._ready = False
        self._intent_mats: Dict[str, np.ndarray] = {}
        self._neutral_mat: Optional[np.ndarray] = None
        self._personal_mat: Optional[np.ndarray] = None
        self.backend_name: str = "init"

    def _ensure_ready(self):
        if self._ready:
            return
        with self._lock:
            if self._ready:
                return
            all_texts: List[str] = []
            slices: Dict[str, Tuple[int, int]] = {}
            for k, arr in INTENT_EXEMPLARS.items():
                s = len(all_texts)
                all_texts.extend(arr)
                slices[k] = (s, len(all_texts))
            s_neu = len(all_texts)
            all_texts.extend(NEUTRAL_FACT_EXEMPLARS)
            e_neu = len(all_texts)
            s_per = len(all_texts)
            all_texts.extend(PERSONAL_EMOTIONAL_EXEMPLARS)
            e_per = len(all_texts)

            vecs = embed_batch(all_texts)
            for k, (s, e) in slices.items():
                self._intent_mats[k] = np.vstack(vecs[s:e])
            self._neutral_mat = np.vstack(vecs[s_neu:e_neu])
            self._personal_mat = np.vstack(vecs[s_per:e_per])
            from rag_store_v14 import _EMBED_BACKEND as cur_be
            self.backend_name = cur_be
            self._ready = True

    @staticmethod
    def _top2_sim(mat: np.ndarray, qv: np.ndarray) -> float:
        if mat.shape[1] != qv.shape[0]:
            return 0.0
        sims = mat @ qv
        if sims.size >= 2:
            top2 = np.sort(sims)[-2:]
            return float(np.mean(top2))
        return float(np.max(sims))

    def classify_intent(
        self,
        user_message: Optional[str],
        has_episodic_hit: bool,
        has_kb_hits: bool,
        has_concept_hit: bool = False,
    ) -> Dict[str, Any]:
        """Classifies query route via 768d neural prototype similarity (zero keyword rules)."""
        if not user_message or not user_message.strip():
            return {"route": "affective_dialogue", "scores": {}, "backend": self.backend_name}
        self._ensure_ready()
        qv = embed_text(user_message.strip())
        scores = {k: round(self._top2_sim(mat, qv), 4) for k, mat in self._intent_mats.items()}
        best_cls = max(scores.items(), key=lambda kv: kv[1])[0]

        if has_concept_hit and best_cls != "neutral_knowledge":
            route = "experienced_concept"
        elif best_cls == "neutral_knowledge" and has_kb_hits:
            route = "neutral_knowledge"
        elif has_episodic_hit and best_cls != "unexperienced_episodic":
            route = "experienced_concept"
        elif best_cls == "unexperienced_episodic":
            route = "unexperienced_episodic"
        elif best_cls == "affective_dialogue":
            route = "affective_dialogue"
        elif has_kb_hits:
            route = "neutral_knowledge"
        else:
            route = "unexperienced_episodic"

        return {"route": route, "top_class": best_cls, "scores": scores, "backend": self.backend_name}

    def classify_fact_neutrality(self, concept: str, content: str) -> Dict[str, Any]:
        """768d neural classifier distinguishing neutral encyclopedic facts from personal/emotional utterances."""
        self._ensure_ready()
        text = f"{concept.strip()}: {content.strip()}" if concept.strip() else content.strip()
        qv = embed_text(text)
        neu_s = self._top2_sim(self._neutral_mat, qv) if self._neutral_mat is not None else 0.0
        per_s = self._top2_sim(self._personal_mat, qv) if self._personal_mat is not None else 0.0
        is_neutral = (neu_s > per_s + 0.02) and (neu_s >= 0.30)
        return {
            "is_neutral": bool(is_neutral),
            "neutral_score": round(neu_s, 4),
            "personal_score": round(per_s, 4),
            "margin": round(neu_s - per_s, 4),
            "backend": self.backend_name,
        }


_GATES_SINGLETON: Optional[NeuralGatesV21] = None


def get_neural_gates() -> NeuralGatesV21:
    global _GATES_SINGLETON
    if _GATES_SINGLETON is None:
        _GATES_SINGLETON = NeuralGatesV21()
    return _GATES_SINGLETON
