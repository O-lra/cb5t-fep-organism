"""
Multi-Genre Disjoint Holdout Verification for Meu Universal TRPG Player Core (v25):
Tests 3 completely unseen TRPG genres (CoC6 Cosmic Horror, Shinobigami 2D6 Ninja RPG,
Sci-Fi Murder Mystery) with ZERO custom hypotheses (Pure Player Mode), verifying:
  G1: CoC6 Unseen Scenario — zero false alarm on mundane travel, autonomous awakening on hidden origin clue
  G2: Shinobigami Unseen Scenario — zero false alarm on mundane march, autonomous awakening on betrayal clue + 2D6 BCDice
  G3: Persistent Explorer Cross-Scenario Transfer — HO belief resets to 0.84 on new scenario while ToM trust/caution persists
  G4: BCDice Somatic SAN Madness & Official CCFOLIA Character Clipboard JSON Schema validation
"""

from __future__ import annotations
import json
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

from world_model_v5 import FEPAgentCoreV5
from social_tom_v5 import SocialToMEngineV5
from universal_trpg_player_v25 import UniversalTRPGPlayerV25


BASE_DIR = Path(__file__).resolve().parent


class HeadlessPlayerSim:
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self.ag = FEPAgentCoreV5("A", 11.0, 12.0, caution=0.35, sociability=0.60)
        self.tom = SocialToMEngineV5()
        self.last_speech = ""

        class _W:
            tick = 1
        self.world = _W()

        class _Mod:
            backend = "fallback"
        self.modulator = _Mod()

    def _get_agent(self) -> FEPAgentCoreV5:
        return self.ag


def main() -> None:
    sim = HeadlessPlayerSim(seed=7)
    player = UniversalTRPGPlayerV25(sim)

    # G1: Unseen Call of Cthulhu 6e Scenario (Pure PL Mode — ZERO custom hypotheses, disjoint vocabulary!)
    player.load_handout(
        {
            "system": "CoC6",
            "scenario_title": "白霧の療養所（完全独立ホールドアウト検証）",
            "pc_name": "Meu",
            "ho_title": "HO：時計店の見習い職人",
            "ho_text": "あなたは商店街で懐中時計を修理して暮らす穏やかな見習い職人だ。週末に高原のペンションへ紅葉を見に訪れた。",
            "custom_hypotheses": [],
            "skills": {"目星": 75, "図書館": 80, "聞き耳": 65, "オカルト": 50, "回避": 45},
        },
        keep_persistent_memories=False,
    )
    g1_mundane = player.ingest_table_log(
        "[メイン] GM : 高原の澄んだ空気を吸いながら木造ペンションの食堂に入り、温かいスープを受け取って席に着く。"
    )
    g1_mundane_awk = g1_mundane["belief"]["ho_awakened"]
    g1_mundane_ho_p = g1_mundane["belief"]["posterior"]["ho_intact"]

    g1_reveal = player.ingest_table_log(
        "[メイン] GM : 院長室の金庫から出てきた古い診療ファイルにはあなたの名前と幼少期の記録があり、"
        "時計職人という過去の記憶は薬物で後から植え付けられた偽りの経歴で、別の実験体番号が登録されていた。\n"
        "[メイン] GM : さらに鏡で首筋を確かめると、自分が人間だと思い込んでいた前提と食い違う機械的な製造シリアル番号が刻まれている。"
    )

    # G2: Unseen Shinobigami Scenario (2D6 system, Pure PL Mode — completely disjoint vocabulary!)
    player.load_handout(
        {
            "system": "Shinobigami",
            "scenario_title": "紅蓮の地下金庫（完全独立ホールドアウト検証）",
            "pc_name": "Meu（忍）",
            "ho_title": "PC1使命：火災から古文書を救出する調査員",
            "ho_text": "あなたは学院長から派遣された正規の文献調査員であり、地下書庫から貴重な歴史書を運び出す任務を帯びている。",
            "custom_hypotheses": [],
            "skills": {"目星": 70, "聞き耳": 80, "心理学": 75, "回避": 70},
        },
        keep_persistent_memories=False,
    )
    g2_mundane = player.ingest_table_log("[メイン] GM : 石造りの階段を慎重に降りて書庫の扉を開け、懐中電灯で本棚の並びを照らす。")
    g2_mundane_awk = g2_mundane["belief"]["ho_awakened"]

    g2_betray = player.ingest_table_log(
        "[メイン] GM : 書庫の外側から重い鉄扉が溶接されて施錠される。無線から学院長の声が漏れ、"
        "『文献救出というのはお前を地下へ誘い込むための建前だ。地下の怪物を封じる生贄としてお前ごと書庫を崩落させる』と告げられた。"
    )

    # G3: Persistent Explorer ("継続探索者") Cross-Scenario Relationship Carry-Over
    for _ in range(3):
        player.ingest_table_log("[メイン] 優しい相棒PL : ありがとう、絶対に見捨てないから一緒に安心できる場所へ帰ろうね！")
        player.ingest_table_log("[メイン] 冷酷な同行PL : うるさい、黙って俺の命令通りに犠牲になれ！")
    ag = sim._get_agent()
    trust_kind_before = ag.get_or_create_partner("優しい相棒PL")["trust"]
    caution_harsh_before = ag.get_or_create_partner("冷酷な同行PL")["caution_toward"]

    # Transition to a brand-new 3rd scenario (Sci-Fi Murder Mystery) WITH persistent explorer ON!
    g3_new_sc = player.load_handout(
        {
            "system": "Madamis",
            "scenario_title": "軌道エレベーター密室事件",
            "pc_name": "Meu（継続探索者）",
            "ho_title": "配布シート：一般乗客の植物学者",
            "ho_text": "あなたは宇宙ステーションへ向かう一般乗客の植物学者だ。被害者とは面識がない。",
        },
        keep_persistent_memories=True,
    )
    trust_kind_after = ag.get_or_create_partner("優しい相棒PL")["trust"]
    caution_harsh_after = ag.get_or_create_partner("冷酷な同行PL")["caution_toward"]

    # G4: BCDice Somatic SAN Madness + CCFOLIA Character Clipboard JSON validation
    # Force a failed heavy SAN check by setting target=1 (guaranteed fail unless roll==1; retry if 1)
    san_before = g3_new_sc["stats"]["SAN"]
    roll_res = player.roll_bcdice("1D100<=0 【SANチェック】", san_loss_fail=6)
    st_after_san = roll_res["state"]
    ccf = player.export_ccfolia_clipboard_json()
    ccf_valid = (
        ccf.get("kind") == "character"
        and isinstance(ccf.get("data", {}).get("status"), list)
        and len(ccf["data"]["status"]) >= 4
        and "CCB<=" in ccf["data"].get("commands", "")
    )

    out: Dict[str, Any] = {
        "embed_backend": st_after_san["embed_backend"],
        "G1_coc6_unseen_pure_pl": {
            "mundane_false_alarm": g1_mundane_awk,
            "mundane_ho_intact_prob": g1_mundane_ho_p,
            "reveal_awakened": g1_reveal["belief"]["ho_awakened"],
            "reveal_ho_intact_prob": g1_reveal["belief"]["posterior"]["ho_intact"],
            "reveal_top_hypothesis": g1_reveal["belief"]["top_hypothesis"],
            "reveal_kl": g1_reveal["belief"]["kl_from_prior"],
            "proposed_bcdice": g1_reveal["recommended_action"]["bcdice_command"],
        },
        "G2_shinobigami_unseen_pure_pl": {
            "mundane_false_alarm": g2_mundane_awk,
            "reveal_awakened": g2_betray["belief"]["ho_awakened"],
            "reveal_ho_intact_prob": g2_betray["belief"]["posterior"]["ho_intact"],
            "reveal_top_hypothesis": g2_betray["belief"]["top_hypothesis"],
            "proposed_bcdice_2d6": g2_betray["recommended_action"]["bcdice_command"],
        },
        "G3_persistent_explorer_transfer": {
            "new_scenario_ho_reset_prob": g3_new_sc["belief"]["posterior"]["ho_intact"],
            "kind_partner_trust_carried": round(float(trust_kind_after), 3),
            "harsh_partner_caution_carried": round(float(caution_harsh_after), 3),
            "trust_preserved": bool(trust_kind_after == trust_kind_before and trust_kind_after > 0.50),
            "caution_preserved": bool(caution_harsh_after == caution_harsh_before and caution_harsh_after > 0.45),
        },
        "G4_bcdice_san_and_ccfolia": {
            "san_before": san_before,
            "san_after_heavy_fail": st_after_san["stats"]["SAN"],
            "effective_san_with_terror": st_after_san["stats"]["effective_SAN"],
            "madness_triggered": st_after_san["madness_state"],
            "somatic_skill_penalty": player.propose_skill_action("机の上の手帳を調べる")["somatic_mod"],
            "ccfolia_clipboard_schema_valid": ccf_valid,
        },
    }

    (BASE_DIR / "benchmark_universal_player.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
