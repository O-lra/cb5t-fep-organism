# Meu — Local CB5T + FEP-AI Cognitive Organism & Pure Biological Predictive-Coding Core (`v21.2` → `v23純-3L / Bio-Copy`)

**Author:** `O-lra` ｜ **X (Twitter):** https://x.com/Olauec ｜ **BOOTH（無料ワンクリック配布）:** https://o0lmeu.booth.pm/items/9538801

![Meu 30-second Demo](./meu_demo_30s.gif)

**Meu（メウ / ミュー）** は、**Cybernetic Big Five Theory × Free Energy Principle & Active Inference** の理論枠組み（DeYoung, 2015; Safron & DeYoung, 2021; Safron & Sheikhbahaee, 2023）を、**個人 PC 1 台・完全ローカル・API 課金ゼロ** で動くエンドツーエンド人工人格／人工生命コアとして実装し、**同一の外側モジュール（2 層 RAG・多人数 ToM・声帯 LLM・`/api/v1/*`）のまま頭脳コア・身体接地・汎用 TRPG プレイヤーへ 5 段階で進化・比較検証した** オープンソースリファレンス実装です。

| バージョン | 頭脳コア・身体接地・ゲーム展開の進化 | 主要検証結果 | 詳細 |
| :--- | :--- | :--- | :--- |
| **`Meu v21.2`** | 単層 CB5T+FEP-AI 精度重み MPPI＋768d ゲート 2 層 RAG＋多人数 ToM | 未経験捏造 **0/6 vs 6/6** ($p=0.0022$)・無関係混入 **0/12 vs 7/12** ($p=0.0046$)・孤立精度シフト **`+0.198`** | [PAPER_v21.md](./PAPER_v21.md) |
| **`Meu v22.0`** | 2 階層メタ精度調停（気質/気分 2 時間スケール・ルールと絆の葛藤） | 低電池 28% 信頼危機踏みとどまり **100% vs 0%**・38% `if` 文ゼロで 200 tick 生存 **100%** | [README_v22.md](./README_v22.md) |
| **`Meu v23.0`** | 3 層局所皮質マイクロサーキット（96 変数 ODE, `0.40ms/step`）＋行動パラメータ同化 PoC | ショック後皮質残響 **10.0 tick**・動作ジャーク **11.5% 改善**・ペルソナ同化 MSE **最大 93.0% 削減** | [README_v23.md](./README_v23.md) |
| **`Meu v24.1`** | Spot 型 4 足末梢シミュレータ（`/spot`）＋モーター非依存 **空間予測誤差 $\varepsilon_{\text{space}}$ 立体接地**＋オンライン歩幅適応 | 暗闇衝突 **73.1% 削減**・地図精度 **99.1%**・滑り路面適応誤差 **97.7% 削減**（幻の壁 0）・壁チートなし 200 tick 生存 **100%** | [README_v24.md](./README_v24.md) |
| **`Meu v25.0-trpg`** | **汎用 TRPG プレイヤーコア（`/player`）＋ 5 シーン体験版（`/trpg`）**（768d ゼロ辞書 HO 矛盾覚醒・BCDice/SAN狂気・ココフォリア `Ctrl+V` 駒出力・超シンプルゲームUI ⇄ フル内部脳解析切替） | 未見 3 ジャンル純 PL 自動覚醒 **誤報 0% / 覚醒 100%**・5 シード 4 エンド創発分岐 **100%**・継続探索者の信頼/警戒引き継ぎ実証・Ollama なし単体オフライン起動対応 | [README_v24_trpg.md](./README_v24_trpg.md) |
| **`Meu v26.0-robot`** | **3D ボクセル空間接地・3D 突風適応・確定的安全ウォッチドッグ RTH**＋PX4 MAVLink / ROS 2 実機ブリッジ雛形（`/api/v1/spatial_error_3d`） | ノイズ $\sigma=0.025\text{m}$ 下で暗闇 3D 柱・天井衝突 **98.3% 削減**（到達 100%）・3D 突風ドリフト **59.1% 削減**（幻の壁 0）・強制 RTH **100%** | [MEU_FIRST_FLIGHT_SPEC.md](./MEU_FIRST_FLIGHT_SPEC.md) |
| **`Meu v23純-3L / Bio-Copy`** | **無色3階層予測符号化ODE（L0/L1/L2）＋連続RLS世界モデル＆2段CBF安全バリア＋海馬–新皮質CLS睡眠統合＋ゼロ構造バイアス生物コピーエンジン**（Backpropゼロ `FeedbackAlignment+Oja`・非有界ログ空間進化・ベイズ逆分散モダリティ統合・適応ホライズン） | 遅延罠 **50/50 (100%)**・未知7手2段鍵 **40/40 (100%)**・シフト後CBF衝突 **0/30**（8D `0.163 ms`）・睡眠MSE **-64.9%** / 忘却 **-31.1%**・ゼロ外部モデル3個体同時進化 **`1.35秒`**（CPU単体） | [`pure_bio_copy_v23_3l.py`](./pure_bio_copy_v23_3l.py) |

### Latest Pure Biological Autonomous Core (`v23純-3L` + CLS Sleep + Continuous CBF + Zero-Structural-Bias Bio-Copy)
All 5 general-purpose core modules run **100% offline on CPU (NumPy only, zero GPU, zero external pretrained models, zero character/domain bias)**:
- [`cortical_microcircuit_v23_jun_3l.py`](./cortical_microcircuit_v23_jun_3l.py) — 3-level colorless predictive-coding ODE (`L0/L1/L2`) + multi-step `Beam-EFE` planning (`python cortical_microcircuit_v23_jun_3l.py`)
- [`world_model_subgoal_v23_3l.py`](./world_model_subgoal_v23_3l.py) — Online self-learned world model + L2 automatic subgoal chaining (`python world_model_subgoal_v23_3l.py`)
- [`continuous_world_model_subgoal_v23_3l.py`](./continuous_world_model_subgoal_v23_3l.py) — Continuous probabilistic RLS world model + uncertainty-adaptive horizon + 2-step learned CBF safety barrier (`python continuous_world_model_subgoal_v23_3l.py`)
- [`hippocampus_neocortex_sleep_v23_3l.py`](./hippocampus_neocortex_sleep_v23_3l.py) — Complementary Learning Systems (Fast Hippocampus + Plastic Neocortex) + offline SWR sleep replay & synaptic pruning (`python hippocampus_neocortex_sleep_v23_3l.py`)
- [`pure_bio_copy_v23_3l.py`](./pure_bio_copy_v23_3l.py) — Species- & modality-agnostic Zero-Structural-Bias Biological Copy Engine (unbounded log-space genome evolution, Bayesian inverse-variance multi-modal precision fusion, adaptive L2 horizon, and **backprop-free `FeedbackAlignment + Oja` sleep consolidation**: `python pure_bio_copy_v23_3l.py`)
- [`pure_bio_copy_v23_3l_b.py`](./pure_bio_copy_v23_3l_b.py) — **Model B (Zero-Constant Self-Growing Bio-Copy)**: eliminates remaining design constants via 10-gene log-space metaplasticity (evolved LRs), body-inferred channels/actions, and VFE-driven neocortical neurogenesis & pruning (`python pure_bio_copy_v23_3l_b.py` runs side-by-side Model A vs B benchmark: `-36.2%` VFE, `8.49 ms` sleep)
- [`pure_bio_copy_v23_3l_c.py`](./pure_bio_copy_v23_3l_c.py) — **Model C**: adds zero-label hippocampal L2 subgoal chaining + experience-learned 2-step CBF safety barrier (`python pure_bio_copy_v23_3l_c.py`)
- [`pure_bio_copy_v23_3l_c2.py`](./pure_bio_copy_v23_3l_c2.py) — **Model C2**: removes all discrete `if` subgoal switching rules via continuous Bayesian softmax neural competition (`-75%` closed-loop repeat collisions: `python pure_bio_copy_v23_3l_c2.py`)
- [`pure_bio_copy_v23_3l_c2_deka.py`](./pure_bio_copy_v23_3l_c2_deka.py) — **Model C2-Deka (`C2デカ`)**: 4-column Thin-Slice cortical network (`2,304` ODE vars) + continuous action-space MPPI-EFE + interoceptive body model + multi-stage backprop-free deep sleep (`13.3 ms/step`, `python pure_bio_copy_v23_3l_c2_deka.py`)
- [`pure_bio_copy_v23_3l_ac2.py`](./pure_bio_copy_v23_3l_ac2.py) — **Model AC2**: Model A deterministic fixed-memory container (`n_hidden=16`, stable LRs) scaled to C2-Deka's 4-column `2,304`-var continuous MPPI + CBF architecture (`VFE 0.01947`, `12.7 ms/step`, embedded/RTOS/FPGA-ready: `python pure_bio_copy_v23_3l_ac2.py`)
- [`pure_bio_copy_v23_3l_c2_deka_noshiki.py`](./pure_bio_copy_v23_3l_c2_deka_noshiki.py) — **Model C2-Deka-NoShiki (`C2デカ・しきいなし`)**: eliminates fixed interoceptive thresholds via online Homeostatic Z-score anomaly detection + bio-realistic distance-decaying E/I 80:20 Thin-Slice topology (`python pure_bio_copy_v23_3l_c2_deka_noshiki.py`)

- 部外者向け全体仕様書（ドローン・農業・工場・介護・TRPG 実用ガイド）：[MEU_FIRST_FLIGHT_SPEC.md](./MEU_FIRST_FLIGHT_SPEC.md)

- 告知テンプレート・30 秒デモ撮影台本：[LAUNCH_KIT.md](./LAUNCH_KIT.md)
- 3 バージョン直接比較ログ：[comparison_v21_v22_v23.json](./comparison_v21_v22_v23.json)

> **English Summary:** An end-to-end local cognitive organism prototype implementing **Cybernetic Big Five Theory + Free Energy Principle / Active Inference (CB5T + FEP-AI)** on a single consumer PC (zero paid APIs). It demotes the local LLM (`gemma3:4b` via Ollama) to a *grounded vocal tract* controlled by a PyTorch visual world model (`MobileNetV3-Small` + `128×128` VAE), Big Five precision-weighted continuous MPPI planning, a multi-step causal graph with counterfactual regret, a dual-layer 768d SQLite RAG with Ebbinghaus forgetting & sleep consolidation, and multi-speaker Theory of Mind (ToM).

---

## 主な特徴（なぜ通常のプロンプト AI と違うのか）

1. **LLM を「脳」から「声帯」へ降格**
   - 知覚（`MobileNetV3-Small` + `128×128` VAE の変分自由エネルギー VFE）・聴覚（Web Audio FFT）・感情・身体ホメオスタシス（実バッテリー消費・充電帰還）・行動計画（連続 5 次元 MPPI）を PyTorch / Python コアが担い、ローカル LLM（`gemma3:4b`）は内部状態の発話化だけを担当します。
2. **CB5T + FEP-AI 精度重みによる性格→行動の直接制御**
   - Big Five 5 因子 $(N, O, E, A, C)$ と上位 2 メタ因子（Stability $\alpha$ / Plasticity $\beta$）から精度重み（$\pi_{\text{threat}}, \pi_{\text{epistemic}}, \pi_{\text{reward}}, \pi_{\text{social}}, \pi_{\text{goal}}$）を算出し、連続行動 MPPI を直接変調します。
3. **768 次元ニューラルゲート付き 2 層物理分離 RAG**
   - 中立一般知識 DB（526 項目）と個体体験エピソード DB（エビングハウス忘却＋睡眠時圧縮）を SQLite で物理分離し、768 次元多言語埋め込み（`paraphrase-multilingual`）のニューラルゲートで「未経験捏造」「無関係記憶の混入」「中立 DB の感情汚染」を構造的に防ぎます。
4. **多人数 ToM（話者別独立モデル）**
   - 話者ごとに独立した信頼・親和・警戒モデルを保持し、直前の緊張（`fear=25.0`）を不自然にリセットせず「警戒対象」と「信頼相手」を自然に言い分けます。
5. **ゲーム／コンパニオンロボットへそのまま接続できる HTTP JSON API**
   - Unity / Godot / Live2D / VRM や Raspberry Pi / Jetson 搭載ペットロボットから `/api/state`・`/api/chat`・`/api/select_speaker`・`head_pose (yaw/pitch)` をそのまま利用できます（詳細は [PRODUCT_ROADMAP.md](./PRODUCT_ROADMAP.md)）。

---

## アーキテクチャ概要

```mermaid
flowchart LR
    ENV["外界<br/>カメラ + 実マイクFFT + 話者別チャット + 仮想身体電池"] --> PER["MobileNetV3-Small(576d) + 128x128 VAE (VFE)<br/>&amp; Web Audio FFT"]
    PER --> CB5T["CB5T + FEP-AI 特性エンジン<br/>Big Five (N,O,E,A,C) ＆ Stability(α)/Plasticity(β)<br/>→ 精度重み π_threat / π_epi / π_rew / π_social / π_goal"]
    CB5T --> MPPI["連続5次元 MPPI 期待自由エネルギー近似計画<br/>＋ 多段因果遷移グラフ(深さ3)＆真の反実仮想後悔"]
    CB5T <--> RAG["2層 SQLite 768d RAG<br/>中立知識526語(ニューラル汚染防御)<br/>/ 個体体験DB(エビングハウス忘却＆睡眠圧縮)"]
    CB5T <--> TOM["多人数 ToM (話者別独立モデル＋話者別音声帰属)<br/>優しい人 / 厳しい人ごとの信頼・警戒・約束"]
    RAG --> GATE["768d ニューラル意図ルーター (初回54.8ms / 既出0.27ms)<br/>未体験拒否 / 中立一般知識 / 体験・情動対話"]
    TOM --> GATE
    GATE --> LLM["ローカル Ollama (gemma3:4b)<br/>『声帯』のみ（CPU競合回避済み）"]
```

---

## 検証結果ハイライト（`v21.2`・データリークゼロ独立ホールドアウト）

- **5 シード定量アブレーション**（[benchmark_results_v21.json](./benchmark_results_v21.json)）：
  - 独立ホールドアウト 24 問意図分類：**22/24 (91.7%)**（初回 54.83 ms / キャッシュ 0.268 ms）
  - 独立ホールドアウト 16 問 KB 汚染防御：ゼロキーワード個人感情遮断 **6/6 (100%)** vs 旧 18 語規則 **0/6 (0%)**
  - 多段因果グラフ（2 手先遅延報酬）：深さ 3 最適選択 **100%** vs 1 段貪欲 **0%**
  - 完全孤立統制（`fear/loneliness/重み/スキル0` 完全固定）での CB5T 精度重み単独による MPPI 社交接近シフト：**`+0.198 ± 0.003`**
- **独立ホールドアウト 12 問 × 4 条件実発話検証（`gemma3:4b`）**（[speech_grounding_eval_v21.json](./speech_grounding_eval_v21.json)）：
  - 未経験エピソード捏造：**0/6** vs 素の LLM `BARE` **6/6**（Fisher 両側 **$p = 0.0022$**）
  - 無関係記憶（青いマグカップ）混入：**0/12** vs 制約付き `FAIR` **7/12**（Fisher 両側 **$p = 0.0046$**）
  - 手動状態書き換えゼロ（`fear=25.0` 固定）での多人数 ToM 態度分岐を実証

詳細な数理・エラー分析・限界は [PAPER_v21.md](./PAPER_v21.md) および [TECH_ARTICLE_v21.md](./TECH_ARTICLE_v21.md) を参照してください。

---

## クイックスタート（Windows / Mac / Linux）

### 前提環境
- Python 3.10+
- [Ollama](https://ollama.com/)（ローカル LLM / 埋め込みサーバー）

### 1. 依存パッケージのインストール
```bash
pip install -r requirements.txt
```

### 2. Ollama モデルの取得
```bash
ollama pull gemma3:4b
ollama pull paraphrase-multilingual
```

### 3. 中立一般知識 DB（526 項目）の初回構築と起動
**Windows（PowerShell ワンクリック起動 — 最新 `v25.0-trpg`）:**
```powershell
.\start_v24_trpg.ps1
# 汎用TRPGプレイヤー: http://127.0.0.1:8789/player
# 5シーン体験版:     http://127.0.0.1:8789/trpg
# 4足Spot 3D空間:    http://127.0.0.1:8789/spot
# フル内部脳画面:    http://127.0.0.1:8789/
```

**手動起動（Windows / Mac / Linux 共通）:**
```bash
# 初回のみ: 526語の中立一般知識DBを生成
python expand_kb_v20.py

# サーバー起動 (macOS/Linux: export OLLAMA_MODEL=gemma3:4b)
OLLAMA_MODEL=gemma3:4b python server_v5.py
# ブラウザで http://127.0.0.1:8785/ を開く
```

※ GPU 環境でマルチモーダル VLM や裏自発発話を有効化する場合は `ENABLE_OLLAMA_VLM=1` / `ENABLE_BG_OLLAMA=1` を設定してください（CPU 環境ではチャット応答を優先するためデフォルト無効）。

---

## ベンチマーク・発話検証の再現手順

```bash
# 7項目・5シード定量検証（benchmark_results_v21.json を再生成）
python run_benchmark_v21.py

# 12問×4条件実発話検証＋Fisher正確検定＋同一状態多人数ToM（speech_grounding_eval_v21.json を再生成）
python run_speech_grounding_eval_v21.py
```

---

## 分離共通化構成（頭脳コア ⇔ 共通 `/api/v1/*` ⇔ ゲーム／ロボット）

本リポジトリは **頭脳コア（CB5T + FEP-AI）** と **身体・フロントエンド** を `organism_bridge_v21.py` と軽量 REST API（`/api/v1/*`, CORS 対応）で完全分離しています。同じ頭脳サーバーに、ゲームとペットロボットのどちらのクライアントもそのまま接続できます：

- **研究モニター UI**：`http://127.0.0.1:8785/`（`web_ui_v5.html`）
- **ゲーム／コンパニオンペット UI**：`http://127.0.0.1:8785/pet`（[clients/pet_game_ui.html](./clients/pet_game_ui.html) — `/api/v1/*` のみに依存する独立クライアント）
- **ペットロボット実機ブリッジ**：[clients/robot_bridge_sample.py](./clients/robot_bridge_sample.py)（標準ライブラリのみ、Raspberry Pi / Jetson / ESP32 2 軸サーボ＋OLED＋タッチセンサ対応、`python clients/robot_bridge_sample.py --demo` で単体試験可）
- **共通 API 契約**（`organism_bridge_v21.py`）：`GET /api/v1/state`・`POST /api/v1/touch`・`POST /api/v1/audio_tone`・`POST /api/v1/chat`・`POST /api/v1/speaker`・`POST /api/v1/sleep`

詳細な接続設計・ハードウェア構成・公開戦略は [PRODUCT_ROADMAP.md](./PRODUCT_ROADMAP.md) をご覧ください。

---

## 参考文献（理論基盤）
- DeYoung, C. G. (2015). *Cybernetic Big Five Theory*. Journal of Research in Personality, 56, 33–58.
- Safron, A., & DeYoung, C. G. (2021). *Integrating Cybernetic Big Five Theory with the Free Energy Principle*. Elsevier.
- Safron, A., & Sheikhbahaee, Z. (2023). *Towards Understanding Persons and Their Personalities with Cybernetic Big 5 Theory and the FEP-AI Framework*. IWAI / Springer.
- Friston, K., et al. (2017). *Active Inference: A Process Theory*. Neural Computation.
- Sumers, T. R., et al. (2024). *Cognitive Architectures for Language Agents (CoALA)*. TMLR.
- Taniguchi, T., et al. (2025). *Generative Emergent Communication: Large Language Model is a Collective World Model*. arXiv:2501.00226.

## ライセンス
[MIT License](./LICENSE)
