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

---

## 手法4（73,728変数イベント駆動・脳型実行）＆発達言語・実写視覚・長期計画シリーズ（`C2デカ・イ4`〜`発達10・統合自己モデル`）

単一CPU・GPUなし・逆伝播なし・外部LLM/事前学習重みなし・固定Top-Kなしで、`C2デカ`（`2,304` 変数）を **32倍（`73,728` 連続ODE変数：128コラム×64ch×3階層）** へ拡張し、幼児語創発・2D視線/遮蔽自己推定・VSA3重入れ子構文・4階層腹側視覚野（`V1→V2→V4→IT`）・実写CIFAR-10認識（`70.56%`）・72時間L4アロスタシス・メタ認知まで段階的に統合した13本の純粋科学モジュールです。

| モデル名 | ファイル | 主な特徴・単一CPU実測値 |
| :--- | :--- | :--- |
| **`C2デカ・イ4`** | `pure_bio_copy_v23_3l_c2_deka_i4.py` | 128コラム **`73,728` ODE変数**・イベント駆動（固定Top-Kなし・厳密遅延減衰 `exp(-dt/τ)`・E/I 80:20・しきい値0）：平常 `0.8%` (`16.96 ms`) → 危機 `42.2%` 覚醒、深睡眠 `-22.2%` |
| **`C2デカ・しきい4`** | `pure_bio_copy_v23_3l_c2_deka_shiki4.py` | `73,728` 変数イベント駆動＋実機ハード仕様の明示内受容しきい3点：平常 `9.30 ms` (`0.8%`) → 危機 `11.39 ms` (`41.4%`)、深睡眠 `-22.2%` |
| **`AC24`** | `pure_bio_copy_v23_3l_ac24.py` | 固定16ニューロン完全静的RAM（組込み/RTOS/FPGA向け）× `73,728` 変数イベント駆動：平常 `9.91 ms` / 危機 `10.02 ms`、深睡眠 `-15.8%` |
| **`C2デカ4言語`** | `pure_bio_copy_v23_3l_c2_deka4_gengo.py` | 辞書ゼロ幼児語言語野（ウェルニッケ音→映像想起 `0.995+` / ブローカ他者操作 `16.7%→100%` / 目隠し内言2段連鎖 `[7→5]`） |
| **`C2デカ4言語・発達2`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v2.py` | 2D皮質シート＋長距離白質束（Small-World）・0語から育つ可変語彙・空間重複3語文ゼロショット想像 (`0.9994`)・視覚+因果Lv.2心の理論 (`95.3%`警告 / `95.5%`沈黙) |
| **`C2デカ4言語・発達3`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v3.py` | 外部遮蔽フラグ `0` の2D視線・遮蔽自己推定層（壁遮蔽/直視/よそ見 3条件全PASS、`0.9 ms`）＋CPUイベント駆動DVS V1（静止背景 `0.0%`） |
| **`C2デカ4言語・発達4`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v4.py` | VSA巡回畳み込み＋予測符号化「説明消去」による**3重入れ子構文**完全展開 (`6.67 ms`) ＋ 中心窩サッカード (`14.1%`画素・`0.076 ms`) |
| **`C2デカ4言語・発達5`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v5.py` | 逆伝播ゼロ4階層腹側視覚野 `Retina → V1(8-Gabor) → V2(32-Hebbian) → V4(48-Hebbian) → IT`（`32×32` 位置ズレ `90.6%` / 明暗 `96.9%`、`0.9 ms`） |
| **`C2デカ4言語・発達6`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v6.py` | 前景・背景（遮蔽バー抑制）層＋30エポック反復学習＋ **`32×32 / 64×64 / 128×128`** マルチ解像度統合（`3.0〜4.4 ms`） |
| **`C2デカ4言語・発達7`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v7.py` | 自律・課題集中カリキュラム（課題学習）＋多視点ITサブプロトタイプ＋RGB反対色チャネル（全3解像度 `75〜100%` / RGB背景 `100%`、`<2 ms`） |
| **`C2デカ4言語・発達8・実写`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v8_realphoto.py` | **CIFAR-10 本物の実写カラー写真（未見10,000枚）正答率 `70.56%`**（逆伝播ゼロ・外部重みゼロ・`3.8 ms/枚` CPU） |
| **`C2デカ4言語・発達9`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v9_longterm.py` | ラベルなし回転実写動画のスローフィーチャー学習（`+8.4 pt`）・VSA構文チャンク＋自己訂正対話・72時間L4アロスタシス長期計画（墜落 `0回` vs 従来 `7回`） |
| **`C2デカ4言語・発達10・統合自己モデル`** | `pure_bio_copy_v23_3l_c2_deka4_gengo_v10_unified.py` | 全機能統合＋FEPメタ認知（未知画像 `100%` 自律棄却・自信あり実写 `76.2%`）・異分野VSA構造アナロジー（水→電気ゼロショット）・パレート72時間L4計画（墜落 `0回`・仕事 `37`） |

```bash
# 単一CPU・1コマンド再現例（依存: numpy, pillow ※v8〜v10はCIFAR-10ローカル配置時）
python pure_bio_copy_v23_3l_c2_deka_i4.py
python pure_bio_copy_v23_3l_c2_deka_shiki4.py
python pure_bio_copy_v23_3l_ac24.py
python pure_bio_copy_v23_3l_c2_deka4_gengo.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v2.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v3.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v4.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v5.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v6.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v7.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v8_realphoto.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v9_longterm.py
python pure_bio_copy_v23_3l_c2_deka4_gengo_v10_unified.py
```

## ライセンス
[MIT License](./LICENSE)
---

## 発達11〜発達50（`v11`〜`v50`：200万画素視覚・身体/原始脳・3D SLAM・7-DOFアーム・4,096D統合脳・コア主導VLM/LLMブレーキ統一ランタイム）

CPU単体・誤差逆伝播ゼロ・外部LLM不使用を原則に、単一常駐統一ランタイム（`v50`）まで拡張・実測した40本の純粋／統合モデル群を追加公開しました。

| バージョン帯 | 主要モジュール・到達点 | 代表実測値（CPU単体） |
| :--- | :--- | :--- |
| **`v11`〜`v14`** | 形式論理FEP＋語用論分離、ネイティブ128px・200万画素（`1920×1080×3`）100%画素直読み動画学習 | `1920×1080` 直接 `17.1 FPS`・非線形Volterra世界モデル MSE `-77.5%` |
| **`v15`〜`v24`** | 日英ロジバン3言語構文→論理、100万文VSA検索、実Wiki/文学学習、外部状況ベクトルゼロの皮肉・本音検知 | 100万文VSA `15.26 MB` / `1.34 ms`、未知皮肉・本音 `4/4 (100%)` |
| **`v25`〜`v30`** | 単一常駐デーモン、活性拡散＋失語療法（SFA/VNeST）＋言語学3原理（有生性・Given→New・二重主語）、RustSGF二層DB、3万フレーム2層V2視覚 | 1枚3物体1080p `100% (15/15)`、2MP暗所マルチモーダル `16.7%→83.3%`、Tier 2混入 `0` |
| **`v31`〜`v36`** | Levelt 3段階発話、構造写像比喩創作（コピー率 `0%`）、人間5大ループ、睡眠固定化＋永続記憶、コア主導VLM/LLMブレーキ、皮質下反射＋自伝的好み | VLMコスト `75%` 削減、優等生AI/ウソ遮断 `100%`、TTC緊急回避 `0.001 ms` |
| **`v37`〜`v41`** | 因果統合度実測（PCI・$\Phi_{	ext{AR}}$・SCC・PR）、身体＋原始6中枢自律生存、16領野1,024D → **32領野4,096D小世界統合脳**＋5人同時「心の理論」＆信頼度 | 有効次元数 PR `6.52 → 1,010.43`（人間皮質帯域）・`SCC=1.000`・扁桃体1回学習再火傷 `0` |
| **`v42`〜`v45`** | 6領域連続頭内物理（熱/衝撃/滑り/流体/電気/重心）、3層V4・**10万フレーム直接2MP実写学習**、社会的痛み（島皮質/dACC）、海馬SLAM、FastICA音響分離、厳密多段POMDP-EFE、4-DOF IK＋把持力＋MPC | 10万フレーム2MP単体実写 `70.0%`（音込み `84.0%`）・厳密POMDP-EFE安全達成 `100%` |
| **`v46`〜`v50`** | 変容的創造性（前提外し新道具発明）、局所PCN・強競合5タスクEWC生涯学習・GNW/AST、**3D SLAM＋残響3ch FastICA＋7自由度ヌル空間障害物回避IK**、**統一常駐ランタイム（`v50`：実2MP JPEG Base64 VLM送信＋実音声VAD割り込み防止＋対話CLI）** | 3D SLAM `-97.7%`（3D地図 `100%`）・残響3ch `+15.08 dB`・7-DOF IK `0.027 mm`・EWC `1%→88%`・全14統合チェック `PASS` |

### 統一常駐ランタイム（`v50`）のクイック起動
```bash
# 全12系＋実2MP JPEG Base64 VLM＋実音声VAD＋永続状態復元の自動検証
python pure_bio_copy_v23_3l_c2_deka4_gengo_v50_true_unified_runtime.py
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v51_social_hierarchy_secrecy.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v51_social_hierarchy_secrecy.py) — Multi-agent dominance/coalition & 3-tier selective secrecy (`PUBLIC` / `IN_GROUP_ONLY` / `PRIVATE_SELF`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v53_emergent_self_restraint.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v53_emergent_self_restraint.py) — Unconstrained commons spontaneous self-restraint emergence via `argmin EFE` + online world-model calibration (zero hardcoded restraint rules)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v54_pure_v50_v51_composite.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v54_pure_v50_v51_composite.py) — **Pure `v50`×`v51` Composite Organism (No Artificial Safety Floor)**: unifies all 12 `v50` subsystems (`v46` creativity, `v44` POMDP-MCTS, `v43` social pain/guilt, `v47` GNW/AST, `v42` 6-domain physics) with uncapped `v51` hierarchy, coalition, 3-tier secrecy, and emergent guilt/GNW self-doubt (`0.038s`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v55_concept_learning_composite.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v55_concept_learning_composite.py) — **Online Language-Taught Concept Grounding (`v54` + New Concept Learning)**: detects unknown words, grounds natural-language explanations onto 6 embodied/social axes (`bodily_safety`, `physical_utility`, `trust`, `social_pain`, `secrecy`, `dominance`) with Tier-1/Tier-2 source trust filtering, changes subsequent behavior, and persists across reloads (`0.068s`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v56_mujoco_3d_embodied_society.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v56_mujoco_3d_embodied_society.py) — **Real MuJoCo `4.2.0` 3D Physics Connection (`v55` Embodied 4-Robot Society)**: connects `v55` directly to Google DeepMind's MuJoCo 3D rigid-body engine (`12,651 Hz` on CPU) — real collision-triggered 1-shot Amygdala fear (`0` repeat hits), 3D coordinate discovery shared `IN_GROUP_ONLY` to ally (physically arrives at `[2.03, 2.04]`) vs `PRIVATE_SELF` withheld from rival (`[-2.00, -2.02]`), emergent guilt/GNW self-doubt, and online concept grounding (`0.047s`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v57_multi_agent_debate.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v57_multi_agent_debate.py) — **Multi-Agent Embodied Debate**: trust-weighted Bayesian persuasion, `PUBLIC` vs `IN_GROUP_ONLY` honne/tatemae secrecy, faction split, and guilt/GNW self-doubt plan revision (`0.005s`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v58_tachikoma_continuous_chat_sync.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v58_tachikoma_continuous_chat_sync.py) — **Tachikoma-Style Continuous Multi-Turn Chat & Nightly Parallelization Sync**: unconstrained DMN topic digression (`8` topics, homeostatic battery interrupt) + `100%` factual sync while preserving per-unit individuality (`L2=0.565`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v59_universal_open_ended_adapter.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v59_universal_open_ended_adapter.py) — **Universal Open-Ended Adaptation Layer**: dictionary-free invented-word grounding (`ゾルバ`/`クラク`), body-agnostic MuJoCo `4.2.0` (`4.5kg` vs `14kg` w/ `45%` motor fault), `3/3` unseen random arenas, and lie/contradiction Tier-2 demotion + autonomous replan (`0.176s`)
- [`pure_bio_copy_v23_3l_c2_deka4_gengo_v60_live_webcam_vlm_bridge.py`](./pure_bio_copy_v23_3l_c2_deka4_gengo_v60_live_webcam_vlm_bridge.py) — **Live Webcam & Photo -> Real VLM (Ollama/OpenAI) -> Core Brain Bridge**: `cv2` capture + JPEG Base64 Vision API + real-time fear/concept grounding + atomic checkpoint (`0.281s`)
- [`meu_sdk/`](./meu_sdk/) & [`pyproject.toml`](./pyproject.toml) — **Production SDK (`meu-fep-sdk`)**: `10,000`-tick endurance (`5,771 ticks/s`, `p99=0.098ms`, peak `480 KB`, `0` NaN), atomic checkpoints, and zero-dependency HTTP JSON bridge for Unity / Unreal / ROS 2 ([`core.py`](./meu_sdk/core.py) | [`bridge.py`](./meu_sdk/bridge.py) | [`endurance.py`](./meu_sdk/endurance.py))

# 対話CLI（ローカル Ollama 等の実VLM/LLMを補綴接続する場合）
python pure_bio_copy_v23_3l_c2_deka4_gengo_v50_true_unified_runtime.py --interactive --vlm-url http://localhost:11434/v1/chat/completions --llm-url http://localhost:11434/v1/chat/completions
```
