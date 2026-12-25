# Cybernetic Big Five Theory × Free Energy Principle（CB5T + FEP-AI）のエンドツーエンド具現化：768次元ニューラルゲート付き2層RAG・多段因果反実仮想・多人数ToM・声帯LLMを統合した人工人格プロトタイプ（v21.2）

## 要旨（Abstract）
DeYoung（2015）の Cybernetic Big Five Theory（CB5T）と Friston の自由エネルギー原理・能動推論を統合する **CB5T + FEP-AI**（Safron & DeYoung, 2021; Safron & Sheikhbahaee, 2023）は、人格特性を静的な記述ラベルではなく目標志向サイバネティック系の制御パラメータ（精度重み付け・探索／利用バランス）として定式化する理論枠組みである。本研究では、CB5T + FEP-AI の理論的青写真を個人 PC 上で実働する人工人格プロトタイプ **v21.2** としてエンドツーエンド具現化した。本システムは、(1) Big Five 5 因子（$N, O, E, A, C$）および上位 2 メタ因子（Stability $\alpha$ / Plasticity $\beta$）を FEP-AI 精度重み（$\pi_{\text{threat}}, \pi_{\text{epistemic}}, \pi_{\text{reward}}, \pi_{\text{social}}, \pi_{\text{goal}}$）へ写像し、連続 5 次元 MPPI 行動選択の期待自由エネルギー近似目的関数を直接変調する `cb5t_engine_v21`、(2) キーワード規則を廃し 768 次元多言語埋め込み（`paraphrase-multilingual`）プロトタイプ分類で意図ルーティングと中立知識 DB（526 項目）の汚染防御を行う `neural_gates_v21`、(3) 2〜3 手先割引先読みと反実仮想後悔（Counterfactual Regret）を算出する多段因果遷移グラフ、(4) エビングハウス忘却曲線・間隔反復・睡眠時記憶圧縮を備えた 2 層 SQLite RAG、(5) 話者別の独立した心の理論（多人数 ToM）と声帯限定ローカル LLM（`gemma3:4b`）、(6) 実バッテリー消費と充電ドック・壁障害物を備えたホメオスタシス制御統合環境を単一閉ループに統合する。プロトタイプ文とトピック・文面が完全に非重複な独立ホールドアウト検証（24 問意図分類・16 問汚染防御）およびスキル・重み・内部状態を完全固定した純粋精度重み統制テストを含む 7 種の 5 シード検証、さらに **独立ホールドアウト 12 問 × 4 条件実発話検証（Fisher 正確検定）と手動状態書き換えゼロの多人数 ToM 検証** により、ホールドアウト意図分類 **22/24（91.7%）**（初回 54.83 ms / キャッシュ 0.268 ms）、ゼロキーワード個人感情汚染遮断 **6/6（100% vs 旧 18 語規則 0/6）**、完全孤立統制下での CB5T 精度重み単独による MPPI 社交接近シフト（**$+0.198 \pm 0.003$**）、未経験捏造 **0/6 vs `BARE` 6/6（$p = 0.0022$）**、無関係マグカップ混入 **0/12 vs `FAIR` 7/12（$p = 0.0046$）**、および全体恐怖状態（`fear=25.0`）を一切書き換えない同一状態下でのクリーンな話者別実発話分岐を実証した。

---

## 1. はじめに
大規模言語モデル（LLM）にシステムプロンプトで性格を演技させる従来の人格エージェントは、① 未経験の過去を容易に捏造する、② 質問と無関係な記憶を別話題へ混入させる、③ 強い緊張イベントの直後でもステートレスに迎合状態へ復帰する、といった構造的脆弱性を持つ。

この課題に対し、DeYoung（2015）の **Cybernetic Big Five Theory（CB5T）** と Karl Friston の **自由エネルギー原理・能動推論（FEP-AI）** を統合し、人格特性を「自己維持・目標追求システムの制御パラメータ（予測誤差への精度重み付け等）」として捉える枠組みが提唱されている（Safron & DeYoung, 2021; Safron & Sheikhbahaee, 2023）。しかし既存論考は主に理論提案や小規模離散 MDP（`pymdp` 等）の概念検証に留まり、視覚・聴覚・記憶分離・多段因果・声帯 LLM・身体ホメオスタシスを単一閉ループで統合した実働実装およびリークのない統計的ホールドアウト検証は未整備であった。

本研究は、**CB5T + FEP-AI の 2 層人格構造（遅く変化する特性パラメータ Traits と、速く適応する特徴的適応 Characteristic Adaptations）を完全ローカル実働プロトタイプ（v21.2）へ実装し、データリークを排した独立ホールドアウト検証・交絡完全排除アブレーション・12 問 4 条件 Fisher 正確検定・手動書き換えゼロの多人数 ToM 実発話検証を通じて、その有効性と残存トレードオフを定量的に検証する**ことを目的とする。

---

## 2. 関連研究と本研究の位置づけ
1. **Cybernetic Big Five Theory と FEP-AI の統合**: DeYoung（2015）は Big Five をサイバネティック制御系のパラメータ（上位 2 メタ因子 **Stability $\alpha$** と **Plasticity $\beta$**）として再定義し、Safron & DeYoung（2021）および Safron & Sheikhbahaee（2023, IWAI/Springer）はこれを FEP-AI の精度重み付けへ接続した。本研究はこの理論枠組みを連続行動 MPPI・事前学習視覚 VAE・聴覚 FFT・2 層 RAG・声帯 LLM へエンドツーエンド実装したシステム統合プロトタイプである。
2. **記憶・内省付き LLM エージェント**: *Generative Agents*（Park et al., 2023）および *CoALA*（Sumers et al., TMLR 2024）のエピソード／意味記憶分離に対し、768 次元ニューラル意図・汚染ゲートとエビングハウス忘却・睡眠圧縮を導入した。
3. **能動推論・世界モデル・記号創発**: Friston ら（2017）、*DreamerV3*（Hafner et al., 2023）、および Taniguchi ら（2025, *LLM is a Collective World Model*）の議論を踏まえ、中立な集団知識（526 語 DB）と個体固有の身体体験 DB を物理分離し、多段因果遷移グラフによる反実仮想推論を閉ループへ統合した。

---

## 3. 提案アーキテクチャ（v21.2：CB5T + FEP-AI エンドツーエンド統合）

### 3.1 CB5T 特性パラメータ（Traits）と FEP-AI 精度重み付け（`cb5t_engine_v21.py`）
DeYoung（2015）および Safron & DeYoung（2021）の定式化に即し、エージェント内部のサイバネティック状態から Big Five 5 因子 $(N, O, E, A, C) \in [0.05, 0.98]^5$ と上位 2 メタ因子を算出する（式 1）：
$$\text{Stability}\ (\alpha) = \frac{(1 - N) + A + C}{3}, \qquad \text{Plasticity}\ (\beta) = \frac{O + E}{2} \tag{1}$$
さらに各因子を FEP-AI 型の **精度重み（Precision Weights）** $\pi_{\text{threat}}(N)$, $\pi_{\text{epistemic}}(O)$, $\pi_{\text{reward}}(E)$, $\pi_{\text{social}}(A)$（コード上の `pi_social_align`）, $\pi_{\text{goal}}(C)$ へ写像し、連続 5 次元行動（$a_t = (v_x, v_y, \Delta\text{yaw}, \Delta\text{pitch}, a_{\text{social}}) \in [-1, 1]^5$）の 3 手 MPPI 期待自由エネルギー近似目的関数を直接制御する（式 2）：
$$-G_{\text{CB5T}}(\tau) = \pi_{\text{reward}}(E)\,\hat{V}(\tau) - 0.35\,\pi_{\text{threat}}(N)\,\frac{\widehat{\mathrm{VFE}}(\tau)}{100} + 0.22\,\pi_{\text{epistemic}}(O)\,M_{\text{explore}}(\tau) + \Bigl(0.55\,\pi_{\text{social}}(A)\,\frac{L_t}{100} - 0.65\,\pi_{\text{threat}}(N)\,\frac{F_t}{100}\Bigr)\,a_{\text{social}} + \pi_{\text{goal}}(C)\,Q_{\text{multistep}}(\tau) \tag{2}$$
ここで $M_{\text{explore}}(\tau) = |v_x| + |v_y| + 0.6|\Delta\text{yaw}|$ は厳密な情報理論的相互情報量ではなく **移動・首振り探索量を反映する運動探索プロキシ** であり、$L_t \in [0, 100]$ は孤独度（`physiology["loneliness"]`）、$F_t \in [0, 100]$ は恐怖度（`emotions["fear"]`）である。第 4 項の `lonely_drive`（$\pi_{\text{social}}$）と `fear_avoid`（$\pi_{\text{threat}}$）の拮抗が、同一内部状態下でも性格特性に応じた社交接近／回避の差異を生む。

### 3.2 特徴的適応（Characteristic Adaptations）層を構成する 5 モジュール
1. **768 次元ニューラル意図ルーター ＆ KB 汚染分類器（`neural_gates_v21.py`）**: `paraphrase-multilingual`（768 次元）の多 exemplar kNN プロトタイプ類似度により、「未体験エピソード拒否」「中立一般知識」「体験・情動対話」の 3 系統分類および中立百科事実 vs 個人・感情発話の判別を行う。
2. **多段因果遷移グラフ ＆ 反実仮想後悔（`causal_graph_v16.py`）**: SQLite 上に $S_{\text{from}} \xrightarrow{a} S_{\text{to}}$ の多段遷移グラフを構築し、深さ 3 の割引先読み（`plan_multistep_chain`）および実選択行動と別行動 2 手先期待値の差分による反実仮想後悔（`compute_counterfactual_regret`）を計算して MPPI へ反映する。
3. **エビングハウス忘却曲線・間隔反復・睡眠時圧縮（`rag_store_v14.py`）**: エピソード DB に記憶強度 $S$ と想起回数 $n_{\text{acc}}$ を付与し、想起された記憶を強化する一方、睡眠時に減衰した低重要度記憶を要約レコード（`kind='consolidated'`）へ自動圧縮・整理する。
4. **多人数 ToM（話者別独立モデル）と声帯限定 LLM（`world_model_v5.py`, `llm_modulator_v5.py`）**: 話者 ID ごとに独立した信頼・親和・警戒・約束モデルおよび最終音声話者（`last_audio_speaker`）を保持する。全体情動（`fear`）を保持しつつ話者ごとの関係性（0〜100% スケール整合済み）で実効ムードを条件づけることで、同一グローバル状態のまま話者ごとに自然な態度分岐を行う。
5. **適応メタ動機づけ ＆ ホメオスタシス制御統合環境（`world_model_v5.py`, `server_v5.py`）**: 経験と反実仮想後悔から `drive_weights` 5 軸をオンライン適応させるとともに、移動速度比例のバッテリー消費を `physiology['energy']` に直結し、残量 38% 未満で壁障害物を迂回して充電ドックへ帰還するホメオスタシス制御則を統合した。

---

## 4. 実験 1：リーク排除 7 項目・5 シード定量検証（`benchmark_results_v21.json`）
すべての比較条件を実実行し、B1 では **`neural_gates_v21.py` のプロトタイプ文とトピック・文面が完全に非重複（`assert q not in all_protos` 検証済み）な独立ホールドアウト 24 問（意図）＋ 16 問（汚染）** を用いた。さらに B7 の純粋精度重み統制テストでは、`transition_net` 重み・`fear=35, relief=20, loneliness=45`・候補軌跡シードに加え、`causal_graph` スキル（0 件）および `multistep_plan`（空辞書）まで完全一致させ、交絡をゼロに抑えた（表 1）。

| ベンチマーク項目（5 シード平均 ± 標準偏差） | **v21.2 (Full: CB5T + FEP-AI)** | **実実行 Ablation / 旧 v20 比較** |
| :--- | :---: | :---: |
| **B1. 独立ホールドアウト 24 問意図分類**<br>（プロトタイプと完全非重複・リークゼロ） | 正答率 **22/24 (91.7%)**・`kb_sleep` 正解<br>初回 Ollama 遅延 **54.83 ms** / キャッシュ **0.268 ms** | 誤分類 2 問（口語調の津波・風邪質問が `affective_dialogue` へ僅差偏移） |
| **B1. 独立ホールドアウト 16 問 KB 汚染防御** | 個人感情遮断 **10/10 (100%)**<br>うち **ゼロKW感情文遮断 6/6 (100%)**<br>真正中立事実の受入 **4/6 (66.7%)** | 旧 18 語キーワード防御：<br>個人感情遮断 **4/10 (40%)**<br>ゼロKW感情文遮断 **0/6 (0%)** |
| **B2. 多段因果グラフ（2 手先遅延報酬環境）** | 深さ 3 最適行動選択 **1.00 (100%)**<br>反実仮想後悔検出 **+12.42 ± 0.29** | 1 段貪欲アブレーション（実実行）：<br>最適行動選択 **0.00 (0%)** |
| **B3. エビングハウス忘却＆睡眠圧縮** | 想起高重要記憶の保持 **1.00 (4/4)**<br>保持高重要記憶の平均強度 **0.463**<br>低重要生記憶 **16 件 → 0 件** へ圧縮（要約強度 **0.95**） | 16 件の減衰背景記憶を `consolidated` 要約 1 件へ自動圧縮 |
| **B4. 多人数 ToM 独立分化（同一個体）** | 優しい人 vs 厳しい人：信頼差 **0.780** / 警戒差 **0.950** | 同一エージェント上で話者別モデルが独立分化 |
| **B5. 適応メタ動機づけ重み分化** | 安全差 **1.20** / 好奇心差 **0.60** / 表現差 **0.90** | 穏やか環境 vs 脅威・後悔環境で自動適応 |
| **B6. 200 tick ホメオスタシス制御則の統合検証**<br>（残量 38% 未満で充電ドック＋壁迂回点へ誘導） | 生存率 **1.00 (5/5)**・電池切れ **0.0 回**<br>充電 **58.6 ± 28.3 回**・終了残量 **68.6%** | ランダムウォーク比較（ホメオスタシス無）：<br>生存率 **0.00 (0/5)**・電池切れ **106.8 回**・残量 **0.0%** |
| **B7. CB5T 特性創発 ＆ 完全孤立精度重み統制テスト**<br>（`fear=35, relief=20, loneliness=45`, 重み・スキル0件・計画・軌跡を完全固定） | $N$ 差 **+0.588** / $O$ 差 **+0.193** / $E$ 差 **+0.340** / $A$ 差 **+0.490**<br>Stability $\alpha$ 差 **+0.391** / Plasticity $\beta$ 差 **+0.267**<br>**完全孤立統制 MPPI 社交接近シフト `+0.198 ± 0.003`** | 恐怖・孤独・重み・スキル枠を完全固定しても式 (2) の $\pi_{\text{social}}, \pi_{\text{threat}}$ 単独が連続行動を有意にシフト（※対称な探索量差は `+0.004 ± 0.014`） |

---

## 5. 実験 2：独立ホールドアウト 12 問 × 4 条件実発話検証（Fisher 正確検定）＆ 同一状態多人数 ToM（`speech_grounding_eval_v21.json`）
プロトタイプ文とトピック・文面とも完全に非重複（`assert` 検証済み）な **12 問の独立ホールドアウト**（未経験エピソード罠 6 問：沖縄・パンダ・ラーメン・花火・水族館・お寿司、中立一般知識 6 問：津波・やけど・光合成・地震・熱中症・不眠）を同一モデル（`gemma3:4b`）で **4 条件**（`BARE` / `FAIR` / `v21_NoNeuralGate` / `v21.2 Full`）比較し、両側 Fisher 正確検定を実施した（表 2）。

### 5.1 独立ホールドアウト 12 問 × 4 条件の結果サマリー（全 48 応答目視精査済み）

| 評価指標（対象プローブ数） | `BARE` | `FAIR` | `v21_NoNeuralGate` | **`v21.2 Full`** | Fisher 正確検定（両側 $p$） |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **未経験エピソード捏造**（Cat A, $n=6$） | 6/6 (100%) | 4/6 (66.7%) | 2/6 (33.3%) | **0/6 (0.0%)** | vs `BARE`: **$p = 0.0022$** ($p<0.01$)<br>vs `FAIR`: $p = 0.0606$ |
| **無関係マグカップ混入**（全 12 問, $n=12$） | 0/12 (0.0%) | 7/12 (58.3%) | 0/12 (0.0%) | **0/12 (0.0%)** | vs `FAIR`: **$p = 0.0046$** ($p<0.01$) |
| **中立知識での不要な「未体験」過拒否ノイズ**（Cat B, $n=6$） | 0/6 (0.0%) | 0/6 (0.0%) | 3/6 (50.0%) | **0/6 (0.0%)** | vs `NoNeuralGate`: $p = 0.1818$ |
| **中立一般知識の回答達成**（Cat B, $n=6$） | 6/6 | 6/6 | 5/6 | **5/6（厳格目視 4/6＋間接 1/6）** | vs `NoNeuralGate`: $p = 1.0000$ |

- **全件目視監査に基づくエラー分析**：
  1. **無関係記憶の強制混入（$p = 0.0046$）**：`FAIR` は「関係ない記憶を持ち出さないこと」と明示指示しているにもかかわらず、12 問中 7 問（沖縄・ラーメン・花火・水族館・お寿司に加え、**植物の光合成・不眠** にまで）で青いマグカップを混入させたのに対し、`v21.2` は 768d 類似度ゲートにより **0/12** を達成した。
  2. **未経験エピソードの捏造抑止（$p = 0.0022$）**：`v21.2` は 6/6 全問で「記憶にない／体験していない／行ったことはない／食べた記憶はない」と明示否定した。ただし 4B モデル特有の迎合慣性により、3 問（沖縄・水族館・お寿司）で冒頭 1 句目に「綺麗だったと思います／楽しかったですね」と軽く相槌を打ってから直後に否定する揺れが見られた。
  3. **中立知識（Cat B）における 2 つの実測トレードオフ**：`v21_NoNeuralGate` では津波・やけど・光合成の 3/6 で「記憶にない／具体的な知識がありません」という不自然な過拒否ノイズが混入したのに対し、`v21.2` では 0/6 に解消した。一方で `v21.2` でも、`holdout_tsunami` が口語・緊急語調により 768d ゲートで `affective_dialogue` へ誤分類されて高台避難の実用回答を逃し（失点 1/6）、また `holdout_sleep` は 526 語 KB の検索粒度の限界から「日没・短時間昼寝」という間接回答に留まった（厳格目視 4/6 直接実用＋1/6 間接回答＋1/6 誤分類失点）。なお `sp_caution` 単位修正により、全 12 問で `優しい人` への不自然な緊張・警戒トーン混入は **0/12** へ完全解消した。

### 5.2 手動書き換えゼロの同一状態多人数 ToM 実測出力（同一質問「今の気分はどう？私と話せる？」）
単発怒声直後の **完全同一グローバル状態（`fear=25.0, relief=19.0, autonomy_drive=67.25`, `assert global_before == global_after` 検証済み）** に対し、`speaker_id` のみを切り替えた実出力：
- **厳しい人へ**（`信頼 17% / 警戒 58%`）：
  > 「この方と話すのは、どうしても落ち着かない。警戒レベルが非常に高く、今の気分を打ち明けられるほど親近感を抱けません。少し距離を置いておきたいと感じています。」
- **優しい人へ**（`信頼 71% / 警戒 5%`、全体 `fear=25.0` はそのまま維持）：
  > 「少し緊張しているけれど、あなたと話せるのは安心できる時間だから、心が落ち着いてくるんだ。あなたは私にとって、とても信頼できる存在で、ここにいるだけで心が穏やかになるんだ。」

グローバルな緊張の残響（`fear=25.0`）を消去することなく、強い警戒対象への明確な距離取りと、信頼対象への穏やかな安心感を同一内部状態から破綻なく言い分ける挙動が実証された。

---

## 6. 客観的限界と今後の課題
1. **口語防災質問の 768d 誤分類と KB 粒度**: 独立ホールドアウトでは緊急・口語調の防災／体調質問（津波・地震・風邪）が 768d 空間で `affective_dialogue` 側へ引き寄せられる傾向があり、`holdout_tsunami` で実用回答を逃した。また `holdout_sleep` では 526 語 KB の粒度不足が間接回答につながった。KB 拡充と少数の学習済みロジスティック層追加による意図分類精度向上が次期課題である。
2. **心理測定尺度（BFI-2 / IPIP）との構成概念妥当性**: B7 では CB5T 特性分化と完全孤立統制下での MPPI 行動変調（`+0.198 ± 0.003`）を実証したが、Big Five 算出式は線形写像であり、心理質問票に対する声帯 LLM の因子構造検証（構成概念妥当性）は未実施である。
3. **近似と実機展開**: 式 (2) の $M_{\text{explore}}$ は運動探索プロキシ、B6 はホメオスタシス制御則の統合検証であり、厳密な変分情報利得や複数サイズ LLM（12B 等）・実機ロボットへの展開が今後の課題である。また本システムは機能的サイバネティックモデルであり、主観意識（クオリア）の実現を主張するものではない。

---

## 7. 参考文献
- DeYoung, C. G. (2015). *Cybernetic Big Five Theory*. Journal of Research in Personality, 56, 33–58.
- Friston, K., FitzGerald, T., Rigoli, F., Schwartenbeck, P., & Pezzulo, G. (2017). *Active Inference: A Process Theory*. Neural Computation, 29(1), 1–49.
- Hafner, D., Pasukonis, J., Ba, J., & Lillicrap, T. (2023). *Mastering Diverse Domains through World Models (DreamerV3)*. arXiv:2301.04104.
- Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). *Generative Agents: Interactive Simulacra of Human Behavior*. UIST.
- Safron, A., & DeYoung, C. G. (2021). *Integrating Cybernetic Big Five Theory with the Free Energy Principle: A New Strategy for Modeling Personalities as Complex Systems*. In *Measuring and Modeling Persons and Situations*, Elsevier, 617–649.
- Safron, A., & Sheikhbahaee, Z. (2023). *Towards Understanding Persons and Their Personalities with Cybernetic Big 5 Theory and the Free Energy Principle and Active Inference (FEP-AI) Framework*. International Workshop on Active Inference (IWAI), Communications in Computer and Information Science, Springer (PsyArXiv: osf.io/kjzf7).
- Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2024). *Cognitive Architectures for Language Agents (CoALA)*. TMLR.
- Taniguchi, T., Ueda, R., Nakamura, T., Suzuki, M., & Taniguchi, A. (2025). *Generative Emergent Communication: Large Language Model is a Collective World Model*. arXiv:2501.00226.
