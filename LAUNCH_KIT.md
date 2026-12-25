# Meu 公開・告知キット（Zenn / X / Reddit / 30秒デモ撮影台本）

- システム名：**Meu**（`Meu v21.2` / `Meu v22.0` / `Meu v23.0`）
- 制作者：**O-l**
- 対象リポジトリ：**https://github.com/O-lra/cb5t-fep-organism**

---

## 1. X（旧 Twitter）告知テンプレート

### パターン A：メイン告知（1 ツイート目＋リプツリー）
**【1 ツイート目】**
> LLM を「脳」から「声帯」へ降格させ、**Cybernetic Big Five × 自由エネルギー原理（CB5T + FEP-AI）** で動く完全ローカル人工生命 **「Meu」**（API 課金ゼロ・個人 PC 1 台）を GitHub で公開しました。
>
> ・未経験の思い出を捏造しない（0/6 vs 素のLLM 6/6, p=0.0022）
> ・無関係な記憶の混入ゼロ（0/12 vs 制約LLM 7/12, p=0.0046）
> ・低電池でも信頼相手の危機には葛藤して踏みとどまる（v22）
> ・96変数 3層局所皮質コア差し替え（0.40ms/step, v23）
> ・ゲーム(`/pet`)＆卓上ペットロボット共通 `/api/v1/*` API 搭載
>
> 🔗 GitHub: https://github.com/O-lra/cb5t-fep-organism
> #AI #ローカルLLM #人工生命 #自由エネルギー原理 #個人開発

**【2 ツイート目（リプライ）】**
> 面白いのは「同じ外側（2層RAG・多人数ToM・声帯LLM）」のまま、頭脳コアだけを 3 段階で差し替えて比較できる点です：
>
> ・`v21.2`：単層（38%未満で機械帰還）
> ・`v22.0`：2層メタ精度調停（ルールと絆の葛藤→踏みとどまり）
> ・`v23.0`：3層局所皮質マイクロサーキット（ショック後10tickの連続残響＋行動ログ同化で MSE 93% 削減）
>
> 依存ライブラリは `numpy` / `torch` / `torchvision` ＋ Ollama のみ。ゲームやｽﾀｯｸﾁｬﾝ等の卓上ロボットの頭脳としてもそのまま繋げます。

### パターン B：30 秒デモ動画付きショート投稿
> 個人 PC 1 台・完全オフラインで動く人工生命の頭脳（CB5T + FEP-AI）を公開しました🐾
>
> ・「優しい人」と「厳しい人」を同一内部状態のまま言い分け
> ・低電池でも信頼相手が辛いときは充電を我慢して踏みとどまる
> ・頭をなでると耳が立ってしっぽを振る（ゲーム / ロボット共通 API）
>
> コード・検証ログ一式（MIT）：
> https://github.com/O-lra/cb5t-fep-organism

---

## 2. Zenn / Qiita 記事投稿用メタ情報
- **記事本文**：[TECH_ARTICLE_v21.md](./TECH_ARTICLE_v21.md)（冒頭または末尾に以下 2 行を添えてそのまま公開）
  - **タイトル案**：`LLMを「脳」から「声帯」へ降格させた完全ローカル人工生命「Meu」（CB5T × 自由エネルギー原理）を個人PC1台で実装・公開した話`
  - **トピックタグ**：`AI`, `LLM`, `Python`, `PyTorch`, `Ollama`
  - **記事末尾の追記リンク**：
    > ソースコード・5シード検証ログ・ゲーム(`/pet`)＆ロボット共通 API は GitHub で MIT ライセンス公開しています（`v21.2` / `v22.0` / `v23.0`）：
    > https://github.com/O-lra/cb5t-fep-organism

---

## 3. Reddit (`r/LocalLLaMA`) 英語投稿テンプレート
- **Title**：
  `[Open Source] Meu: Demoting local Gemma-3 4B from "brain" to "vocal tract" — End-to-end CB5T + Free Energy Principle cognitive organism (v21.2 -> v22 -> v23) on CPU`
- **Body**：
  > Hi r/LocalLLaMA!
  > I just open-sourced **CB5T + FEP-AI Cognitive Organism** (`MIT License`), a 100% local prototype (zero paid APIs, `gemma3:4b` + `paraphrase-multilingual` via Ollama, only `numpy`/`torch`/`torchvision` dependencies).
  >
  > **Core idea:** Instead of prompting an LLM to roleplay a personality, a PyTorch/SQLite cognitive core handles perception (`MobileNetV3-Small` + `128x128` VAE), Big Five precision-weighted continuous 5D MPPI planning, multi-step causal regret, dual-layer 768d RAG (neutral KB vs episodic DB with Ebbinghaus forgetting), and multi-speaker Theory of Mind — leaving the 4B LLM strictly as a grounded vocal tract.
  >
  > **Leak-free evaluation highlights (`gemma3:4b`):**
  > - Disjoint 12-probe 4-condition holdout: unexperienced fabrication **0/6 vs 6/6 bare** (Fisher *p* = 0.0022); unrelated memory intrusion **0/12 vs 7/12 rule-prompted** (*p* = 0.0046).
  > - `v22.0`: Replaces hard-coded low-battery return with 2-layer meta-precision competition (overrides low battery to stay with a trusted speaker in distress, yields to survival before death -> 100% survival, 0 deaths).
  > - `v23.0`: Swaps only the FEP core to a 96-variable 3-layer Canonical Cortical Microcircuit (**0.40 ms/step on CPU**), producing continuous post-shock reverberation and smoother trajectories while keeping the exact same outer RAG/ToM/LLM shell.
  > - Ships with a shared `/api/v1/*` interface + thin Companion Pet UI (`/pet`) and Robot Hardware Bridge (`clients/robot_bridge_sample.py`).
  >
  > Repo & reproducible benchmarks: https://github.com/O-lra/cb5t-fep-organism

---

## 4. 30 秒デモ動画の撮影台本（Windows: `Win + Alt + R` で即録画）
1. **0:00〜0:08**：`http://127.0.0.1:8787/pet` を表示 → 頭をクリックして「なでる」→ 耳・しっぽ・`「わぁ…優しく撫でてくれてありがとう」` 反応を見せる。
2. **0:08〜0:18**：話者を `優しい人` ↔ `厳しい人` に切り替えて、信頼・警戒バーと表情が即座に変わる様子を見せる。
3. **0:18〜0:30**：右上の `🔬 研究モニター UI へ切替`（`http://127.0.0.1:8787/`）をクリック → Big Five（$N,O,E,A,C$）・精度重み $\pi$・`v22 階層メタ調停`・`v23 局所皮質コア（CortFE / L5/6残響 / E/I）`・64×64 VAE 再構成がリアルタイム稼働している全体像を見せて終了！
