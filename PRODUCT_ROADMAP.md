# 製品化・公開ロードマップ：ゲーム化 ＆ コンパニオン／ケア・ペットロボット化（v21.2 基盤）

`v21.2` のコア（`server_v5.py`）はすでに HTTP JSON API として独立しているため、**同じ「人工生命の脳（CB5T + FEP-AI）」をそのまま使い回し**、フロントエンド／身体だけを差し替える 2 段階展開が最もリスクが低く高リターンです。

---

## 実装済みの分離共通化レイヤー（`organism_bridge_v21.py` ＆ `clients/`）

`v21.2` では頭脳コアと身体側をすでに分離共通化済みです（CORS 対応・軽量 JSON 約 1.5 KB）：

| エンドポイント | 用途 | 接続済みクライアント / 接続例 |
| :--- | :--- | :--- |
| `GET /api/v1/state` | 身体非依存の軽量状態 JSON（`expression`, `motor`, `personality`, `social`, `speech`, `creation`） | [clients/pet_game_ui.html](./clients/pet_game_ui.html)（`http://127.0.0.1:8785/pet`）＆ [clients/robot_bridge_sample.py](./clients/robot_bridge_sample.py) |
| `POST /api/v1/touch` | 触覚入力（`zone`: `"head"` / `"back"` / `"poke_hard"`, `intensity`, `speaker_id`） | ゲームのアバターなでなで / ロボット静電容量タッチセンサ |
| `POST /api/v1/audio_tone` | 声のトーン入力（`volume`, `pitch`, `roughness`, `speaker_id`） | ゲームマイク / ロボット搭載マイク FFT |
| `POST /api/v1/chat` | 話者 ID 付き接地対話（`message`, `speaker_id`） | ゲームチャット / ロボット STT → 声帯 LLM → TTS |
| `POST /api/v1/speaker` | 話者モデル即時切替（`speaker_id`） | 顔認識・声紋・UI ドロップダウン切替 |
| `POST /api/v1/sleep` | 睡眠・記憶圧縮・充電回復 | 夜間充電ドック帰還 / ゲーム就寝ボタン |

---

## Phase 1（推奨・最速 2〜4 週間）：インディー人工生命・育成ゲーム化

### コンセプト例
- **「嘘をつかない・育て方で本当に性格と行動が変わる卓上人工生命（たまごっち × CB5T + FEP-AI）」**
- 公開先：**GitHub + Zenn/Qiita + itch.io / Booth（無料デモ） → Steam（有料版）**

### 最小構成（既存 `server_v5.py` を裏で起動）
1. **クライアント**: Godot 4 または Unity（Live2D / VRM アバター、あるいは 2D ドット絵ペット）
2. **表現マッピング**:
   - `emotions`（恐怖・安堵・葛藤）＆ `cb5t`（安定性 $\alpha$ / 可塑性 $\beta$） → 表情ブレンドシェイプ・耳／しっぽの揺れ・声色
   - `head_pose (yaw, pitch)` → 視線追従・首かしげ
   - `battery` / `sleepiness` → あくび・居眠り・充電エリアへよちよち移動
   - `creation_svg` / `creation_melody` → ペットが「今日描いた絵・作曲したメロディ」を部屋に飾る要素
3. **CPU 遅延対策（ゲーム UX の要）**:
   - LLM 発話生成中（GPU なら 1〜3 秒、CPU なら 20〜40 秒）に無言停止させず、**生成開始と同時に「うーん…と考え込むモーション＋鳴き声（SE）＋表情変化」** を再生。
   - 軽量モデル切替（`gemma3:1b` / `qwen2.5:3b`）をオプションで選択可能にする。

---

## Phase 2（1〜3 ヶ月）：オープンソース卓上コンパニオン・ペットロボット化

### コンセプト例
- **「完全オフラインでプライバシーを守り、家族一人ひとりを覚えて寄り添う卓上ペットロボット」**
- 公開先：**GitHub + Maker Faire / 学会デモ / Makuake・Kickstarter**

### 最小ハードウェア構成（試作予算 約 2.5〜5 万円）
- **計算機（頭脳）**:
  - 快適構成：**Jetson Orin Nano Super（8GB, 約 4 万円）** → `gemma3:4b` が GPU で 2〜4 秒応答、カメラ VLM も実用速度。
  - 省コスト構成：**Raspberry Pi 5（8GB）** + 軽量モデル（`gemma3:1b` 等）、または母艦 PC の `server_v5.py` へ Wi-Fi 接続するシンクライアント構成（ESP32-S3 + サーボなら本体 5,000 円以下！）。
- **身体（アクチュエータ＆センサ）**:
  - 2 軸パン・チルトサーボ（SG90 / STS3215）← `head_pose.yaw / pitch` をそのまま出力
  - USB カメラまたは Pi Camera ← `/api/camera_frame` へ 2 fps 送信
  - USB マイク＆小型スピーカー ← Web Audio / Python FFT で声のトーン検出＋音声認識（Whisper.cpp）＋音声合成（VOICEVOX / Piper）
  - 小型 OLED / IPS ディスプレイ（目の表情・まばたき・電池残量表示）
  - 接触・なでなでセンサ（静電容量タッチ）← 撫でられたら `relief` 上昇・`update_speaker_tom` へ好意入力

### ケア・見守り用途で必ず守るべき法規制・安全ライン
- **「医療機器・認知症診断・治療」は絶対に謳わない**（薬機法の対象になるため）。
- **「日常の癒し・会話相手・生活リズムの寄り添い（ウェルビーイング／コンパニオン）」** として位置づける。
- 電源・発熱対策（モバイルバッテリーではなく安全認証済み USB-C PD 給電＋サーボ過負荷保護）と、**完全オフライン動作（会話音声・顔映像を外部クラウドへ一切送らない）** を最大の強みとして明記する。
