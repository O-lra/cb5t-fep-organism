# 4複合人工人格 v21.2（CB5T + FEP-AI 統合実装）

> GitHub 公開用の全体ガイド・再現手順・製品化ロードマップは [README.md](./README.md) を参照してください。

## 含まれる主要ファイル
- `server_v5.py` / `web_ui_v5.html`: ポート `8785` の HTTP API ＆ リアルタイム可視化 UI（話者即時切替 `/api/select_speaker` 対応）
- `cb5t_engine_v21.py`: Big Five $(N,O,E,A,C)$・Stability $\alpha$ / Plasticity $\beta$・FEP-AI 精度重み $\pi$ エンジン
- `neural_gates_v21.py`: 768 次元ニューラル意図ルーター ＆ 中立 KB 汚染分類器（リークゼロ設計）
- `world_model_v5.py`: `MobileNetV3-Small` + `128×128` VAE、連続 5 次元 MPPI、多人数 ToM、適応メタ動機づけ、仮想身体バッテリー
- `causal_graph_v16.py`: SQLite 多段因果遷移グラフ（深さ 3 先読み＋反実仮想後悔）
- `rag_store_v14.py`: 2 層物理分離 SQLite RAG（エビングハウス忘却曲線＋睡眠圧縮）
- `llm_modulator_v5.py`: 声帯限定ローカル LLM（`gemma3:4b`）変調器
- `run_benchmark_v21.py` / `benchmark_results_v21.json`: 7 項目・5 シード定量アブレーション（完全孤立精度重み統制 MPPI 社交シフト `+0.198 ± 0.003`）
- `run_speech_grounding_eval_v21.py` / `speech_grounding_eval_v21.json`: 12 問 × 4 条件独立ホールドアウト実発話検証（Fisher 正確検定・手動書き換えゼロ同一状態多人数 ToM）
- `PAPER_v21.md` / `TECH_ARTICLE_v21.md`: 論文原稿および技術解説記事

## クイック起動
```powershell
.\start_v21.ps1
# または
$env:OLLAMA_MODEL = "gemma3:4b"
python server_v5.py
# -> http://127.0.0.1:8785/
```
