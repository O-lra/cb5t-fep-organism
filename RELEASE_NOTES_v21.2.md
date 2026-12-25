# Release v21.2: CB5T + FEP-AI Cognitive Organism (Local End-to-End Reference)

## Overview
First public release of the **CB5T + FEP-AI Cognitive Organism (`v21.2`)** — an end-to-end local artificial personality / cognitive organism prototype implementing **Cybernetic Big Five Theory × Free Energy Principle & Active Inference** on a single consumer PC (zero paid APIs, 3 Python dependencies: `numpy`, `torch`, `torchvision`, plus local Ollama).

## Highlights
- **LLM Demoted to Grounded Vocal Tract**: Local `gemma3:4b` is restricted to verbalizing internal state; perception (`MobileNetV3-Small` + `128×128` VAE), continuous 5D MPPI planning, multi-step causal graph, and dual-layer memory run independently in PyTorch/SQLite.
- **CB5T + FEP-AI Precision Weighting**: Big Five $(N,O,E,A,C)$ and Stability $\alpha$ / Plasticity $\beta$ directly modulate MPPI precision weights ($\pi_{\text{threat}}, \pi_{\text{epistemic}}, \pi_{\text{reward}}, \pi_{\text{social}}, \pi_{\text{goal}}$). Strictly isolated 5-seed ablation (identical `fear/relief/loneliness`, identical weights, 0 skills): social-approach shift **`+0.198 ± 0.003`**.
- **Leak-Free Disjoint Holdout Evaluation (`benchmark_results_v21.json` & `speech_grounding_eval_v21.json`)**:
  - 24-query holdout 768d neural intent router: **22/24 (91.7%)** (cold 54.83 ms / cached 0.268 ms).
  - 16-query holdout KB contamination guard: zero-keyword personal emotional writes blocked **6/6 (100%)** vs old 18-keyword filter **0/6 (0%)**.
  - 12-probe × 4-condition live `gemma3:4b` grounding eval: unexperienced episodic fabrication **0/6 vs `BARE` 6/6** (Fisher two-sided **$p = 0.0022$**); unrelated blue-mug intrusion **0/12 vs `FAIR` 7/12** (**$p = 0.0046$**).
  - Zero-override Same-State Multi-Speaker ToM (`fear=25.0` held strictly identical across speakers).
- **Embodiment-Agnostic Shared Interface (`/api/v1/*`, CORS enabled)**:
  - Compact ~1.38 KB `/api/v1/state`, `/api/v1/touch`, `/api/v1/audio_tone`, `/api/v1/chat`, `/api/v1/speaker`, `/api/v1/sleep`.
  - Ships with both a thin **Companion Pet Game Client** (`http://127.0.0.1:8785/pet`) and a stdlib-only **Companion Pet Robot Bridge** (`clients/robot_bridge_sample.py`).

## Quickstart
```powershell
.\start_v21.ps1
# Research Monitor UI: http://127.0.0.1:8785/
# Companion Pet UI:    http://127.0.0.1:8785/pet
```
