# Release v24.1: Meu v24.1 — Spot Quadruped Spatial-VFE Grounding & Online Stride Adaptation

**Author:** `O-lra` ｜ **System:** `Meu v24.1`

## What's New in Meu v24.1
Extends `Meu v23.0` with a **motor-agnostic Spot-style quadruped simulator (`/spot`)** and **Spatial Prediction-Error Grounding (`spot_quadruped_sim_v24.py`)**:

- **Zero Servo RPMs in Cognitive Core**: All 12-DOF trotting gait kinematics, body suspension, and rigid-body collisions are hidden inside the peripheral quadruped driver (`SpotQuadrupedPeripheralV24`). The cognitive core emits only spatial displacement/posture intent and receives ONLY spatial sensor discrepancy ($\varepsilon_{\text{space}} = p_{t+1} - \hat{p}_{t+1}$).
- **Cheat-Free Tangent Sliding & Online Stride Adaptation**: Removed wall-peeking waypoints from `charger_direction()`, added tangent wall-sliding purely from the learned 16×16 Spatial-VFE obstacle map, and separated solid obstacle contact from continuous slippery terrain drag via online FEP stride-gain adaptation (`stride_gain_est`).
- **Interactive 3D Isometric Spot Viewer (`/spot`, port `8788`)** with proper Painter's Algorithm Z-sorting, Dark Mode (camera OFF), External Push shock test, 28% Bond-Override test, and external physical robot endpoint `POST /api/v1/spatial_error`.

## 5-Seed Quantitative Results (`benchmark_results_v24.json`)
- **Q1. Blind Dark-Mode Spatial Grounding (Camera OFF)**: 2nd-half collisions **`9.0 ± 12.8` vs `33.4 ± 0.49` ablation** (**73.1% reduction**), discovered **`21.2` cells** with **`99.1% ± 1.8%` map precision**.
- **Q2. Motor-Agnostic Online Stride Adaptation (`drag=0.35`, zero core changes)**: Spatial VFE **`0.064 m → 0.001 m`** (**97.7% reduction**), learned gain **`0.653`** (target `0.650`), **0.0 phantom walls** on slippery open floor.
- **Q3. External Push → Cortical Reverberation & Protective Crouch**: `spatial_vfe = 0.610 m` → crouch **`0.634`**, v23 L5/6 reverberation **`10.0 ticks`**.
- **Q4. 200-Tick 3D Quadruped Survival + 28% Crisis Override (Zero Wall Cheats)**: **100% survival (0 battery deaths)**, `19.2 ± 3.9` bond-override ticks, `39.2` recharges.
