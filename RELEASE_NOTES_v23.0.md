# Release v23.0: 3-Layer Local Cortical Microcircuit FEP Core & 3-Version Head-to-Head Comparison

## What's New in v23.0
Keeps **ALL outer modules 100% identical** (2-layer SQLite 768d RAG, Neural Gates, Multi-Speaker ToM, Vocal-Tract LLM, `/api/v1/*`, `/pet`, `robot_bridge_sample.py`) and swaps **only the FEP core** to a **96-variable 3-Layer Canonical Cortical Microcircuit (`cortical_microcircuit_v23.py`)**:

- **3-Layer Local Cortical Column (Bastos et al., 2012 / Friston)**: Layer 4 input (24u) → Layer 2/3 superficial prediction errors (24u) → Layer 5/6 deep recurrent belief population (24u) + GABAergic inhibitory interneurons (24u), running at **`0.400 ms / step`** on CPU.
- **Functional Partial Persona Copy PoC (`fit_persona_profile`)**: Assimilates target behavioral signatures (reverberation half-life, exploration amplitude, bond bias) into local cortical biophysical parameters (`tau_mu`, `ei_ratio`, `rec_gain`, `prior_explore_gain`, `prior_bond_gain`) with **87.1%–93.0% MSE reduction**.

## 5-Seed 3-Version Comparison (`comparison_v21_v22_v23.json`)
| Metric (5 seeds) | `v21.2` | `v22.0` | **`v23.0`** |
| :--- | :---: | :---: | :---: |
| Low-battery (28%) trusted crisis stay rate | 0% | **100%** | **100%** |
| Harsh speaker same-words override rate | 0% | **0%** | **0%** |
| 200-tick survival / battery deaths | 100% / 0.0 | **100% / 0.0** | **100% / 0.0** |
| Motor trajectory jerk (lower = smoother) | 0.227 (linear rule) | 0.338 | **0.299** (-11.5% vs v22) |
| Post-shock cortical reverberation tail | 0.0 ticks | 0.0 ticks | **10.0 ticks** (residual `0.166`) |
| Cortical core CPU latency | — | — | **`0.400 ms/step`** |

Also includes [LAUNCH_KIT.md](./LAUNCH_KIT.md) (Zenn / X / Reddit templates & 30s demo script).
