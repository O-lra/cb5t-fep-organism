# Release v22.0: 2-Layer Hierarchical Meta-Precision & Rule-vs-Bond Conflict

## What's New in v22.0
Builds directly on `v21.2` by adding a **2-layer hierarchical meta-precision engine (`hierarchical_meta_v22.py`)** and removing the hard-coded `if battery < 38:` return rule:

- **Two-Timescale Separation (Temperament vs Mood)**: Separates slow temperament (`devotion`, `stability_ema`, `plasticity_ema`, $\tau_{\text{slow}} = 0.04$) from fast somatic/mood states (`battery`, `fear`, `urgency`). Under a single acute threat shock, fast fear jumps `+0.650` while slow `devotion` shifts only `0.004`.
- **Rule-vs-Bond Precision Competition inside Continuous 5D MPPI**: Lower-layer homeostatic survival pull ($F_{\text{charge}} = \pi_{\text{homeo}} U_{\text{homeo}}(b)$) competes directly with upper-layer relational bond pull ($F_{\text{stay}} = \pi_{\text{bond}} U_{\text{bond}}(\text{trust}, \text{caution}, \text{urgency}, \text{promises})$).
- **Grounded Conflict Vocalization**: The vocal-tract LLM (`gemma3:4b`) reflects emergent hierarchical conflict (`override_stay_for_bond` vs `yield_to_survival_charge`).

## 5-Seed Quantitative Comparison (`benchmark_results_v22.json`)
- **Low Battery (28%) + Trusted Friend in Distress**: `v22` stays **100%** (`hier_conflict = 36.5%`, MPPI shift **`+1.200 ± 0.022`**) vs `v21.2` **0%**.
- **Selectivity Controls**: Identical distress words from a harsh speaker → **0%** override; casual chat from trusted friend → **0%** override.
- **200-Tick Pure MPPI Survival (zero 38% `if`-rule)**: **100% survival (0 battery deaths)** across 5 seeds with `10.0` bond-override ticks and `14.6` survival-yield ticks.
