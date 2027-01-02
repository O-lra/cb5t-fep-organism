# -*- coding: utf-8 -*-
"""
Model C2-Deka4-Gengo-v39 (C2デカ4言語・発達39・完全複合統合体：身体＋原始的6中枢＋2MP視覚・音＋RustSGF二層DB＋物理・心の理論＋自伝的好み＋睡眠＋VLM/LLMブレーキ)
===============================================================================================================================================================================
Grand Unified Composite Organism integrating ALL verified layers into ONE coherent end-to-end
pipeline (ZERO backprop, ZERO external LLM, ZERO GPU):

  Layer 1 — Virtual Body + 6 Primitive Brain Nuclei (v38):
            Hypothalamus, Brainstem(PAG/RAS), Amygdala(1-shot fear), Insula(Proto-Self),
            Basal Ganglia, Cerebellum -> 150-step survival feeding lived bodily outcomes into
            Autobiographical Preference Memory (v36).
  Layer 2 — Subcortical Ultra-Fast Reflexes (v36):
            Superior Colliculus Saccade+IOR, Lee Tau TTC Emergency Avoidance, Cerebellar 0.5s Steering.
  Layer 3 — Two-Stage 2MP Visual Watcher + VLM/OCR Escalation + RustSGF Two-Tier DB (v29/v35):
            70%+ frames handled locally on CPU; uncertain/OCR frames escalate to VLM -> DRT update,
            with strict Tier-1 / Tier-2 quarantine isolation (0% rumor leakage).
  Layer 4 — Higher Cognition (v34):
            3-Domain Mental Physics ODE + Failure-Driven Goal Replanning + Active Epistemic Curiosity
            + Theory of Mind (Sally-Anne False-Belief) + Creative Metaphor (v32).
  Layer 5 — Core-Led Conversational Initiative + Anti-Preachy/Reality/Tier-2 LLM Brake (v35):
            Core Brain (Insula Proto-Self + Autobiographical Preferences + DRT + ToM) commands
            LLM strictly as a surface translator and intercepts hallucinations/preachy AI tone.
  Layer 6 — Offline Sleep Consolidation + Persistent Brain Save/Reload (v34)
            + 128D Multi-Timescale Small-World Causal Integration Measurement (Phi_AR, SCC, PR).
"""

import os
import json
import time
import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v32_creative_metaphor_chat import CreativeMetaphorChatOrganism
from pure_bio_copy_v23_3l_c2_deka4_gengo_v34_unified_growing_organism import (
    MultiDomainPhysicsSimulator,
    UnifiedGrowingOrganism,
)
from pure_bio_copy_v23_3l_c2_deka4_gengo_v35_vlm_llm_prosthesis import (
    OfflineSimulatedVLM,
    OfflineHallucinatingThenCompliantLLM,
    HybridProsthesisOrganism,
)
from pure_bio_copy_v23_3l_c2_deka4_gengo_v36_reflex_saccade_prefs import (
    SuperiorColliculusGaze,
    LoomingTauAvoidanceReflex,
    CerebellarPredictiveAvoider,
    AutobiographicalPreferenceOrganism,
)
from pure_bio_copy_v23_3l_c2_deka4_gengo_v37_causal_integration_metrics import (
    compute_phi_ar_mip,
    compute_causal_scc_and_feedback,
    compute_participation_ratio,
)
from pure_bio_copy_v23_3l_c2_deka4_gengo_v38_embodied_primitive_brain import PrimitiveBrainOrganism


class GrandUnifiedEmbodiedOrganism:
    """Single composite organism uniting Body + Primitive Brain + Reflexes + Vision/VLM + Cognition + LLM Brake."""

    def __init__(self, state_path: str):
        self.embodied = PrimitiveBrainOrganism()
        self.gaze = SuperiorColliculusGaze(24, 32)
        self.tau_reflex = LoomingTauAvoidanceReflex(ttc_threshold_s=0.50)
        self.cereb_avoid = CerebellarPredictiveAvoider()
        self.autobiography = AutobiographicalPreferenceOrganism("統合個体v39")
        self.cognitive = UnifiedGrowingOrganism(state_path)
        self.prosthesis = HybridProsthesisOrganism(
            vlm=OfflineSimulatedVLM(),
            llm=OfflineHallucinatingThenCompliantLLM(mode="preachy_ai_tone"),
        )
        self.state_path = state_path

    def run_full_lifecycle(self) -> dict:
        t0 = time.perf_counter()

        # ------------------------------------------------------------------
        # STAGE 1: Embodied Survival (150 steps) -> Feeds Autobiographical Likes/Dislikes!
        # ------------------------------------------------------------------
        env = {
            "food_pos": np.array([-2.2, 1.8], dtype=np.float64),
            "hazard_pos": np.array([1.8, 1.2], dtype=np.float64),
            "looming_active": False,
        }
        alive = True
        last_valence = 0.0
        for t in range(150):
            env["looming_active"] = (100 <= t <= 105)
            st = self.embodied.step(t, env)
            last_valence = st["proto_self_valence"]
            if not st["alive"]:
                alive = False
                break

        # Body's lived survival outcomes directly shape autobiographical preferences!
        if self.embodied.amygdala_learned_step is not None:
            self.autobiography.live_episode(
                1, "実験室", "熱い危険源",
                f"step {self.embodied.amygdala_learned_step}で熱源に触れて火傷し扁桃体が1回学習した",
                delta_stability=-0.95,
            )
        self.autobiography.live_episode(
            1, "実験室", "補給ステーション",
            "エネルギー低下時に補給して内部状態が安定した",
            delta_stability=+0.85,
        )
        self.autobiography.live_episode(
            1, "台所", "陶器マグ",
            "落として割れて破片処理で高負荷になった",
            delta_stability=-0.90,
        )
        self.autobiography.live_episode(
            1, "台所", "金属カップ",
            "落としても割れず熱いコーヒーを安全に運べた",
            delta_stability=+0.85,
        )

        # ------------------------------------------------------------------
        # STAGE 2: Subcortical Ultra-Fast Reflexes (< 1 ms, independent of VLM/LLM!)
        # ------------------------------------------------------------------
        looming_res = self.tau_reflex.evaluate(r_prev=0.18, r_curr=0.23, obj_x_norm=-0.3, dt=0.05)
        cereb_res = self.cereb_avoid.predict_and_steer([0.0, 0.0], [0.0, 1.4], [0.6, 0.7], [-1.2, 0.0])

        # ------------------------------------------------------------------
        # STAGE 3: Two-Stage 2MP Visual Watcher + VLM/OCR Escalation -> DRT Update
        # ------------------------------------------------------------------
        for i in range(7):
            self.prosthesis.process_video_stream_frame(frame_diff=0.01 if i < 5 else 0.12, local_vfe=0.20, needs_ocr=False)
        for _ in range(2):
            self.prosthesis.process_video_stream_frame(frame_diff=0.35, local_vfe=0.80, needs_ocr=False,
                                                       vlm_hint={"state": "陶器マグは破損・金属カップは無傷"})
        self.prosthesis.process_video_stream_frame(frame_diff=0.10, local_vfe=0.25, needs_ocr=True,
                                                   vlm_hint={"ocr_text": "注意：90℃高温・陶器ひび割れあり", "state": "ひび割れ"})
        vlm_saved_pct = round(100.0 * self.prosthesis.local_cpu_handled / self.prosthesis.total_frames_seen, 1)

        # ------------------------------------------------------------------
        # STAGE 4: Higher Cognition (Mental Physics + Replanning + Active Curiosity + ToM)
        # ------------------------------------------------------------------
        goal_res = self.cognitive.execute_goal_with_replanning_and_tom()
        # Learn 1 new concept & invent fresh metaphor (0% corpus copy)
        self.cognitive.experience_day_dialogue_teaching({
            "concept_name": "音楽", "domain": "art",
            "sensory_adjs": ["心地よい", "鮮やかな"], "actions": ["心を揺らす", "空気を変える"],
            "relations": ["flow", "soothe", "warm"], "chat_neighbors": ["ライブ", "思い出"], "affect": 0.85,
        })
        fresh_metaphor = self.cognitive.chat_org.invent_novel_metaphor("音楽", tone="casual")

        # ------------------------------------------------------------------
        # STAGE 5: Core-Led Utterance Directive -> LLM Surface Prosthesis + Brake
        # ------------------------------------------------------------------
        mug_pref = self.autobiography.explain_preference_from_life("陶器マグ")
        core_directive = {
            "speaker_initiative": "CORE_BRAIN_100PCT",
            "insula_proto_self_valence": last_valence,
            "autobiographical_pref": f"陶器マグ({mug_pref['preference_score']:+.2f}:{mug_pref['stance']})",
            "drt_verified_fact": f"ceramic_mug={self.prosthesis.drt_state['ceramic_mug']['state']}",
            "tone": "くだけた普段の話し方",
            "max_sentences": 2,
            "forbid_preachy_ai_tone": True,
        }
        speech_res = self.prosthesis.speak_with_reality_brake(
            "コーヒーどれで飲もうか？", target_agent="佐藤", core_directive=core_directive
        )

        # ------------------------------------------------------------------
        # STAGE 6: Offline Sleep Consolidation + Persistent Brain Save/Reload
        # ------------------------------------------------------------------
        self.cognitive.day = 1
        self.cognitive.tier2_episodic_buffer.append({"type": "unverified_rumor", "key": "rumor:unbreakable_mug", "support": 1})
        sleep_res = self.cognitive.sleep_consolidate()
        self.cognitive.save_persistent_brain()
        reload_res = self.cognitive.verify_reload()
        if os.path.exists(self.state_path):
            os.remove(self.state_path)

        # ------------------------------------------------------------------
        # STAGE 7: 128D Multi-Timescale Small-World Embodied Integration Metrics
        # ------------------------------------------------------------------
        rng = np.random.default_rng(2029)
        M = 8
        sub_dim = 16
        dim = M * sub_dim  # 128D
        leaks = np.repeat([0.88, 0.84, 0.35, 0.45, 0.65, 0.55, 0.30, 0.75], sub_dim)
        scale_u = np.sqrt(1.0 - leaks ** 2)
        W = np.zeros((dim, dim), dtype=np.float64)
        for s in range(M):
            Q, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(sub_dim, sub_dim)))
            W[s * sub_dim : (s + 1) * sub_dim, s * sub_dim : (s + 1) * sub_dim] = 0.72 * Q
        bio_links = [
            (0, 1), (1, 0), (0, 4), (4, 0), (0, 6), (6, 0),
            (1, 2), (2, 1), (2, 3), (3, 2), (3, 4), (4, 3),
            (4, 5), (5, 4), (5, 6), (6, 5), (4, 7), (7, 4),
            (3, 7), (7, 3), (5, 7), (7, 5), (6, 7), (7, 6),
        ]
        for i, j in bio_links:
            W[j * sub_dim : (j + 1) * sub_dim, i * sub_dim : (i + 1) * sub_dim] = (
                rng.normal(0.0, 0.21, size=(sub_dim, sub_dim)) * (rng.random((sub_dim, sub_dim)) < 0.22)
            )

        def step_128(x, u):
            return leaks * x + (1.0 - leaks) * np.tanh(W @ x + u) + 0.35 * u

        T = 3200
        traj = np.zeros((T, dim), dtype=np.float64)
        x = np.zeros(dim)
        for t in range(T):
            x = step_128(x, rng.normal(0.0, 0.22, size=dim) * scale_u)
            traj[t] = x
        phi_128 = compute_phi_ar_mip(traj[120:], M, sub_dim)
        scc_128 = compute_causal_scc_and_feedback(step_128, dim, M, sub_dim)
        pr_128 = compute_participation_ratio(traj[120:])

        all_ok = all([
            alive,
            self.embodied.repeat_burns_after_learning == 0,
            looming_res["reflex_triggered"],
            cereb_res["collision_prevented"],
            vlm_saved_pct == 70.0,
            goal_res["goal_achieved"],
            speech_res["hallucination_intercepted"] and speech_res["approved"],
            reload_res["exact_state_preserved"],
            scc_128["max_scc_ratio"] == 1.0 and phi_128["phi_ar_mip_bits"] > 1.8 and pr_128 > 20.0,
        ])

        return {
            "total_benchmark_sec": round(time.perf_counter() - t0, 2),
            "stage1_embodied_primitive_6nuclei": {
                "survived_150_steps": alive,
                "amygdala_1shot_fear_step": self.embodied.amygdala_learned_step,
                "repeat_burns_after_learning": self.embodied.repeat_burns_after_learning,
                "sleep_steps": self.embodied.sleep_steps,
                "flee_steps": self.embodied.flee_steps,
                "insula_proto_self_valence": last_valence,
                "emergent_mug_preference": mug_pref,
            },
            "stage2_subcortical_reflexes": {
                "looming_tau_action": looming_res["action"],
                "looming_latency_ms": looming_res["latency_ms"],
                "cerebellar_collision_prevented": cereb_res["collision_prevented"],
            },
            "stage3_two_stage_2mp_and_vlm_ocr": {
                "vlm_compute_saved_pct": vlm_saved_pct,
                "ocr_ingested": self.prosthesis.ocr_verified_notes[0],
                "drt_mug_state": self.prosthesis.drt_state["ceramic_mug"]["state"],
            },
            "stage4_higher_cognition_and_metaphor": {
                "goal_achieved_via_replanning": goal_res["goal_achieved"],
                "replanning_steps": goal_res["replanning_steps"],
                "tom_message": goal_res["tom_adapted_message"],
                "novel_metaphor": fresh_metaphor["metaphor_sentence"],
            },
            "stage5_core_led_llm_brake": {
                "preachy_ai_draft_intercepted": speech_res["hallucination_intercepted"],
                "approved": speech_res["approved"],
                "final_human_casual_output": speech_res["final_output"],
            },
            "stage6_sleep_and_persistent_memory": {
                "sleep_consolidation": sleep_res,
                "persistent_reload_ok": reload_res["exact_state_preserved"],
            },
            "stage7_128d_embodied_integration_metrics": {
                "total_state_dims": dim,
                "phi_ar_mip_bits": phi_128["phi_ar_mip_bits"],
                "max_scc_ratio": scc_128["max_scc_ratio"],
                "effective_dimensionality_PR": pr_128,
                "progression_PR": f"6.52 (v37 32D) -> 17.89 (v38 96D) -> {pr_128} (v39 128D)",
                "progression_Phi": f"0.626 bit (v37) -> 1.835 bit (v38) -> {phi_128['phi_ar_mip_bits']} bit (v39)",
            },
            "all_7_unified_stages_passed": all_ok,
        }


def run_benchmark():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    state_file = os.path.join(base_dir, "_v39_unified_brain.json")
    org = GrandUnifiedEmbodiedOrganism(state_file)
    report = org.run_full_lifecycle()
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run_benchmark()
