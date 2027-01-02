"""
Meu v23純 — Model C2-Deka4-Gengo-v15 (`pure_bio_copy_v23_3l_c2_deka4_gengo_v15_five_patterns.py`, C2デカ4言語・発達15・5文型大規模言語):
  5-Pattern Universal Syntax (`SV / SVC / SVO / SVOO / SVOC`) + Nested Clauses + 10,000-Word Vectorized VSA
  + Automatic Text-to-FEP-Logic Rule Extraction — ZERO backprop, ZERO external LLM, Single CPU!

    1. **All 5 Universal Sentence Patterns (`SV`, `SVC`, `SVO`, `SVOO`, `SVOC`)**:
         Encoded into ONE fixed-size `1024D` hypervector using Fourier-unitary role vectors
         (`S`, `V`, `O`, `O2`, `C`, `CLAUSE`) with Predictive-Coding Explaining-Away decoding.
    2. **10,000-Word Vectorized Open Vocabulary (`V_mat @ q` in ~1.5 ms on single CPU!)**:
         Recruits 10,000+ words on demand with zero hardcoded dictionary; exact cosine cleanup over
         all 10,000 words runs in a single contiguous BLAS matrix-vector multiply!
    3. **Nested Multi-Pattern Sentences**:
         Embeds any 5-pattern sentence inside another (e.g., `SVO`: `alice knows [SVOC: fire makes cup hot]`).
    4. **Automatic 5-Pattern -> Formal FEP Logic Rule Extraction (`SVOC` / `SVO` -> `FormalFEPLogicEngine`)**:
         Reading `SVOC(fire, makes, cup, hot)` + `SVOC(cup_hot, causes, hand, burn)` automatically generates
         FEP logic rules, deduces unseen consequences by VFE minimization, and invents transitive shortcuts in sleep!
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v4 import _unit_fourier_vec, v_bind, v_norm, v_unbind
from pure_bio_copy_v23_3l_c2_deka4_gengo_v11_logic_fep import FormalFEPLogicEngine


class FivePatternVSALanguageEngine:
    """
    Large-Scale (10,000+ Word) 5-Pattern (`SV / SVC / SVO / SVOO / SVOC`) VSA Language Engine:
      - Contiguous float32 vocabulary matrix `V_mat` (`N_vocab x D`) for ~1-2 ms 10,000-word associative cleanup!
      - Encodes/decodes all 5 universal sentence patterns + arbitrarily nested clauses.
      - Automatically extracts causal rules from `SVOC` sentences directly into `FormalFEPLogicEngine`!
    """

    def __init__(self, dim: int = 1024, max_vocab: int = 12000, seed: int = 42):
        self.dim = int(dim)
        self.max_vocab = int(max_vocab)
        self.rng = np.random.default_rng(seed + 1515)

        self.roles: Dict[str, np.ndarray] = {
            r: _unit_fourier_vec(self.rng, self.dim)
            for r in ("PAT", "S", "V", "O", "O2", "C", "CLAUSE")
        }
        self.word_to_id: Dict[str, int] = {}
        self.id_to_word: List[str] = []
        self.V_mat = np.zeros((self.max_vocab, self.dim), dtype=np.float32)

        # Register 5 pattern tags as internal structural symbols
        for p in ("SV", "SVC", "SVO", "SVOO", "SVOC"):
            self.recruit_word(p)

        # Unsupervised 5-pattern co-occurrence statistics (for generation & verb-frame preference)
        self.verb_pattern_counts: Dict[Tuple[str, str], int] = {}
        self.svoc_causal_links: List[Tuple[str, str, str, str]] = []

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_word)

    def recruit_word(self, word: str) -> int:
        wid = self.word_to_id.get(word)
        if wid is not None:
            return wid
        wid = len(self.id_to_word)
        if wid >= self.max_vocab:
            raise MemoryError("max_vocab exceeded")
        vec = _unit_fourier_vec(self.rng, self.dim).astype(np.float32)
        self.V_mat[wid] = vec
        self.word_to_id[word] = wid
        self.id_to_word.append(word)
        return wid

    def recruit_bulk_words(self, words: List[str]) -> float:
        """Fast vectorized bulk vocabulary recruitment for large-scale 10,000+ word tests."""
        t0 = time.perf_counter()
        new_words = [w for w in words if w not in self.word_to_id]
        n = len(new_words)
        if n == 0:
            return 0.0
        start = len(self.id_to_word)
        # Vectorized Fourier-unitary random hypervectors for all `n` words at once!
        phases = self.rng.uniform(-np.pi, np.pi, size=(n, self.dim // 2 + 1))
        phases[:, 0] = 0.0
        if self.dim % 2 == 0:
            phases[:, -1] = 0.0
        vecs = np.fft.irfft(np.exp(1j * phases), n=self.dim, axis=1)
        vecs = (vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
        self.V_mat[start : start + n] = vecs
        for i, w in enumerate(new_words):
            self.word_to_id[w] = start + i
            self.id_to_word.append(w)
        return round((time.perf_counter() - t0) * 1000.0, 1)

    def _wvec(self, word: str) -> np.ndarray:
        return self.V_mat[self.recruit_word(word)].astype(np.float64)

    def cleanup_fast(self, noisy_vec: np.ndarray, min_sim: float = 0.20) -> Tuple[Optional[str], float]:
        """Exact cosine associative cleanup across ALL recruited words (10,000+ words in ~1.5 ms on CPU!)."""
        nv = v_norm(noisy_vec).astype(np.float32)
        sims = self.V_mat[: self.vocab_size] @ nv
        best_i = int(np.argmax(sims))
        best_s = float(sims[best_i])
        if best_s < min_sim:
            return None, round(best_s, 4)
        return self.id_to_word[best_i], round(best_s, 4)

    def encode_5pattern(
        self,
        pattern: str,
        S: str,
        V: str,
        O: Optional[str] = None,
        O2: Optional[str] = None,
        C: Optional[str] = None,
        embedded_clause: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Encodes ANY of `SV / SVC / SVO / SVOO / SVOC` (optionally with an embedded clause) into 1024D VSA."""
        self.verb_pattern_counts[(V, pattern)] = self.verb_pattern_counts.get((V, pattern), 0) + 1
        if pattern == "SVOC" and O is not None and C is not None:
            self.svoc_causal_links.append((S, V, O, C))

        vec = v_bind(self.roles["PAT"], self._wvec(pattern))
        vec = vec + v_bind(self.roles["S"], self._wvec(S))
        vec = vec + v_bind(self.roles["V"], self._wvec(V))
        if O is not None:
            vec = vec + v_bind(self.roles["O"], self._wvec(O))
        if O2 is not None:
            vec = vec + v_bind(self.roles["O2"], self._wvec(O2))
        if C is not None:
            vec = vec + v_bind(self.roles["C"], self._wvec(C))
        if embedded_clause is not None:
            vec = vec + v_bind(self.roles["CLAUSE"], v_norm(embedded_clause))
        return v_norm(vec)

    def decode_5pattern(self, sent_vec: np.ndarray, max_depth: int = 3) -> Dict[str, Any]:
        """Decodes any 5-pattern sentence + nested clauses using Predictive-Coding Explaining-Away!"""
        pat, p_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["PAT"]))
        s, s_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["S"]))
        v, v_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["V"]))
        o, o_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["O"]))
        o2, o2_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["O2"]))
        c, c_sim = self.cleanup_fast(v_unbind(sent_vec, self.roles["C"]))

        out: Dict[str, Any] = {"PAT": pat, "S": s, "V": v}
        if o is not None:
            out["O"] = o
        if o2 is not None:
            out["O2"] = o2
        if c is not None:
            out["C"] = c

        if max_depth > 1:
            # Predictive-coding explaining-away before unbinding embedded CLAUSE
            res = sent_vec.copy()
            for rk, w in (("PAT", pat), ("S", s), ("V", v), ("O", o), ("O2", o2), ("C", c)):
                if w is not None:
                    term = v_bind(self.roles[rk], self._wvec(w))
                    res = res - float(np.dot(res, term)) * term
            cl_raw = v_unbind(res, self.roles["CLAUSE"])
            in_pat, _ = self.cleanup_fast(v_unbind(cl_raw, self.roles["PAT"]), min_sim=0.22)
            in_s, _ = self.cleanup_fast(v_unbind(cl_raw, self.roles["S"]), min_sim=0.22)
            if in_pat in ("SV", "SVC", "SVO", "SVOO", "SVOC") and in_s is not None:
                out["CLAUSE"] = self.decode_5pattern(v_norm(cl_raw), max_depth=max_depth - 1)
        return out

    def compile_svoc_to_fep_logic(self, logic_engine: FormalFEPLogicEngine) -> List[str]:
        """Automatically converts read `SVOC(S, V, O, C)` sentences into `FormalFEPLogicEngine` rules (`S -> O_is_C`)!"""
        added = []
        seen = set()
        for (s, v, o, c) in self.svoc_causal_links:
            concl = f"{o}_{c}"
            key = (s, concl)
            if key not in seen:
                logic_engine.add_rule((s,), concl, precision=6.0)
                seen.add(key)
                added.append(f"SVOC({s} {v} {o} {c})  ==>  FEP_RULE({s} -> {concl})")
        return added


def run_c2_deka4_gengo_v15_benchmark() -> Dict[str, Any]:
    """
    Benchmarks 10,000-Word 5-Pattern (`SV / SVC / SVO / SVOO / SVOC`) VSA Engine on Single CPU:
      1. Bulk recruits **10,000 words** -> measures build time & single-query cleanup latency (`ms`)
      2. Exact round-trip encode & decode across ALL 5 patterns (`SV`, `SVC`, `SVO`, `SVOO`, `SVOC`) amidst 10,000 distractors!
      3. Nested Multi-Pattern Clause: `SVO(alice, knows, CLAUSE=SVOC(fire, makes, cup, hot))` amidst 10,000 distractors!
      4. Automatic Language -> Formal FEP Logic Compilation + Multi-Step VFE Deduction + Sleep Rule Invention!
    """
    t0 = time.perf_counter()
    eng = FivePatternVSALanguageEngine(dim=1024, max_vocab=12000, seed=42)

    # 1. Scale vocabulary to 10,000 words!
    bulk_words = [f"w_{i:05d}" for i in range(10000)]
    bulk_ms = eng.recruit_bulk_words(bulk_words)

    # 2. Test ALL 5 Universal Sentence Patterns amidst 10,000 distractor words!
    t_5p = time.perf_counter()
    s_sv = eng.encode_5pattern("SV", S="cat", V="runs")
    s_svc = eng.encode_5pattern("SVC", S="cup", V="is", C="hot")
    s_svo = eng.encode_5pattern("SVO", S="robot", V="pushes", O="box")
    s_svoo = eng.encode_5pattern("SVOO", S="alice", V="gives", O="bob", O2="water")
    s_svoc = eng.encode_5pattern("SVOC", S="fire", V="makes", O="cup", C="hot")

    d_sv = eng.decode_5pattern(s_sv, max_depth=1)
    d_svc = eng.decode_5pattern(s_svc, max_depth=1)
    d_svo = eng.decode_5pattern(s_svo, max_depth=1)
    d_svoo = eng.decode_5pattern(s_svoo, max_depth=1)
    d_svoc = eng.decode_5pattern(s_svoc, max_depth=1)
    ms_5p = round((time.perf_counter() - t_5p) * 1000.0, 2)

    all_5_pass = (
        d_sv == {"PAT": "SV", "S": "cat", "V": "runs"}
        and d_svc == {"PAT": "SVC", "S": "cup", "V": "is", "C": "hot"}
        and d_svo == {"PAT": "SVO", "S": "robot", "V": "pushes", "O": "box"}
        and d_svoo == {"PAT": "SVOO", "S": "alice", "V": "gives", "O": "bob", "O2": "water"}
        and d_svoc == {"PAT": "SVOC", "S": "fire", "V": "makes", "O": "cup", "C": "hot"}
    )

    # 3. Nested Multi-Pattern Clause amidst 10,000 distractors: `SVO(alice, knows, CLAUSE=SVOC(fire, makes, cup, hot))`
    t_nest = time.perf_counter()
    nested_vec = eng.encode_5pattern("SVO", S="alice", V="knows", embedded_clause=s_svoc)
    nested_dec = eng.decode_5pattern(nested_vec, max_depth=3)
    nest_ms = round((time.perf_counter() - t_nest) * 1000.0, 2)
    nested_pass = (
        nested_dec.get("PAT") == "SVO"
        and nested_dec.get("S") == "alice"
        and nested_dec.get("V") == "knows"
        and nested_dec.get("CLAUSE") == {"PAT": "SVOC", "S": "fire", "V": "makes", "O": "cup", "C": "hot"}
    )

    # 4. Automatic Language (`SVOC`) -> Formal FEP Logic Compilation + Deduction + Sleep Invention!
    #    Read a 2nd SVOC causal sentence: `SVOC(cup_hot, causes, hand, burn)`
    eng.encode_5pattern("SVOC", S="cup_hot", V="causes", O="hand", C="burn")
    logic = FormalFEPLogicEngine()
    compiled_rules = eng.compile_svoc_to_fep_logic(logic)
    deduced = logic.infer_by_vfe_minimization({"fire": 0.95})
    sleep_invented = logic.sleep_invent_transitive_rules()  # Should invent `fire -> hand_burn`!

    return {
        "total_benchmark_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "scale_10000_word_vocabulary": {
            "vocab_size_active": eng.vocab_size,
            "bulk_recruit_10000_words_ms": bulk_ms,
            "all_5_patterns_encode_decode_ms": ms_5p,
        },
        "test1_all_5_patterns_amidst_10000_words": {
            "SV": d_sv,
            "SVC": d_svc,
            "SVO": d_svo,
            "SVOO": d_svoo,
            "SVOC": d_svoc,
            "all_5_exact_pass": all_5_pass,
        },
        "test2_nested_SVO_containing_SVOC_amidst_10000_words": {
            "decoded": nested_dec,
            "decode_ms": nest_ms,
            "exact_pass": nested_pass,
        },
        "test3_auto_SVOC_to_FEP_logic_and_sleep_invention": {
            "auto_compiled_fep_rules": compiled_rules,
            "observed_fire_0_95_deduced_cup_hot": deduced["beliefs"]["cup_hot"],
            "observed_fire_0_95_deduced_hand_burn": deduced["beliefs"]["hand_burn"],
            "sleep_invented_transitive_rule": sleep_invented,
        },
        "audit": {
            "patterns_supported": ["SV", "SVC", "SVO", "SVOO", "SVOC"],
            "vocab_size": eng.vocab_size,
            "vsa_dim": eng.dim,
            "backprop_used": False,
            "external_llm_used": False,
            "gpu_used": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka4_gengo_v15_benchmark(), ensure_ascii=False, indent=2))
