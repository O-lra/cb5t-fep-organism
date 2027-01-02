"""
Meu v23純 — Model C2-Deka4-Gengo-v16 (`pure_bio_copy_v23_3l_c2_deka4_gengo_v16_bilingual_rawtext.py`, C2デカ4言語・発達16・日英生文パーサ層):
  Raw-Text Grammatical Parser Layer bridging **Raw Japanese (Case-Particle SOV)** & **Raw English (5-Pattern SVO)**
  directly into ONE unified 10,000-word Five-Pattern VSA + Formal FEP Logic Engine — ZERO backprop, ZERO external LLM!

    1. **Raw Japanese Case-Particle Parser (`parse_raw_japanese`)**:
         Uses Japanese grammatical particles (`は/が -> S`, `を -> O`, `に -> O2/C`, `と -> embedded CLAUSE`,
         final predicate -> `V`) to extract `SV / SVC / SVO / SVOO / SVOC` + nested clauses directly from raw Japanese!
         Handles **Japanese Subject Ellipsis (主語省略)** automatically via discourse topic memory!
    2. **Raw English 5-Pattern Word-Order Parser (`parse_raw_english`)**:
         Uses fixed SVO word order (`SV / SVC / SVO / SVOO / SVOC` + `that`-clause nesting) to extract the
         EXACT same internal 5-pattern slots from raw English!
    3. **Direct Raw-Text -> VSA -> Formal FEP Logic Pipeline**:
         Reads raw Japanese & English sentences -> encodes into 1024D VSA -> automatically compiles `SVOC`
         causal sentences into `FormalFEPLogicEngine` rules -> deduces unseen consequences by VFE minimization
         -> invents transitive shortcuts during offline sleep!
"""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pure_bio_copy_v23_3l_c2_deka4_gengo_v11_logic_fep import FormalFEPLogicEngine
from pure_bio_copy_v23_3l_c2_deka4_gengo_v15_five_patterns import FivePatternVSALanguageEngine


class BilingualRawTextParserLayer:
    """
    Lightweight Rule-Free-Inference / Grammar-Driven Raw-Text Front-End Layer:
      - Japanese (SOV + Case Particles): extracts `(PAT, S, V, O, O2, C, CLAUSE)` via particles (`が/は/を/に/と`)
        and resolves omitted subjects via active discourse topic (`last_subject`).
      - English (SVO + 5-Pattern Word Order): extracts `(PAT, S, V, O, O2, C, CLAUSE)` via positional grammar
        and `that`-clause splitting.
    """

    EN_LINKING = {"is", "are", "was", "were", "becomes", "seems", "feels"}
    EN_CAUSATIVE = {"makes", "make", "causes", "cause", "turns", "keeps"}
    EN_DITRANSITIVE = {"gives", "give", "sends", "send", "hands", "hand", "shows", "show", "tells", "tell"}

    def __init__(self, vsa_engine: FivePatternVSALanguageEngine):
        self.vsa = vsa_engine
        self.last_jp_subject: str = "self"

    def parse_raw_japanese(self, text: str) -> Dict[str, Any]:
        """
        Parses raw Japanese text (space-delimited or bunsetsu-delimited, or compact particle-marked text)
        into unified 5-pattern slots `(PAT, S, V, O, O2, C, CLAUSE)`!
        """
        clean = text.strip().rstrip("。．.!！?？")
        # 1. Check for embedded quotation/content clause `〜と <verb>` (e.g., `アリスは 「火が コップを 熱くする」と 知っている`)
        m_quote = re.match(r"^(.+?)(?:は|が)\s*[「『](.+?)[」』]\s*と\s*(.+)$", clean)
        if m_quote:
            subj = m_quote.group(1).strip()
            inner_txt = m_quote.group(2).strip()
            outer_v = m_quote.group(3).strip()
            self.last_jp_subject = subj
            inner_parsed = self.parse_raw_japanese(inner_txt)
            return {"PAT": "SVO", "S": subj, "V": outer_v, "CLAUSE_DICT": inner_parsed}

        # 2. Split into bunsetsu tokens (if spaces exist use them; else split right after case particles!)
        if " " in clean or "　" in clean:
            tokens = [t for t in re.split(r"[\s　]+", clean) if t]
        else:
            tokens = [t for t in re.split(r"(?<=[はがをに])", clean) if t]

        S: Optional[str] = None
        O: Optional[str] = None
        O2: Optional[str] = None
        C: Optional[str] = None
        V: str = tokens[-1] if tokens else ""

        # Check Japanese SVOC causative endings like `熱くする` / `安全にする` / `赤くする`
        if V.endswith("くする") and len(V) > 3:
            C = V[:-3] + "い"  # e.g. 熱くする -> 熱い
            V = "する"
        elif V.endswith("にする") and len(V) > 3:
            C = V[:-3]
            V = "する"
        elif V.endswith("だ") and len(V) > 1 and len(tokens) == 2:
            C = V[:-1]
            V = "だ"
        elif V.endswith("い") and len(tokens) == 2 and (tokens[0].endswith("が") or tokens[0].endswith("は")):
            # Adjectival predicate SVC: `コップが 熱い` -> S=コップ, V=だ, C=熱い
            C = V
            V = "だ"

        for tok in tokens[:-1]:
            if tok.endswith("が") or tok.endswith("は"):
                S = tok[:-1]
            elif tok.endswith("を"):
                O = tok[:-1]
            elif tok.endswith("に"):
                O2 = tok[:-1]

        # Resolve Japanese Subject Ellipsis (主語省略) from discourse context!
        ellipsis_resolved = False
        if S is None:
            S = self.last_jp_subject
            ellipsis_resolved = True
        else:
            self.last_jp_subject = S

        # Determine exact 5-pattern tag from filled roles
        if O is not None and C is not None:
            pat = "SVOC"
        elif O is not None and O2 is not None:
            pat = "SVOO"
        elif O is not None:
            pat = "SVO"
        elif C is not None:
            pat = "SVC"
        else:
            pat = "SV"

        out: Dict[str, Any] = {"PAT": pat, "S": S, "V": V}
        if O is not None:
            out["O"] = O
        if O2 is not None:
            out["O2"] = O2
        if C is not None:
            out["C"] = C
        if ellipsis_resolved:
            out["ellipsis_resolved_S"] = S
        return out

    def parse_raw_english(self, text: str) -> Dict[str, Any]:
        """Parses raw English text into unified 5-pattern slots `(PAT, S, V, O, O2, C, CLAUSE)`!"""
        clean = text.strip().rstrip(".!?")
        # 1. Check `that`-clause nesting: `alice knows that fire makes cup hot`
        m_that = re.match(r"^(\S+)\s+(\S+)\s+that\s+(.+)$", clean, flags=re.IGNORECASE)
        if m_that:
            s_out, v_out, inner = m_that.group(1).lower(), m_that.group(2).lower(), m_that.group(3).strip()
            return {"PAT": "SVO", "S": s_out, "V": v_out, "CLAUSE_DICT": self.parse_raw_english(inner)}

        # Strip simple English articles (`the`, `a`, `an`) for clean head-noun extraction
        toks = [w.lower() for w in clean.split() if w.lower() not in ("the", "a", "an")]
        if len(toks) < 2:
            return {"PAT": "SV", "S": toks[0] if toks else "", "V": ""}
        S, V, rest = toks[0], toks[1], toks[2:]

        if len(rest) == 0:
            return {"PAT": "SV", "S": S, "V": V}
        if len(rest) == 1:
            if V in self.EN_LINKING:
                return {"PAT": "SVC", "S": S, "V": V, "C": rest[0]}
            return {"PAT": "SVO", "S": S, "V": V, "O": rest[0]}
        # len(rest) >= 2: distinguish SVOC (causative) vs SVOO (ditransitive)
        if V in self.EN_CAUSATIVE:
            return {"PAT": "SVOC", "S": S, "V": V, "O": rest[0], "C": rest[1]}
        if V in self.EN_DITRANSITIVE:
            return {"PAT": "SVOO", "S": S, "V": V, "O": rest[0], "O2": rest[1]}
        return {"PAT": "SVOC", "S": S, "V": V, "O": rest[0], "C": rest[1]}

    def parse_raw_lojban(self, text: str) -> Dict[str, Any]:
        """
        Parses unambiguous Lojban predicate-argument `bridi` (`x1 cu selbri x2 x3 ...` + `lo nu` / `lo du'u` nesting)
        directly into unified 5-pattern VSA slots `(PAT, S, V, O, O2, C, CLAUSE_DICT)`!
          - `cu` separates `x1` (Subject `S`) from `selbri` (Predicate `V`).
          - `lo nu <inner>` / `lo du'u <inner>` cleanly embeds an unambiguous sub-clause!
          - `rinka` (causes) + `lo nu <x1 cu P>` maps directly to causal `SVOC` -> Formal FEP Logic!
        """
        clean = text.strip().rstrip(".!?").lower()
        # Split outer `x1 cu selbri ...`
        parts = re.split(r"\bcu\b", clean, maxsplit=1)
        if len(parts) < 2:
            return {"PAT": "SV", "S": clean, "V": ""}
        x1_raw = re.sub(r"\b(lo|le|la)\b", "", parts[0]).strip()
        rhs = parts[1].strip()

        # Check embedded proposition/event clause: `selbri lo du'u <inner>` or `selbri lo nu <inner>`
        m_emb = re.match(r"^(\S+)\s+lo\s+(du'u|nu)\s+(.+)$", rhs)
        if m_emb:
            selbri = m_emb.group(1)
            emb_type = m_emb.group(2)
            inner_dict = self.parse_raw_lojban(m_emb.group(3))
            # If causative `rinka` + event `lo nu (X cu Y)` -> compile directly as causal SVOC!
            if selbri == "rinka" and emb_type == "nu" and "CLAUSE_DICT" not in inner_dict:
                return {"PAT": "SVOC", "S": x1_raw, "V": selbri, "O": inner_dict["S"], "C": inner_dict["V"]}
            return {"PAT": "SVO", "S": x1_raw, "V": selbri, "CLAUSE_DICT": inner_dict}

        # Flat `bridi`: strip determiners (`lo`, `le`, `la`) -> `[selbri, x2, x3, ...]`
        toks = [t for t in rhs.split() if t not in ("lo", "le", "la", "kei", "ku")]
        V = toks[0] if toks else ""
        args = toks[1:]
        if len(args) == 0:
            return {"PAT": "SV", "S": x1_raw, "V": V}
        if len(args) == 1:
            return {"PAT": "SVO", "S": x1_raw, "V": V, "O": args[0]}
        return {"PAT": "SVOO", "S": x1_raw, "V": V, "O": args[0], "O2": args[1]}

    def encode_parsed_to_vsa(self, parsed: Dict[str, Any]) -> np.ndarray:
        emb = None
        if "CLAUSE_DICT" in parsed:
            emb = self.encode_parsed_to_vsa(parsed["CLAUSE_DICT"])
        return self.vsa.encode_5pattern(
            pattern=parsed["PAT"],
            S=parsed["S"],
            V=parsed["V"],
            O=parsed.get("O"),
            O2=parsed.get("O2"),
            C=parsed.get("C"),
            embedded_clause=emb,
        )

    def ingest_raw_sentence(self, text: str, lang: str = "auto") -> Tuple[Dict[str, Any], np.ndarray]:
        if lang == "auto":
            if any(ord(ch) > 127 for ch in text):
                lang = "ja"
            elif re.search(r"\bcu\b", text.lower()):
                lang = "jbo"
            else:
                lang = "en"
        if lang == "ja":
            parsed = self.parse_raw_japanese(text)
        elif lang == "jbo":
            parsed = self.parse_raw_lojban(text)
        else:
            parsed = self.parse_raw_english(text)
        vec = self.encode_parsed_to_vsa(parsed)
        return parsed, vec


def run_c2_deka4_gengo_v16_benchmark() -> Dict[str, Any]:
    """
    Tests Direct Raw-Text Japanese (Case-Particle SOV + Ellipsis + Quotation Nesting) AND
    Raw-Text English (5-Pattern SVO + `that`-Clause Nesting) -> Unified 1024D VSA -> Formal FEP Logic!
    """
    t0 = time.perf_counter()
    vsa = FivePatternVSALanguageEngine(dim=1024, max_vocab=2000, seed=42)
    parser = BilingualRawTextParserLayer(vsa)

    # 1. Raw Japanese 5-Pattern + Ellipsis + Nested Quotation Tests
    jp_sentences = [
        "猫が 走る。",                                    # SV
        "コップが 熱い。",                                 # SVC
        "ロボットが 箱を 押す。",                          # SVO
        "アリスは ボブに 水を 渡す。",                     # SVOO
        "箱を 運ぶ。",                                    # Ellipsis! Omitted S -> resolves to `アリス`!
        "火が コップを 熱くする。",                        # SVOC (auto-extracts FEP rule!)
        "アリスは 「火が コップを 熱くする」と 知っている。", # Nested SVO(CLAUSE=SVOC)!
    ]
    jp_results = []
    for s in jp_sentences:
        parsed, vec = parser.ingest_raw_sentence(s, lang="ja")
        dec = vsa.decode_5pattern(vec, max_depth=3)
        jp_results.append({"raw": s, "parsed": parsed, "vsa_decoded": dec})

    # 2. Raw English 5-Pattern + Nested `that`-Clause Tests
    en_sentences = [
        "The cat runs.",                                  # SV
        "The cup is hot.",                                # SVC
        "The robot pushes the box.",                      # SVO
        "Alice gives Bob water.",                         # SVOO
        "Fire makes the cup hot.",                        # SVOC
        "Alice knows that fire makes the cup hot.",       # Nested SVO(CLAUSE=SVOC)!
    ]
    en_results = []
    for s in en_sentences:
        parsed, vec = parser.ingest_raw_sentence(s, lang="en")
        dec = vsa.decode_5pattern(vec, max_depth=3)
        en_results.append({"raw": s, "parsed": parsed, "vsa_decoded": dec})

    # 2B. Raw Lojban (`jbo`) Unambiguous Predicate-Argument + Nested `lo du'u` / `lo nu` Tests!
    jbo_sentences = [
        "lo mlatu cu bajra.",                                                 # SV (cat runs)
        "lo skami cu catke lo tanxe.",                                        # SVO (robot pushes box)
        "la alis cu dunda lo djacu la bab.",                                  # SVOO (alice gives water bob)
        "lo fagri cu rinka lo nu lo kabri cu glare.",                         # SVOC (fire causes cup hot!)
        "la alis cu djuno lo du'u lo fagri cu rinka lo nu lo kabri cu glare.", # Nested SVO(CLAUSE=SVOC)!
    ]
    jbo_results = []
    for s in jbo_sentences:
        parsed, vec = parser.ingest_raw_sentence(s, lang="jbo")
        dec = vsa.decode_5pattern(vec, max_depth=3)
        jbo_results.append({"raw": s, "parsed": parsed, "vsa_decoded": dec})

    # 3. Direct Raw-Text -> Auto FEP Logic Compilation -> Deduction -> Sleep Invention!
    parser.ingest_raw_sentence("cup_hot causes hand burn.", lang="en")
    logic = FormalFEPLogicEngine()
    rules = vsa.compile_svoc_to_fep_logic(logic)
    ded = logic.infer_by_vfe_minimization({"fire": 0.95, "fagri": 0.95})
    inv = logic.sleep_invent_transitive_rules()

    jp_ellipsis_pass = jp_results[4]["vsa_decoded"].get("S") == "アリス"
    jp_nested_pass = (
        jp_results[6]["vsa_decoded"].get("S") == "アリス"
        and jp_results[6]["vsa_decoded"].get("CLAUSE", {}).get("PAT") == "SVOC"
        and jp_results[6]["vsa_decoded"].get("CLAUSE", {}).get("C") == "熱い"
    )
    en_nested_pass = (
        en_results[5]["vsa_decoded"].get("S") == "alice"
        and en_results[5]["vsa_decoded"].get("CLAUSE", {}).get("PAT") == "SVOC"
        and en_results[5]["vsa_decoded"].get("CLAUSE", {}).get("C") == "hot"
    )
    jbo_nested_pass = (
        jbo_results[4]["vsa_decoded"].get("S") == "alis"
        and jbo_results[4]["vsa_decoded"].get("CLAUSE", {}).get("PAT") == "SVOC"
        and jbo_results[4]["vsa_decoded"].get("CLAUSE", {}).get("S") == "fagri"
        and jbo_results[4]["vsa_decoded"].get("CLAUSE", {}).get("C") == "glare"
    )

    return {
        "total_benchmark_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "raw_japanese_results": jp_results,
        "raw_english_results": en_results,
        "raw_lojban_results": jbo_results,
        "checks": {
            "jp_subject_ellipsis_resolved_pass": jp_ellipsis_pass,
            "jp_nested_quotation_svoc_pass": jp_nested_pass,
            "en_nested_that_svoc_pass": en_nested_pass,
            "lojban_nested_duu_nu_svoc_pass": jbo_nested_pass,
        },
        "raw_text_to_fep_logic": {
            "auto_compiled_rules": rules,
            "deduced_hand_burn_from_fire": ded["beliefs"].get("hand_burn"),
            "deduced_lojban_kabri_glare_from_fagri": ded["beliefs"].get("kabri_glare"),
            "sleep_invented_rule": inv,
        },
        "audit": {
            "raw_japanese_particle_parser": True,
            "raw_english_5pattern_parser": True,
            "raw_lojban_bridi_parser": True,
            "backprop_used": False,
            "external_llm_used": False,
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_c2_deka4_gengo_v16_benchmark(), ensure_ascii=False, indent=2))
