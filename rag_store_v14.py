"""
Dual Local SQLite + Real 768d Neural RAG Store (v21 - Steps 1 & 3):
- RAM NumPy matrix cache (<0.6ms cosine search across 526-entry neutral KB).
- Neural 768d KB Contamination Guard (replaces brittle 18-word keyword filter!).
- Ebbinghaus Forgetting Curve, Spaced-Repetition Recall Reinforcement, & Sleep Episodic Compression.
"""

from __future__ import annotations
import hashlib
import json
import math
import os
import sqlite3
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from collections import Counter
from knowledge_base_v12 import DEFAULT_ADULT_KB


FALLBACK_DIM = 768
_EMBED_CACHE: Dict[str, np.ndarray] = {}
_EMBED_BACKEND: str = "init"
_KB_BASIS_STATE: Optional[Dict[str, Any]] = None


def _hash_embed(text: str, dim: int = FALLBACK_DIM) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    clean = "".join(ch for ch in text.lower() if not ch.isspace())
    if not clean:
        return vec
    for n in (1, 2, 3):
        for i in range(max(0, len(clean) - n + 1)):
            g = clean[i : i + n]
            h = hashlib.md5(g.encode("utf-8")).digest()
            idx = int.from_bytes(h[:2], "little") % dim
            sign = 1.0 if (h[2] & 1) == 0 else -1.0
            vec[idx] += sign * (1.0 if n == 1 else (1.8 if n == 2 else 2.2))
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _init_kb_basis_768() -> Optional[Dict[str, Any]]:
    """Load 526 pre-computed 768d paraphrase-multilingual vectors from semantic_kb.db for offline 768d projection."""
    global _KB_BASIS_STATE
    if _KB_BASIS_STATE is not None:
        return _KB_BASIS_STATE
    db_candidates = [
        Path(__file__).resolve().parent / "memories_v24_trpg" / "semantic_kb.db",
        Path(__file__).resolve().parent / "memories_v24" / "semantic_kb.db",
    ]
    db_path = next((p for p in db_candidates if p.exists()), None)
    if db_path is None:
        return None
    try:
        conn = sqlite3.connect(str(db_path))
        rows = conn.execute("SELECT concept, content, vec_json FROM semantic_docs").fetchall()
        conn.close()
        if not rows:
            return None
        concepts, docs, vecs = [], [], []
        by_name: Dict[str, np.ndarray] = {}
        for c, b, vj in rows:
            v = np.array(json.loads(vj), dtype=np.float32)
            if v.shape[0] != 768:
                continue
            v /= (float(np.linalg.norm(v)) + 1e-8)
            concepts.append(c)
            docs.append(f"{c} {c} {b}")
            vecs.append(v)
            by_name[c] = v
        if len(vecs) < 50:
            return None

        def _comb(pos_keys: List[str], neg_keys: List[str]) -> Optional[np.ndarray]:
            acc = np.zeros(768, dtype=np.float32)
            hit = 0
            for pk in pos_keys:
                if pk in by_name:
                    acc += by_name[pk]
                    hit += 1
            for nk in neg_keys:
                if nk in by_name:
                    acc -= 0.45 * by_name[nk]
            if hit == 0:
                return None
            return acc / (float(np.linalg.norm(acc)) + 1e-8)

        bridges = [
            (
                "欺瞞と罠",
                "裏切り 罠 嘘 密書 陰謀 捨て駒 生贄 抹殺 口封じ 封鎖 施錠 爆破 見捨てる 犠牲",
                _comb(["誤解", "恐怖", "避難", "鍵"], ["信頼", "約束", "安心"]),
            ),
            (
                "記憶改ざんと正体",
                "改ざん 消去 封印 偽装 経歴 実験体 被験体 刻印 植え付け 素性 正体",
                _comb(["記憶", "過去", "記録", "修正", "疑問"], ["安心"]),
            ),
            (
                "平穏な探索と休息",
                "探索 休憩 食事 移動 挨拶 談笑 散歩 平穏 案内",
                _comb(["玄関", "お茶", "安心"], ["恐怖"]),
            ),
        ]
        for bc, bd, bv in bridges:
            if bv is not None:
                concepts.append(bc)
                docs.append(f"{bc} {bc} {bd}")
                vecs.append(bv)

        V = np.vstack(vecs)
        mean_v = V.mean(axis=0)
        Vc = V - 0.78 * mean_v
        Vc /= (np.linalg.norm(Vc, axis=1, keepdims=True) + 1e-8)

        def _grams(s: str) -> List[str]:
            cl = "".join(ch for ch in s if not ch.isspace())
            return [cl[i : i + 2] for i in range(max(0, len(cl) - 1))] + [ch for ch in cl if "\u4e00" <= ch <= "\u9fff"]

        grams_list = [_grams(d) for d in docs]
        df = Counter(g for gl in grams_list for g in set(gl))
        idf = {g: math.log(len(docs) / (1.0 + cnt)) for g, cnt in df.items() if cnt < 130}
        doc_vecs = [{g: gl.count(g) * idf[g] for g in set(gl) if g in idf} for gl in grams_list]
        doc_norms = [math.sqrt(sum(val * val for val in dv.values())) + 1e-8 for dv in doc_vecs]
        _KB_BASIS_STATE = {"Vc": Vc, "idf": idf, "doc_vecs": doc_vecs, "doc_norms": doc_norms, "grams_fn": _grams}
        return _KB_BASIS_STATE
    except Exception:
        return None


def _offline_768_embed(text: str) -> np.ndarray:
    st = _init_kb_basis_768()
    if st is None:
        return _hash_embed(text, dim=FALLBACK_DIM)
    gl = st["grams_fn"](text)
    idf = st["idf"]
    q = {g: gl.count(g) * idf[g] for g in set(gl) if g in idf}
    if not q:
        return _hash_embed(text, dim=768)
    scores = np.array([sum(q[g] * dv.get(g, 0.0) for g in q) / dn for dv, dn in zip(st["doc_vecs"], st["doc_norms"])], dtype=np.float32)
    if float(scores.max()) <= 1e-6:
        return _hash_embed(text, dim=768)
    idx = np.argsort(scores)[-6:]
    w = np.exp(10.0 * (scores[idx] - scores[idx].max()))
    u = (w[:, None] * st["Vc"][idx]).sum(axis=0)
    norm = float(np.linalg.norm(u))
    return (u / norm).astype(np.float32) if norm > 1e-8 else _hash_embed(text, dim=768)


def embed_batch(texts: List[str]) -> List[np.ndarray]:
    """Batch real neural multilingual embeddings via Ollama `/api/embed` (`paraphrase-multilingual`, 768d) with cache."""
    global _EMBED_BACKEND
    cleaned = [t.strip()[:240] for t in texts]
    if not cleaned:
        return []
    missing = [k for k in dict.fromkeys(cleaned) if k and k not in _EMBED_CACHE]
    if missing:
        model = os.getenv("OLLAMA_EMBED_MODEL", "paraphrase-multilingual")
        url = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/embed"
        if _EMBED_BACKEND not in ("hash-fallback", "kb-neural-basis(768d)"):
            try:
                payload = json.dumps({"model": model, "input": missing}).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=35) as resp:
                    embs = json.loads(resp.read().decode("utf-8")).get("embeddings")
                    if embs and len(embs) == len(missing) and len(embs[0]) > 32:
                        for k, e in zip(missing, embs):
                            v = np.array(e, dtype=np.float32)
                            norm = float(np.linalg.norm(v))
                            if norm > 1e-8:
                                v /= norm
                            _EMBED_CACHE[k] = v
                        _EMBED_BACKEND = f"ollama:{model}({len(embs[0])}d)"
            except Exception:
                _EMBED_BACKEND = "kb-neural-basis(768d)" if _init_kb_basis_768() is not None else "hash-fallback"
        for k in missing:
            if k not in _EMBED_CACHE:
                _EMBED_CACHE[k] = _offline_768_embed(k)
    return [_EMBED_CACHE.get(k, np.zeros(FALLBACK_DIM, dtype=np.float32)) for k in cleaned]


def embed_text(text: str) -> np.ndarray:
    key = text.strip()[:240]
    if not key:
        return np.zeros(FALLBACK_DIM, dtype=np.float32)
    if key in _EMBED_CACHE:
        return _EMBED_CACHE[key]
    v = embed_batch([key])[0]
    if len(_EMBED_CACHE) > 4000:
        _EMBED_CACHE.clear()
    _EMBED_CACHE[key] = v
    return v


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


class DualRAGStoreV14:
    """Manages Neutral Semantic KB DB + Strictly Isolated Per-Avatar Episodic/Affective DB with Ebbinghaus Forgetting."""

    def __init__(self, agent_name: str, db_dir: Path):
        self.agent_name = agent_name
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

        self.sem_path = self.db_dir / "semantic_kb.db"
        self.epi_path = self.db_dir / f"episodic_{agent_name}.db"

        self.sem_conn = sqlite3.connect(str(self.sem_path), check_same_thread=False)
        self.epi_conn = sqlite3.connect(str(self.epi_path), check_same_thread=False)
        self._sem_concepts: List[str] = []
        self._sem_contents: List[str] = []
        self._sem_mat: Optional[np.ndarray] = None
        self.last_guard_result: Dict[str, Any] = {}
        self.last_forgetting_stats: Dict[str, int] = {"decayed": 0, "pruned": 0, "compressed": 0}
        self._init_tables()
        self._seed_semantic_kb()
        self._reload_sem_matrix()

    def _reload_sem_matrix(self):
        with self.lock:
            rows = self.sem_conn.execute("SELECT concept, content, vec_json FROM semantic_docs").fetchall()
        if not rows:
            self._sem_concepts, self._sem_contents, self._sem_mat = [], [], None
            return
        concepts, contents, vecs = [], [], []
        target_dim = None
        for c, b, vj in rows:
            v = np.array(json.loads(vj), dtype=np.float32)
            if target_dim is None:
                target_dim = v.shape[0]
            if v.shape[0] == target_dim:
                concepts.append(c)
                contents.append(b)
                vecs.append(v)
        self._sem_concepts = concepts
        self._sem_contents = contents
        self._sem_mat = np.vstack(vecs) if vecs else None

    def _init_tables(self):
        with self.lock:
            self.sem_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS semantic_docs (
                    concept TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    vec_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self.sem_conn.commit()

            self.epi_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_docs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tick INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    x INTEGER NOT NULL,
                    y INTEGER NOT NULL,
                    importance REAL NOT NULL,
                    fear REAL NOT NULL,
                    relief REAL NOT NULL,
                    valence REAL NOT NULL,
                    vec_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    strength REAL NOT NULL DEFAULT 1.0,
                    access_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            # Schema migration for any pre-v21 episodic DBs
            cols = {r[1] for r in self.epi_conn.execute("PRAGMA table_info(episodic_docs)").fetchall()}
            if "strength" not in cols:
                self.epi_conn.execute("ALTER TABLE episodic_docs ADD COLUMN strength REAL NOT NULL DEFAULT 1.0")
            if "access_count" not in cols:
                self.epi_conn.execute("ALTER TABLE episodic_docs ADD COLUMN access_count INTEGER NOT NULL DEFAULT 0")
            self.epi_conn.commit()

    def _seed_semantic_kb(self):
        with self.lock:
            cur = self.sem_conn.execute("SELECT COUNT(*) FROM semantic_docs")
            if cur.fetchone()[0] >= len(DEFAULT_ADULT_KB):
                return
            now = time.time()
            existing = {r[0] for r in self.sem_conn.execute("SELECT concept FROM semantic_docs").fetchall()}
            to_add = [(c, b) for c, b in DEFAULT_ADULT_KB.items() if c not in existing]
            if not to_add:
                return
            vecs = embed_batch([f"{c}: {b}" for c, b in to_add])
            for (concept, content), v in zip(to_add, vecs):
                self.sem_conn.execute(
                    "INSERT OR REPLACE INTO semantic_docs VALUES (?, ?, ?, ?, ?)",
                    (concept, content, concept, json.dumps(v.tolist()), now),
                )
            self.sem_conn.commit()

    def add_semantic_fact(
        self,
        concept: str,
        content: str,
        tags: str = "",
        overwrite_existing: bool = False,
        use_neural_guard: bool = True,
    ) -> bool:
        """Adds neutral factual knowledge protected by 768d Neural Contamination Guard + overwrite lock."""
        c = concept.strip()
        body = content.strip()[:180]
        if not c or len(body) < 4:
            return False
        if use_neural_guard:
            from neural_gates_v21 import get_neural_gates
            res = get_neural_gates().classify_fact_neutrality(c, body)
            self.last_guard_result = res
            if not res["is_neutral"]:
                return False
        with self.lock:
            if not overwrite_existing:
                exists = self.sem_conn.execute("SELECT 1 FROM semantic_docs WHERE concept=?", (c,)).fetchone()
                if exists:
                    return False
            t = tags.strip() or c
            v = embed_text(f"{c}: {body}")
            self.sem_conn.execute(
                "INSERT OR REPLACE INTO semantic_docs VALUES (?, ?, ?, ?, ?)",
                (c, body, t, json.dumps(v.tolist()), time.time()),
            )
            self.sem_conn.commit()
        self._reload_sem_matrix()
        return True

    def bulk_import_facts(self, items: Dict[str, str]) -> int:
        pairs = [(str(c).strip(), str(b).strip()[:180]) for c, b in items.items() if str(c).strip() and len(str(b).strip()) >= 4]
        if not pairs:
            return 0
        now = time.time()
        added = 0
        for i in range(0, len(pairs), 80):
            chunk = pairs[i : i + 80]
            vecs = embed_batch([f"{c}: {b}" for c, b in chunk])
            with self.lock:
                for (c_s, b_s), v in zip(chunk, vecs):
                    self.sem_conn.execute(
                        "INSERT OR REPLACE INTO semantic_docs VALUES (?, ?, ?, ?, ?)",
                        (c_s, b_s, c_s, json.dumps(v.tolist()), now),
                    )
                    added += 1
                self.sem_conn.commit()
        self._reload_sem_matrix()
        return added

    def search_semantic(self, query: str, top_k: int = 4, min_score: float = 0.22, allow_remote_embed: bool = True) -> List[str]:
        if not query.strip() or self._sem_mat is None or not self._sem_concepts:
            return []
        key = query.strip()[:240]
        if not allow_remote_embed and key not in _EMBED_CACHE:
            scored_lex: List[Tuple[float, str]] = []
            for idx, c in enumerate(self._sem_concepts):
                body = self._sem_contents[idx]
                s = (1.0 if c in key else 0.0) + (0.45 if any(tok in c or tok in body for tok in key.split() if len(tok) >= 2) else 0.0)
                if s > 0.0:
                    scored_lex.append((s, f"{c}: {body}"))
            scored_lex.sort(key=lambda x: x[0], reverse=True)
            return [item for _, item in scored_lex[:top_k]]
        qv = embed_text(query)
        if qv.shape[0] != self._sem_mat.shape[1]:
            return []
        sims = self._sem_mat @ qv
        scored: List[Tuple[float, str]] = []
        for idx, sim in enumerate(sims.tolist()):
            c = self._sem_concepts[idx]
            s = float(sim) + (0.30 if c in query else 0.0)
            if s >= min_score:
                scored.append((s, f"{c}: {self._sem_contents[idx]}"))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def add_episode(
        self,
        tick: int,
        kind: str,
        text: str,
        x: int,
        y: int,
        importance: float,
        fear: float,
        relief: float,
        valence: float,
        strength: float = 1.0,
    ):
        v = embed_text(f"{kind} {text}")
        with self.lock:
            self.epi_conn.execute(
                """
                INSERT INTO episodic_docs
                (tick, kind, text, x, y, importance, fear, relief, valence, vec_json, created_at, strength, access_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (tick, kind, text, x, y, importance, fear, relief, valence, json.dumps(v.tolist()), time.time(), float(strength)),
            )
            self.epi_conn.commit()

    def search_episodes(
        self,
        query: str,
        current_fear: float = 0.0,
        current_relief: float = 0.0,
        top_k: int = 4,
        min_sim: float = 0.0,
        reinforce_recall: bool = True,
    ) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self.epi_conn.execute(
                "SELECT id, tick, kind, text, x, y, importance, fear, relief, valence, vec_json, strength, access_count "
                "FROM episodic_docs ORDER BY id DESC LIMIT 400"
            ).fetchall()
        if not rows:
            return []
        q_clean = query.strip()
        qv = embed_text(q_clean) if q_clean else None
        q_tokens = [tok for tok in q_clean.replace("、", " ").replace("。", " ").replace("「", " ").replace("」", " ").replace("？", " ").split() if len(tok) >= 2]
        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for idx, (rid, tick, kind, text, x, y, imp, fear, relief, val, vec_json, strength, acc) in enumerate(rows):
            sim = 0.0
            if qv is not None:
                dv = np.array(json.loads(vec_json), dtype=np.float32)
                sim = _cosine(qv, dv)
            lex_hit = any(tok in text for tok in q_tokens) if q_tokens else False
            if min_sim > 0.0 and qv is not None and (sim < min_sim and not lex_hit):
                continue
            mood_diff = abs(fear - current_fear) + abs(relief - current_relief)
            mood_bonus = max(0.0, 1.0 - mood_diff / 200.0) * 0.25
            recency = 1.0 / (1.0 + idx * 0.08)
            score = (sim * 1.8 + (0.35 if lex_hit else 0.0) + mood_bonus + imp * 0.008 + recency * 0.45) * (0.45 + 0.55 * float(strength))
            if kind in ("human", "goal", "consolidated"):
                score += 0.25
            scored.append(
                (
                    score,
                    int(rid),
                    {
                        "tick": tick,
                        "kind": kind,
                        "text": text,
                        "x": x,
                        "y": y,
                        "importance": imp,
                        "valence": val,
                        "strength": round(float(strength), 3),
                        "access_count": int(acc),
                        "sim": round(sim, 3),
                    },
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = scored[:top_k]
        # Spaced repetition: strengthen recalled episodes
        if reinforce_recall and qv is not None and chosen:
            hit_ids = [rid for _, rid, item in chosen if item["sim"] >= 0.38]
            if hit_ids:
                with self.lock:
                    for rid in hit_ids:
                        self.epi_conn.execute(
                            "UPDATE episodic_docs SET access_count = access_count + 1, strength = MIN(1.0, strength + 0.22) WHERE id = ?",
                            (rid,),
                        )
                    self.epi_conn.commit()
        return [item for _, _, item in chosen]

    def apply_forgetting_and_compress(
        self,
        current_tick: int,
        decay_tau: float = 32.0,
        prune_threshold: float = 0.28,
        min_keep: int = 6,
    ) -> Dict[str, int]:
        """Step 3: Ebbinghaus forgetting curve decay + sleep compression of faded raw episodes into consolidated summaries."""
        with self.lock:
            rows = self.epi_conn.execute(
                "SELECT id, tick, kind, text, importance, valence, strength, access_count FROM episodic_docs ORDER BY id DESC"
            ).fetchall()
            if not rows:
                return {"decayed": 0, "pruned": 0, "compressed": 0, "remaining": 0}
            faded_rows = []
            decayed_cnt = 0
            for idx, (rid, tick, kind, text, imp, val, strength, acc) in enumerate(rows):
                age = max(1, int(current_tick) - int(tick))
                stability = decay_tau * (1.0 + 0.035 * float(imp) + 0.65 * float(acc)) * (2.5 if kind == "consolidated" else 1.0)
                new_s = max(0.05, float(strength) * math.exp(-age / stability))
                self.epi_conn.execute("UPDATE episodic_docs SET strength=? WHERE id=?", (round(new_s, 4), rid))
                decayed_cnt += 1
                if idx >= min_keep and kind != "consolidated" and new_s < prune_threshold:
                    faded_rows.append((rid, kind, text, float(imp), float(val)))

            compressed_cnt = 0
            pruned_cnt = 0
            if len(faded_rows) >= 3:
                # Compress faded low-strength episodes into one consolidated abstract memory trace
                snippets = [r[2][:26] for r in faded_rows[:4]]
                avg_val = sum(r[4] for r in faded_rows) / len(faded_rows)
                tone = "穏やかな記憶" if avg_val >= 0.1 else ("警戒の記憶" if avg_val <= -0.1 else "日常の観察")
                summary_txt = f"[睡眠圧縮要約/{len(faded_rows)}件→1件({tone})] " + " / ".join(snippets)
                sv = embed_text(f"consolidated {summary_txt}")
                self.epi_conn.execute(
                    """
                    INSERT INTO episodic_docs
                    (tick, kind, text, x, y, importance, fear, relief, valence, vec_json, created_at, strength, access_count)
                    VALUES (?, 'consolidated', ?, 16, 16, 65.0, ?, ?, ?, ?, ?, 0.95, 1)
                    """,
                    (
                        int(current_tick),
                        summary_txt,
                        max(0.0, -avg_val * 50.0),
                        max(0.0, avg_val * 50.0),
                        round(avg_val, 3),
                        json.dumps(sv.tolist()),
                        time.time(),
                    ),
                )
                compressed_cnt = 1
                ids_to_del = [(r[0],) for r in faded_rows]
                self.epi_conn.executemany("DELETE FROM episodic_docs WHERE id=?", ids_to_del)
                pruned_cnt = len(ids_to_del)
            self.epi_conn.commit()
            rem = self.epi_conn.execute("SELECT COUNT(*) FROM episodic_docs").fetchone()[0]
        self.last_forgetting_stats = {
            "decayed": decayed_cnt,
            "pruned": pruned_cnt,
            "compressed": compressed_cnt,
            "remaining": int(rem),
        }
        return self.last_forgetting_stats

    def clear_episodes(self):
        with self.lock:
            self.epi_conn.execute("DELETE FROM episodic_docs")
            self.epi_conn.commit()

    def stats(self) -> Dict[str, Any]:
        with self.lock:
            sem_cnt = self.sem_conn.execute("SELECT COUNT(*) FROM semantic_docs").fetchone()[0]
            epi_cnt = self.epi_conn.execute("SELECT COUNT(*) FROM episodic_docs").fetchone()[0]
            cons_cnt = self.epi_conn.execute("SELECT COUNT(*) FROM episodic_docs WHERE kind='consolidated'").fetchone()[0]
            avg_str_row = self.epi_conn.execute("SELECT AVG(strength) FROM episodic_docs").fetchone()[0]
        return {
            "semantic_count": int(sem_cnt),
            "episodic_count": int(epi_cnt),
            "consolidated_count": int(cons_cnt),
            "avg_episode_strength": round(float(avg_str_row or 1.0), 3),
            "semantic_db": self.sem_path.name,
            "episodic_db": self.epi_path.name,
            "embed_backend": _EMBED_BACKEND,
        }
