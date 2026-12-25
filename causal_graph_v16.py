"""
Multi-Step Causal Transition Graph & True Counterfactual Simulation (v21 - Step 2):
Upgrades the 1-step SQLite table to a genuine multi-step transition graph:
  S_from --(action)--> S_to : (count, avg_d_relief, avg_d_fear, avg_d_vfe)
Supports:
  - 2-to-3-step discounted forward graph rollouts (`plan_multistep_chain`)
  - True counterfactual regret simulation (`compute_counterfactual_regret`) comparing
    what actually happened against alternative 2-step causal chains from the same state!
  - Reusable continuous 3-step micro-skills & cultural peer transfer.
"""

from __future__ import annotations
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class DynamicCausalGraphV16:
    def __init__(self, agent_name: str, db_dir: Path):
        self.agent_name = agent_name
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.db_path = self.db_dir / f"causal_graph_{agent_name}.db"
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_tables()

    def _init_tables(self):
        with self.lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS causal_edges (
                    context TEXT NOT NULL,
                    action TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    avg_d_relief REAL NOT NULL,
                    avg_d_fear REAL NOT NULL,
                    avg_d_vfe REAL NOT NULL,
                    last_tick INTEGER NOT NULL,
                    PRIMARY KEY (context, action)
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS causal_transitions (
                    state_from TEXT NOT NULL,
                    action TEXT NOT NULL,
                    state_to TEXT NOT NULL,
                    count INTEGER NOT NULL,
                    avg_d_relief REAL NOT NULL,
                    avg_d_fear REAL NOT NULL,
                    avg_d_vfe REAL NOT NULL,
                    last_tick INTEGER NOT NULL,
                    PRIMARY KEY (state_from, action, state_to)
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS counterfactual_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tick INTEGER NOT NULL,
                    state_from TEXT NOT NULL,
                    actual_action TEXT NOT NULL,
                    alt_action TEXT NOT NULL,
                    regret REAL NOT NULL,
                    summary TEXT NOT NULL
                )
                """
            )
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learned_skills (
                    skill_id TEXT PRIMARY KEY,
                    context TEXT NOT NULL,
                    action_vec_json TEXT NOT NULL,
                    utility REAL NOT NULL,
                    uses INTEGER NOT NULL
                )
                """
            )
            self.conn.commit()

    def record_transition(
        self,
        tick: int,
        context: str,
        action_label: str,
        d_relief: float,
        d_fear: float,
        d_vfe: float,
        next_context: Optional[str] = None,
    ) -> Optional[str]:
        ctx = context.strip()[:24]
        act = action_label.strip()[:24]
        nxt = (next_context or context).strip()[:24]
        if not ctx or not act:
            return None
        revision_note: Optional[str] = None
        with self.lock:
            row = self.conn.execute(
                "SELECT count, avg_d_relief, avg_d_fear, avg_d_vfe FROM causal_edges WHERE context=? AND action=?",
                (ctx, act),
            ).fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO causal_edges VALUES (?, ?, 1, ?, ?, ?, ?)",
                    (ctx, act, float(d_relief), float(d_fear), float(d_vfe), int(tick)),
                )
            else:
                cnt, old_r, old_f, old_v = row
                old_net = old_r - old_f
                lr = 0.30 if cnt >= 2 else 0.50
                new_r = (1.0 - lr) * old_r + lr * float(d_relief)
                new_f = (1.0 - lr) * old_f + lr * float(d_fear)
                new_v = (1.0 - lr) * old_v + lr * float(d_vfe)
                new_net = new_r - new_f
                if cnt >= 2 and ((old_net <= -0.5 and new_net >= 0.5) or (old_net >= 0.5 and new_net <= -0.5)):
                    revision_note = f"#{tick}: 因果反転を発見「{ctx}×{act}」(純情動 {old_net:+.1f}→{new_net:+.1f})"
                self.conn.execute(
                    """
                    UPDATE causal_edges
                    SET count=?, avg_d_relief=?, avg_d_fear=?, avg_d_vfe=?, last_tick=?
                    WHERE context=? AND action=?
                    """,
                    (cnt + 1, new_r, new_f, new_v, int(tick), ctx, act),
                )

            # Update multi-step state transition graph: state_from --(action)--> state_to
            trow = self.conn.execute(
                "SELECT count, avg_d_relief, avg_d_fear, avg_d_vfe FROM causal_transitions WHERE state_from=? AND action=? AND state_to=?",
                (ctx, act, nxt),
            ).fetchone()
            if trow is None:
                self.conn.execute(
                    "INSERT INTO causal_transitions VALUES (?, ?, ?, 1, ?, ?, ?, ?)",
                    (ctx, act, nxt, float(d_relief), float(d_fear), float(d_vfe), int(tick)),
                )
            else:
                tcnt, tr, tf, tv = trow
                tlr = 0.30 if tcnt >= 2 else 0.50
                self.conn.execute(
                    """
                    UPDATE causal_transitions
                    SET count=?, avg_d_relief=?, avg_d_fear=?, avg_d_vfe=?, last_tick=?
                    WHERE state_from=? AND action=? AND state_to=?
                    """,
                    (
                        tcnt + 1,
                        (1.0 - tlr) * tr + tlr * float(d_relief),
                        (1.0 - tlr) * tf + tlr * float(d_fear),
                        (1.0 - tlr) * tv + tlr * float(d_vfe),
                        int(tick),
                        ctx,
                        act,
                        nxt,
                    ),
                )
            self.conn.commit()
        return revision_note

    def _load_graph_adj(self) -> Dict[str, List[Tuple[str, str, int, float]]]:
        """Returns adjacency dict: state_from -> [(action, state_to, count, immediate_reward)]."""
        with self.lock:
            rows = self.conn.execute(
                "SELECT state_from, action, state_to, count, avg_d_relief, avg_d_fear, avg_d_vfe FROM causal_transitions"
            ).fetchall()
        adj: Dict[str, List[Tuple[str, str, int, float]]] = {}
        for sf, act, st, cnt, dr, df, dv in rows:
            rew = float(dr) - float(df) - max(0.0, float(dv)) * 0.15
            adj.setdefault(sf, []).append((act, st, int(cnt), rew))
        return adj

    def plan_multistep_chain(self, start_state: str, max_depth: int = 3, gamma: float = 0.80) -> Dict[str, Any]:
        """True multi-step discounted forward graph search over learned S_t --(a)--> S_{t+1} transitions."""
        sf = start_state.strip()[:24]
        adj = self._load_graph_adj()
        if sf not in adj:
            return {"best_action": None, "best_value": 0.0, "best_chain": "", "action_values": {}}

        def _q_value(state: str, depth: int, visited: Tuple[str, ...]) -> Tuple[float, List[str]]:
            if depth <= 0 or state not in adj:
                return 0.0, [state]
            # Group outgoing transitions by action to compute expected value over stochastic next states
            by_act: Dict[str, List[Tuple[str, int, float]]] = {}
            for act, nxt, cnt, rew in adj[state]:
                by_act.setdefault(act, []).append((nxt, cnt, rew))
            best_v = -1e9
            best_path = [state]
            for act, outs in by_act.items():
                tot_cnt = sum(c for _, c, _ in outs) or 1
                exp_v = 0.0
                top_nxt = max(outs, key=lambda x: x[1])[0]
                top_sub_path = [top_nxt]
                for nxt, cnt, rew in outs:
                    p = cnt / tot_cnt
                    sub_v, sub_path = (0.0, [nxt]) if nxt in visited else _q_value(nxt, depth - 1, visited + (nxt,))
                    exp_v += p * (rew + gamma * sub_v)
                    if nxt == top_nxt:
                        top_sub_path = sub_path
                if exp_v > best_v:
                    best_v = exp_v
                    best_path = [f"{state} --({act})-->"] + top_sub_path
            return best_v, best_path

        # Evaluate each candidate first action from start_state
        by_act: Dict[str, List[Tuple[str, int, float]]] = {}
        for act, nxt, cnt, rew in adj[sf]:
            by_act.setdefault(act, []).append((nxt, cnt, rew))

        action_values: Dict[str, float] = {}
        action_chains: Dict[str, str] = {}
        for act, outs in by_act.items():
            tot_cnt = sum(c for _, c, _ in outs) or 1
            exp_v = 0.0
            top_nxt = max(outs, key=lambda x: x[1])[0]
            top_path = [top_nxt]
            for nxt, cnt, rew in outs:
                p = cnt / tot_cnt
                sub_v, sub_path = _q_value(nxt, max_depth - 1, (sf, nxt))
                exp_v += p * (rew + gamma * sub_v)
                if nxt == top_nxt:
                    top_path = sub_path
            action_values[act] = round(exp_v, 2)
            action_chains[act] = " ".join([f"{sf} --({act})-->"] + top_path)

        best_act = max(action_values.items(), key=lambda kv: kv[1])[0]
        return {
            "best_action": best_act,
            "best_value": action_values[best_act],
            "best_chain": action_chains[best_act],
            "action_values": action_values,
        }

    def compute_counterfactual_regret(
        self,
        tick: int,
        state_from: str,
        actual_action: str,
        actual_net_affect: float,
        min_regret: float = 2.5,
    ) -> Optional[Dict[str, Any]]:
        """True Counterfactual Simulation: compares actual outcome against multi-step alternative chains."""
        plan = self.plan_multistep_chain(state_from, max_depth=2, gamma=0.80)
        avals = plan.get("action_values", {})
        alts = {a: v for a, v in avals.items() if a != actual_action}
        if not alts:
            return None
        best_alt, best_alt_v = max(alts.items(), key=lambda kv: kv[1])
        regret = round(float(best_alt_v) - float(actual_net_affect), 2)
        if regret < min_regret:
            return None
        summary = (
            f"#{tick} 反実仮想: 「{state_from}」で「{actual_action}」({actual_net_affect:+.1f})ではなく"
            f"「{best_alt}」を選んでいれば2手先期待値が {best_alt_v:+.1f} (後悔+{regret:.1f}) だった"
        )
        with self.lock:
            self.conn.execute(
                "INSERT INTO counterfactual_logs (tick, state_from, actual_action, alt_action, regret, summary) VALUES (?, ?, ?, ?, ?, ?)",
                (int(tick), state_from[:24], actual_action[:24], best_alt[:24], regret, summary),
            )
            self.conn.commit()
        return {"alt_action": best_alt, "alt_value": best_alt_v, "regret": regret, "summary": summary}

    def get_recent_counterfactuals(self, limit: int = 4) -> List[str]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT summary FROM counterfactual_logs ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [r[0] for r in rows]

    def get_emergent_rules(self, limit: int = 6) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT context, action, count, avg_d_relief, avg_d_fear, avg_d_vfe FROM causal_edges ORDER BY count DESC, last_tick DESC LIMIT 40"
            ).fetchall()
        rules: List[Dict[str, Any]] = []
        for ctx, act, cnt, dr, df, dv in rows:
            conf = round(cnt / (cnt + 2.0), 2)
            net = dr - df
            if net >= 2.0:
                effect = f"安堵が増えやすい(Δ安堵{dr:+.1f}, Δ恐怖{df:+.1f})"
                kind = "empirical_positive"
            elif net <= -2.0:
                effect = f"緊張・警戒が高まりやすい(Δ恐怖{df:+.1f}, Δ安堵{dr:+.1f})"
                kind = "empirical_caution"
            elif dv <= -1.5:
                effect = f"予測誤差が下がり理解が進む(ΔVFE{dv:+.1f})"
                kind = "empirical_epistemic"
            else:
                effect = f"状態が安定しやすい(ΔVFE{dv:+.1f})"
                kind = "empirical_neutral"
            rules.append(
                {
                    "rule": f"経験則:「{ctx}」に対して「{act}」を行うと{effect} (n={cnt})",
                    "confidence": conf,
                    "kind": kind,
                    "context": ctx,
                    "action": act,
                    "net_affect": round(net, 2),
                }
            )
        rules.sort(key=lambda r: r["confidence"] * (abs(r["net_affect"]) + 1.0), reverse=True)
        return rules[:limit]

    def get_curiosity_target(self) -> Optional[str]:
        with self.lock:
            row = self.conn.execute(
                "SELECT context, action, count, avg_d_vfe FROM causal_edges WHERE count <= 2 OR avg_d_vfe > 2.0 ORDER BY avg_d_vfe DESC, count ASC LIMIT 1"
            ).fetchone()
        if not row:
            return None
        ctx, act, cnt, dv = row
        return f"「{ctx}」で「{act}」した結果を確かめる(n={cnt})"

    def register_skill(self, context: str, action_vec: List[float], utility: float):
        ctx = context.strip()[:20]
        if not ctx or utility < 0.25:
            return
        sid = f"skill_{ctx}"
        with self.lock:
            row = self.conn.execute("SELECT utility, uses FROM learned_skills WHERE skill_id=?", (sid,)).fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO learned_skills VALUES (?, ?, ?, ?, 1)",
                    (sid, ctx, json.dumps([round(float(x), 3) for x in action_vec]), round(float(utility), 3)),
                )
            else:
                old_u, uses = row
                if utility >= old_u * 0.9:
                    self.conn.execute(
                        "UPDATE learned_skills SET action_vec_json=?, utility=?, uses=? WHERE skill_id=?",
                        (json.dumps([round(float(x), 3) for x in action_vec]), round(0.7 * old_u + 0.3 * float(utility), 3), uses + 1, sid),
                    )
            self.conn.commit()

    def get_skills(self, limit: int = 6) -> List[Dict[str, Any]]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT skill_id, context, action_vec_json, utility, uses FROM learned_skills ORDER BY utility DESC, uses DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {"id": sid, "context": ctx, "action_vec": json.loads(avec), "utility": util, "uses": uses}
            for sid, ctx, avec, util, uses in rows
        ]

    def clear_all(self):
        with self.lock:
            self.conn.execute("DELETE FROM causal_edges")
            self.conn.execute("DELETE FROM causal_transitions")
            self.conn.execute("DELETE FROM counterfactual_logs")
            self.conn.execute("DELETE FROM learned_skills")
            self.conn.commit()

    def stats(self) -> Dict[str, int]:
        with self.lock:
            ec = self.conn.execute("SELECT COUNT(*) FROM causal_edges").fetchone()[0]
            tc = self.conn.execute("SELECT COUNT(*) FROM causal_transitions").fetchone()[0]
            cf = self.conn.execute("SELECT COUNT(*) FROM counterfactual_logs").fetchone()[0]
            sc = self.conn.execute("SELECT COUNT(*) FROM learned_skills").fetchone()[0]
        return {"causal_edges": int(ec), "transitions": int(tc), "counterfactuals": int(cf), "skills": int(sc)}
