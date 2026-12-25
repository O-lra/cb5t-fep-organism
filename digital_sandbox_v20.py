"""
Safe Open-Ended Digital Action Sandbox (v20):
Allows each artificial organism (A/B/C/D) to autonomously execute creative &
expressive digital actions strictly confined to its own sandbox folder:
1. compose_art: Generates procedural SVG art driven by internal emotions, latent mu, & aesthetics.
2. write_diary: Appends reflective Markdown diary entries to diary_<name>.md.
3. compose_melody: Composes a 6-note musical motif (Hz + tempo) playable via Web Audio.
4. invent_skill: Registers a newly synthesized digital expression skill into its causal graph.
"""

from __future__ import annotations
import math
import time
from pathlib import Path
from typing import Any, Dict, List


class DigitalActionSandboxV20:
    def __init__(self, agent_name: str, mem_root: Path):
        self.agent_name = agent_name
        self.out_dir = Path(mem_root) / f"creations_{agent_name}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.diary_path = self.out_dir / f"diary_{agent_name}.md"
        self.history: List[Dict[str, Any]] = []
        self.last_svg: str = ""
        self.last_melody: Dict[str, Any] = {"notes_hz": [], "tempo_ms": 280, "mood": "静寂"}

    def compose_art(self, tick: int, emotions: Dict[str, float], higher_drives: Dict[str, float], latent_mu: List[float], motif: str) -> Dict[str, Any]:
        fear = float(emotions.get("fear", 0.0))
        relief = float(emotions.get("relief", 0.0))
        aes = float(higher_drives.get("aesthetics", 50.0))
        cre = float(higher_drives.get("creativity", 50.0))

        # Palette emerges from emotional valence & aesthetic preference
        if relief >= fear:
            bg, c1, c2 = "#091324", "#38bdf8", "#34d399"
        else:
            bg, c1, c2 = "#1a0b14", "#fb7185", "#f59e0b"

        shapes: List[str] = [f'<rect width="160" height="100" fill="{bg}" rx="8"/>']
        mu = (list(latent_mu) + [0.2] * 12)[:12]
        for i in range(6):
            cx = 20 + int((abs(math.sin(mu[i] * 3.1 + i)) * 120))
            cy = 15 + int((abs(math.cos(mu[i + 6] * 2.7 + i)) * 70))
            r = 6 + int((aes / 100.0) * 14 + abs(mu[i]) * 8)
            col = c1 if i % 2 == 0 else c2
            op = round(0.28 + (cre / 100.0) * 0.45, 2)
            shapes.append(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{col}" fill-opacity="{op}"/>')
        # Expressive connecting wave
        pts = " ".join(
            f"{12 + i*26},{50 + int(math.sin(mu[i]*4 + tick*0.1)*(15 + fear*0.2))}"
            for i in range(6)
        )
        shapes.append(f'<polyline points="{pts}" fill="none" stroke="#e2e8f0" stroke-width="1.5" stroke-opacity="0.7"/>')
        shapes.append(f'<text x="8" y="93" fill="#cbd5e1" font-size="8" font-family="monospace">{self.agent_name}#{tick} {motif[:10]}</text>')
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 160 100" width="160" height="100">{"".join(shapes)}</svg>'

        fpath = self.out_dir / f"art_{self.agent_name}_t{tick}.svg"
        fpath.write_text(svg, encoding="utf-8")
        self.last_svg = svg
        rec = {
            "kind": "compose_art",
            "tick": tick,
            "summary": f"抽象アート「{motif}」を描いて保存した ({fpath.name})",
            "file": str(fpath),
            "svg": svg,
        }
        self.history.insert(0, {k: v for k, v in rec.items() if k != "svg"})
        self.history = self.history[:12]
        return rec

    def write_diary(self, tick: int, life_stage: str, narrative: str, motif: str, conflict: float, pride: float) -> Dict[str, Any]:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        entry = (
            f"### [{ts}] #{tick} ({life_stage} / 対象: {motif})\n"
            f"- 心の揺れ(葛藤): {conflict:.0f}% / プライド・誇り: {pride:.0f}%\n"
            f"- 内省: {narrative}\n\n"
        )
        with self.diary_path.open("a", encoding="utf-8") as f:
            f.write(entry)
        rec = {
            "kind": "write_diary",
            "tick": tick,
            "summary": f"日記メモを書き残した（{motif}・葛藤{conflict:.0f}%）",
            "file": str(self.diary_path),
            "excerpt": entry.strip()[:160],
        }
        self.history.insert(0, rec)
        self.history = self.history[:12]
        return rec

    def compose_melody(self, tick: int, emotions: Dict[str, float], creativity: float) -> Dict[str, Any]:
        relief = float(emotions.get("relief", 0.0))
        fear = float(emotions.get("fear", 0.0))
        # Pentatonic peaceful scale vs minor tense scale
        scale = [261.6, 293.7, 329.6, 392.0, 440.0, 523.3] if relief >= fear else [220.0, 246.9, 261.6, 311.1, 329.6, 392.0]
        notes = [round(scale[(tick + i * (2 if creativity > 55 else 1)) % len(scale)], 1) for i in range(6)]
        tempo = 300 if relief >= fear else 210
        mood = "穏やかな和音" if relief >= fear else "緊張した響き"
        self.last_melody = {"notes_hz": notes, "tempo_ms": tempo, "mood": mood, "tick": tick}
        rec = {
            "kind": "compose_melody",
            "tick": tick,
            "summary": f"6音メロディ({mood})を作曲した",
            "melody": self.last_melody,
        }
        self.history.insert(0, rec)
        self.history = self.history[:12]
        return rec
