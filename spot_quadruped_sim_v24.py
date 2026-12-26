"""
Meu v24: Spot-Style Quadruped Peripheral Simulator & Spatial Prediction-Error Grounding Core
Architecture Principle (Motor-Agnostic Brain Core vs Peripheral Spinal/Cerebellar Driver):
  - The cognitive core NEVER sees servo RPMs, PWM pulses, or 12-joint leg kinematics.
  - The cognitive core emits ONLY desired spatial displacement / posture (dx_hat, dy_hat, yaw_rate, crouch).
  - The peripheral Spot quadruped controller executes 4-leg trotting gait, body suspension,
    and 3D rigid-body collision physics, and returns ONLY spatial sensor feedback:
      * predicted_pos_3d (p_hat_{t+1}) vs actual_pos_3d (p_{t+1})
      * spatial_error_vec = p_{t+1} - p_hat_{t+1}
      * spatial_vfe = ||p_{t+1} - p_hat_{t+1}||_2  <-- Pure bodily prediction error!
  - From spatial_vfe alone (even in pitch darkness with Camera OFF), the core builds an
    internal 16x16 spatial obstacle/boundary map and routes around unseen obstacles while
    feeding sudden spatial shocks directly into v23's 3-layer cortical microcircuit.
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


@dataclass
class BoxObstacle3D:
    name: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: float
    climbable: bool = False


DEFAULT_OBSTACLES: List[BoxObstacle3D] = [
    BoxObstacle3D("center_wall", -0.35, 0.35, -1.60, 1.40, 0.85, climbable=False),
    BoxObstacle3D("side_box", 1.35, 2.45, 0.95, 2.05, 0.65, climbable=False),
    BoxObstacle3D("low_ramp", -2.55, -1.45, -2.35, -1.35, 0.22, climbable=True),
]


class SpatialGroundingCoreV24:
    """
    Core-side spatial prediction-error mapper (16x16 grid over [-4, 4] x [-4, 4] m).
    Knows ZERO about legs, servos, or CAD — learns obstacles & self-boundary purely from
    spatial_error = actual_pos - predicted_pos!
    """

    def __init__(self, grid_size: int = 16, world_half: float = 4.0):
        self.grid_size = int(grid_size)
        self.world_half = float(world_half)
        self.obstacle_belief = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.visited_count = np.zeros((self.grid_size, self.grid_size), dtype=np.float32)
        self.recent_errors: List[float] = []
        self.total_collisions: int = 0
        self.last_spatial_vfe: float = 0.0
        self.last_error_vec: Tuple[float, float, float] = (0.0, 0.0, 0.0)
        # Online motor-agnostic stride gain adaptation (separates slippery terrain drag from solid wall contact!)
        self.stride_gain_est: float = 1.0

    def reset(self) -> None:
        self.obstacle_belief.fill(0.0)
        self.visited_count.fill(0.0)
        self.recent_errors.clear()
        self.total_collisions = 0
        self.last_spatial_vfe = 0.0
        self.last_error_vec = (0.0, 0.0, 0.0)
        self.stride_gain_est = 1.0

    def _xy_to_cell(self, x: float, y: float) -> Tuple[int, int]:
        u = (x + self.world_half) / (2.0 * self.world_half)
        v = (y + self.world_half) / (2.0 * self.world_half)
        ix = int(np.clip(u * self.grid_size, 0, self.grid_size - 1))
        iy = int(np.clip(v * self.grid_size, 0, self.grid_size - 1))
        return ix, iy

    def _cell_to_xy(self, ix: int, iy: int) -> Tuple[float, float]:
        step = (2.0 * self.world_half) / self.grid_size
        return (-self.world_half + (ix + 0.5) * step, -self.world_half + (iy + 0.5) * step)

    def observe_spatial_feedback(
        self,
        pred_pos: Tuple[float, float, float],
        actual_pos: Tuple[float, float, float],
        contact: bool,
        prev_pos: Optional[Tuple[float, float, float]] = None,
    ) -> Dict[str, Any]:
        # Scale core's internal displacement expectation by learned stride_gain_est when prev_pos is known
        if prev_pos is not None:
            dx_nom = float(pred_pos[0] - prev_pos[0])
            dy_nom = float(pred_pos[1] - prev_pos[1])
            adj_pred = (prev_pos[0] + dx_nom * self.stride_gain_est, prev_pos[1] + dy_nom * self.stride_gain_est, pred_pos[2])
        else:
            dx_nom, dy_nom = 0.0, 0.0
            adj_pred = pred_pos

        ex = float(actual_pos[0] - adj_pred[0])
        ey = float(actual_pos[1] - adj_pred[1])
        ez = float(actual_pos[2] - adj_pred[2])
        vfe_space = math.sqrt(ex * ex + ey * ey + 0.5 * ez * ez)

        self.last_spatial_vfe = round(vfe_space, 4)
        self.last_error_vec = (round(ex, 4), round(ey, 4), round(ez, 4))
        self.recent_errors.append(vfe_space)
        if len(self.recent_errors) > 50:
            self.recent_errors.pop(0)

        ax, ay = self._xy_to_cell(actual_pos[0], actual_pos[1])
        self.visited_count[ay, ax] += 1.0
        self.obstacle_belief[ay, ax] = max(0.0, float(self.obstacle_belief[ay, ax]) - 0.14)

        # Separate SOLID OBSTACLE CONTACT vs CONTINUOUS TERRAIN DRAG (prevents phantom walls on slippery floor!)
        if contact or vfe_space > 0.16:
            self.total_collisions += 1
            px, py = self._xy_to_cell(pred_pos[0], pred_pos[1])
            self.obstacle_belief[py, px] = min(1.0, float(self.obstacle_belief[py, px]) + min(0.60, 0.30 + vfe_space * 1.4))
            if abs(ex) > 0.02 or abs(ey) > 0.02:
                bx = pred_pos[0] - np.sign(ex) * 0.22
                by = pred_pos[1] - np.sign(ey) * 0.22
                bix, biy = self._xy_to_cell(float(bx), float(by))
                self.obstacle_belief[biy, bix] = min(1.0, float(self.obstacle_belief[biy, bix]) + 0.28)
        elif prev_pos is not None:
            nom_dist = math.hypot(dx_nom, dy_nom)
            act_dist = math.hypot(actual_pos[0] - prev_pos[0], actual_pos[1] - prev_pos[1])
            if nom_dist > 0.05:
                obs_ratio = float(np.clip(act_dist / nom_dist, 0.35, 1.35))
                # Online FEP gain adaptation (EMA lr=0.22)
                self.stride_gain_est = round(0.78 * self.stride_gain_est + 0.22 * obs_ratio, 4)

        discovered_cells = int(np.sum(self.obstacle_belief >= 0.35))
        return {
            "spatial_vfe": self.last_spatial_vfe,
            "error_vec": list(self.last_error_vec),
            "contact": bool(contact),
            "stride_gain_est": round(self.stride_gain_est, 3),
            "discovered_obstacle_cells": discovered_cells,
            "total_collisions": self.total_collisions,
        }

    def avoidance_vector(
        self,
        x: float,
        y: float,
        radius: float = 1.45,
        intent_xy: Optional[Tuple[float, float]] = None,
    ) -> Tuple[float, float]:
        """
        Compute smooth spatial repulsion + tangent wall-sliding vector purely from
        the learned Spatial-VFE obstacle map (prevents head-on oscillation!).
        """
        rx, ry = 0.0, 0.0
        ys, xs = np.where(self.obstacle_belief >= 0.25)
        for iy, ix in zip(ys, xs):
            cx, cy = self._cell_to_xy(int(ix), int(iy))
            dx, dy = x - cx, y - cy
            dist = math.hypot(dx, dy)
            if 0.05 < dist < radius:
                w = float(self.obstacle_belief[iy, ix]) * ((radius - dist) / radius) ** 2
                rx += (dx / dist) * w
                ry += (dy / dist) * w

        # Add tangent sliding deflection when radial repulsion opposes intended motion
        rn = math.hypot(rx, ry)
        if rn > 0.08 and intent_xy is not None:
            ivx, ivy = float(intent_xy[0]), float(intent_xy[1])
            inorm = math.hypot(ivx, ivy)
            if inorm > 0.05:
                nx, ny = rx / rn, ry / rn
                dot = (ivx * nx + ivy * ny) / inorm
                if dot < -0.15:
                    # Choose tangent direction (+90 deg or -90 deg) aligned with intent (or y >= 0 tie-break around wall)
                    t1x, t1y = -ny, nx
                    t2x, t2y = ny, -nx
                    s1 = t1x * ivx + t1y * ivy + (0.18 if t1y > 0 else -0.18)
                    s2 = t2x * ivx + t2y * ivy + (0.18 if t2y > 0 else -0.18)
                    tx, ty = (t1x, t1y) if s1 >= s2 else (t2x, t2y)
                    slide_w = min(1.0, rn) * 0.95
                    rx += tx * slide_w
                    ry += ty * slide_w

        norm = math.hypot(rx, ry)
        if norm > 1.25:
            rx, ry = rx / norm * 1.25, ry / norm * 1.25
        return round(rx, 4), round(ry, 4)

    def map_precision_against(self, obstacles: List[BoxObstacle3D], margin: float = 0.55) -> float:
        """Measure fraction of discovered obstacle cells that genuinely lie on/near a physical wall or box."""
        ys, xs = np.where(self.obstacle_belief >= 0.35)
        if len(xs) == 0:
            return 0.0
        lim = self.world_half - 0.55
        hits = 0
        for iy, ix in zip(ys, xs):
            cx, cy = self._cell_to_xy(int(ix), int(iy))
            near_solid = abs(cx) >= lim or abs(cy) >= lim
            if not near_solid:
                for ob in obstacles:
                    if ob.climbable:
                        continue
                    if (ob.x_min - margin <= cx <= ob.x_max + margin) and (ob.y_min - margin <= cy <= ob.y_max + margin):
                        near_solid = True
                        break
            if near_solid:
                hits += 1
        return round(hits / len(xs), 3)


class SpotQuadrupedPeripheralV24:
    """
    Peripheral Spot-style 4-legged robot physics & gait driver.
    Hides all 12-DOF leg kinematics, diagonal trot phase, and collision physics from the cognitive core.
    """

    def __init__(
        self,
        world_half: float = 4.0,
        body_radius: float = 0.38,
        stride_scale: float = 0.28,
        terrain_drag: float = 0.0,
        obstacles: Optional[List[BoxObstacle3D]] = None,
    ):
        self.world_half = float(world_half)
        self.body_radius = float(body_radius)
        self.stride_scale = float(stride_scale)
        self.terrain_drag = float(terrain_drag)  # 0.0 = normal, 0.35 = slippery/heavy friction test!
        self.obstacles = list(obstacles) if obstacles is not None else list(DEFAULT_OBSTACLES)

        self.charge_pad = (-2.85, 2.55, 0.0)
        self.partner_pos = (2.65, -1.85, 0.0)

        # Body state in 3D meters
        self.x: float = 2.0
        self.y: float = -1.2
        self.z: float = 0.48
        self.yaw: float = math.pi  # facing left toward arena center
        self.pitch_deg: float = 0.0
        self.roll_deg: float = 0.0
        self.gait_phase: float = 0.0
        self.crouch_01: float = 0.0
        self.dark_mode: bool = False  # Camera OFF (blind spatial-VFE test!)
        self.pending_push: Tuple[float, float] = (0.0, 0.0)
        self.last_pred_pos: Tuple[float, float, float] = (self.x, self.y, self.z)
        self.last_actual_pos: Tuple[float, float, float] = (self.x, self.y, self.z)
        self.last_contact: bool = False

    def reset(self, x: float = 2.0, y: float = -1.2) -> None:
        self.x, self.y, self.z = float(x), float(y), 0.48
        self.yaw = math.pi
        self.pitch_deg = 0.0
        self.roll_deg = 0.0
        self.gait_phase = 0.0
        self.crouch_01 = 0.0
        self.pending_push = (0.0, 0.0)
        self.last_pred_pos = (self.x, self.y, self.z)
        self.last_actual_pos = (self.x, self.y, self.z)
        self.last_contact = False

    def inject_external_push(self, px: float = -0.45, py: float = 0.30) -> None:
        """Simulate an unexpected physical disturbance/shove (creates pure bodily spatial prediction error!)."""
        self.pending_push = (float(px), float(py))

    def _terrain_height_at(self, x: float, y: float) -> float:
        h = 0.0
        for ob in self.obstacles:
            if ob.climbable and (ob.x_min <= x <= ob.x_max) and (ob.y_min <= y <= ob.y_max):
                h = max(h, ob.height)
        return h

    def _collides_solid(self, x: float, y: float) -> bool:
        lim = self.world_half - self.body_radius
        if abs(x) > lim or abs(y) > lim:
            return True
        r = self.body_radius
        for ob in self.obstacles:
            if ob.climbable:
                continue
            if (ob.x_min - r <= x <= ob.x_max + r) and (ob.y_min - r <= y <= ob.y_max + r):
                return True
        return False

    def _compute_feet_3d(self, speed_01: float) -> Dict[str, List[float]]:
        """Internal peripheral 4-leg Spot diagonal trot kinematics (never sent to cognitive core!)."""
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        # Hip offsets in body frame (length=0.62m, width=0.36m)
        hips = {
            "FL": (0.31, 0.18, 0.0),
            "FR": (0.31, -0.18, math.pi),
            "RL": (-0.31, 0.18, math.pi),
            "RR": (-0.31, -0.18, 0.0),
        }
        feet: Dict[str, List[float]] = {}
        ground_z = self._terrain_height_at(self.x, self.y)
        for name, (hx, hy, ph_off) in hips.items():
            ph = self.gait_phase + ph_off
            swing = max(0.0, math.sin(ph)) * speed_01
            stride_x = math.cos(ph) * 0.14 * speed_01
            fx_b = hx + stride_x
            fy_b = hy
            wx = self.x + fx_b * cy - fy_b * sy
            wy = self.y + fx_b * sy + fy_b * cy
            wz = ground_z + swing * 0.11
            feet[name] = [round(wx, 3), round(wy, 3), round(wz, 3)]
        return feet

    def step_physics(
        self,
        vx_cmd: float,
        vy_cmd: float,
        crouch_01: float = 0.0,
    ) -> Dict[str, Any]:
        """
        Execute one quadruped physics tick from core's spatial velocity intent (vx_cmd, vy_cmd).
        Returns ONLY spatial sensor feedback (pred vs actual position) to the cognitive core.
        """
        vx = float(np.clip(vx_cmd, -1.0, 1.0))
        vy = float(np.clip(vy_cmd, -1.0, 1.0))
        self.crouch_01 = float(np.clip(crouch_01, 0.0, 1.0))

        # Core's spatial prediction (assuming nominal unimpeded stride)
        dx_hat = vx * self.stride_scale
        dy_hat = vy * self.stride_scale
        base_z_hat = self._terrain_height_at(self.x, self.y) + (0.48 - 0.16 * self.crouch_01)
        pred_pos = (self.x + dx_hat, self.y + dy_hat, base_z_hat)

        # Actual peripheral execution (includes terrain drag + unexpected external push + rigid-body collisions)
        eff_scale = self.stride_scale * (1.0 - self.terrain_drag)
        push_x, push_y = self.pending_push
        self.pending_push = (0.0, 0.0)
        had_push = (abs(push_x) > 1e-4 or abs(push_y) > 1e-4)

        cand_x = self.x + vx * eff_scale + push_x
        cand_y = self.y + vy * eff_scale + push_y
        contact = had_push

        # Separate axis sliding resolution for realistic wall contact
        if not self._collides_solid(cand_x, cand_y):
            nx, ny = cand_x, cand_y
        else:
            contact = True
            if not self._collides_solid(cand_x, self.y):
                nx, ny = cand_x, self.y
            elif not self._collides_solid(self.x, cand_y):
                nx, ny = self.x, cand_y
            else:
                nx, ny = self.x, self.y

        # Update heading smoothly toward velocity when moving
        spd = math.hypot(nx - self.x, ny - self.y)
        if spd > 0.03:
            target_yaw = math.atan2(ny - self.y, nx - self.x)
            diff = (target_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
            self.yaw += 0.35 * diff
            self.gait_phase = (self.gait_phase + 0.95 + spd * 2.4) % (2.0 * math.pi)
        else:
            self.gait_phase = (self.gait_phase + 0.08) % (2.0 * math.pi)

        old_g = self._terrain_height_at(self.x, self.y)
        new_g = self._terrain_height_at(nx, ny)
        self.x, self.y = nx, ny
        self.z = new_g + (0.48 - 0.16 * self.crouch_01)
        self.pitch_deg = round(float(np.clip((new_g - old_g) * 45.0 + (6.0 if had_push else 0.0), -18.0, 18.0)), 1)
        self.roll_deg = round(float(np.clip(push_y * 25.0 + math.sin(self.gait_phase) * spd * 6.0, -15.0, 15.0)), 1)

        actual_pos = (self.x, self.y, self.z)
        self.last_pred_pos = pred_pos
        self.last_actual_pos = actual_pos
        self.last_contact = contact

        d_charge = math.hypot(self.charge_pad[0] - self.x, self.charge_pad[1] - self.y)
        d_partner = math.hypot(self.partner_pos[0] - self.x, self.partner_pos[1] - self.y)

        return {
            "prev_pos_3d": [round(v, 3) for v in (pred_pos[0] - dx_hat, pred_pos[1] - dy_hat, base_z_hat)],
            "predicted_pos_3d": [round(v, 3) for v in pred_pos],
            "actual_pos_3d": [round(v, 3) for v in actual_pos],
            "contact": bool(contact),
            "had_external_push": bool(had_push),
            "speed_mps": round(spd / 0.25, 3),
            "body_pose": {
                "x": round(self.x, 3),
                "y": round(self.y, 3),
                "z": round(self.z, 3),
                "yaw_deg": round(math.degrees(self.yaw), 1),
                "pitch_deg": self.pitch_deg,
                "roll_deg": self.roll_deg,
                "crouch_01": round(self.crouch_01, 2),
                "gait_phase": round(self.gait_phase, 2),
            },
            "feet_3d": self._compute_feet_3d(min(1.0, spd / max(0.08, self.stride_scale))),
            "at_charger": d_charge < 0.75,
            "near_partner": d_partner < 1.15,
            "dist_to_charger": round(d_charge, 3),
            "dist_to_partner": round(d_partner, 3),
        }

    def charger_direction(self) -> Tuple[float, float]:
        """Pure raw bearing toward charging dock beacon (NO wall-peeking cheat — wall avoidance comes purely from learned Spatial-VFE!)."""
        dx = self.charge_pad[0] - self.x
        dy = self.charge_pad[1] - self.y
        n = math.hypot(dx, dy) + 1e-6
        return dx / n, dy / n

    def partner_direction(self) -> Tuple[float, float]:
        dx, dy = self.partner_pos[0] - self.x, self.partner_pos[1] - self.y
        n = math.hypot(dx, dy) + 1e-6
        return dx / n, dy / n

    def world_layout(self) -> Dict[str, Any]:
        return {
            "world_half": self.world_half,
            "charge_pad": list(self.charge_pad),
            "partner_pos": list(self.partner_pos),
            "obstacles": [
                {
                    "name": o.name,
                    "x_min": o.x_min,
                    "x_max": o.x_max,
                    "y_min": o.y_min,
                    "y_max": o.y_max,
                    "height": o.height,
                    "climbable": o.climbable,
                }
                for o in self.obstacles
            ],
        }
