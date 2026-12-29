"""
Meu 3D Voxel Spatial-VFE, Online 3D Wind/Drift Adaptation & Safety Failsafe Watchdog (v26 Upgrade)
Author: O-lra | System: Meu

Addresses real-world robotics & drone gaps testable on a personal PC:
  1. True 3D Voxel Occupancy Belief Grid (12x12x6 covering x,y in [-6,6]m, z in [0,6]m)
     learned strictly from contact/proximity Spatial-VFE under noisy Visual Odometry (zero map cheating).
  2. Online 3D Wind / Drift Disturbance Estimator w_hat = (wx, wy, wz):
     Estimated purely from free-space spatial prediction error (actual_delta - expected_delta)
     with contact gating so crosswind gusts NEVER create phantom walls!
  3. Sensor-Noise Resilience:
     EMA velocity/position denoising + deadband thresholding against Visual-Odometry Gaussian noise.
  4. Deterministic Safety Failsafe Watchdog:
     Hard-guaranteed Emergency Return-To-Home (RTH) / Safe Land when battery <= 15%,
     sensor heartbeat stalls, or altitude violates geofence — NEVER overridden by emotional hesitation.
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class Spatial3DVoxelGroundingV26:
    """Motor-agnostic 3D Spatial-VFE grounding + 3D wind estimator + deterministic safety watchdog."""

    def __init__(self, nx: int = 12, ny: int = 12, nz: int = 6):
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.reset()

    def reset(self) -> None:
        self.voxel_belief = np.zeros((self.nx, self.ny, self.nz), dtype=np.float32)
        self.wind_est = np.zeros(3, dtype=np.float32)          # Estimated 3D external drift (m/step)
        self.filtered_pos: Optional[np.ndarray] = None         # Denoised 3D position estimate
        self.prev_filtered_pos: Optional[np.ndarray] = None
        self.last_spatial_vfe: float = 0.0
        self.total_contacts: int = 0
        self.failsafe_active: bool = False
        self.failsafe_reason: str = ""
        self.home_pos = np.array([-4.5, -4.5, 1.0], dtype=np.float32)

    def _to_voxel(self, x: float, y: float, z: float) -> Tuple[int, int, int]:
        ix = int(np.clip((x + 6.0) / 12.0 * self.nx, 0, self.nx - 1))
        iy = int(np.clip((y + 6.0) / 12.0 * self.ny, 0, self.ny - 1))
        iz = int(np.clip(z / 6.0 * self.nz, 0, self.nz - 1))
        return ix, iy, iz

    def check_safety_watchdog(
        self,
        battery_pct: float,
        actual_pos_3d: Tuple[float, float, float],
        heartbeat_age_sec: float = 0.0,
        geofence_max_z: float = 5.6,
    ) -> Dict[str, Any]:
        """Deterministic safety layer: guarantees RTH/Safe-Land regardless of emotional/bond state."""
        x, y, z = float(actual_pos_3d[0]), float(actual_pos_3d[1]), float(actual_pos_3d[2])
        reason = ""
        if battery_pct <= 15.0:
            reason = f"CRITICAL_BATTERY({battery_pct:.1f}%<=15%)"
        elif heartbeat_age_sec > 2.5:
            reason = f"SENSOR_HEARTBEAT_TIMEOUT({heartbeat_age_sec:.2f}s)"
        elif abs(x) > 5.85 or abs(y) > 5.85 or z > geofence_max_z or z < 0.15:
            reason = f"GEOFENCE_BREACH({x:.2f},{y:.2f},{z:.2f})"

        self.failsafe_active = bool(reason)
        self.failsafe_reason = reason
        rth_vec = [0.0, 0.0, 0.0]
        if self.failsafe_active:
            diff = self.home_pos - np.array([x, y, z], dtype=np.float32)
            n = float(np.linalg.norm(diff)) + 1e-6
            rth_vec = [round(float(v / n), 3) for v in diff]
        return {
            "failsafe_active": self.failsafe_active,
            "reason": self.failsafe_reason,
            "rth_cmd_3d": rth_vec,
        }

    def step_3d_feedback(
        self,
        predicted_pos_3d: Tuple[float, float, float],
        measured_pos_3d: Tuple[float, float, float],
        contact: bool = False,
        battery_pct: float = 80.0,
        heartbeat_age_sec: float = 0.0,
    ) -> Dict[str, Any]:
        """Update 3D voxel map & 3D wind/drift estimate strictly from Spatial-VFE (noise-robust)."""
        pred = np.array(predicted_pos_3d, dtype=np.float32)
        meas = np.array(measured_pos_3d, dtype=np.float32)

        # EMA sensor denoising against Visual-Odometry Gaussian jitter
        if self.filtered_pos is None:
            self.filtered_pos = meas.copy()
        else:
            self.prev_filtered_pos = self.filtered_pos.copy()
            self.filtered_pos = 0.72 * meas + 0.28 * self.filtered_pos

        err_vec = meas - pred
        spatial_vfe = float(np.linalg.norm(err_vec))
        self.last_spatial_vfe = round(spatial_vfe, 4)

        # 1. Contact-gated 3D voxel obstacle update (wind gusts in free air NEVER spawn phantom obstacles!)
        if contact:
            self.total_contacts += 1
            vx, vy, vz = self._to_voxel(float(pred[0]), float(pred[1]), float(pred[2]))
            self.voxel_belief[vx, vy, vz] = min(1.0, float(self.voxel_belief[vx, vy, vz]) + 0.65)
            # Also lightly mark immediate neighbor along blocked vector
            hx, hy, hz = self._to_voxel(
                float(meas[0] + 0.45 * (pred[0] - meas[0])),
                float(meas[1] + 0.45 * (pred[1] - meas[1])),
                float(meas[2] + 0.45 * (pred[2] - meas[2])),
            )
            self.voxel_belief[hx, hy, hz] = min(1.0, float(self.voxel_belief[hx, hy, hz]) + 0.45)
        else:
            # Free-space pass: decay any false-positive belief along traversed voxel
            cx, cy, cz = self._to_voxel(float(meas[0]), float(meas[1]), float(meas[2]))
            self.voxel_belief[cx, cy, cz] = max(0.0, float(self.voxel_belief[cx, cy, cz]) - 0.12)

            # 2. Online 3D wind / drift vector learning from free-space spatial prediction error
            # Deadband (0.04m) prevents chasing pure Visual-Odometry Gaussian jitter
            if spatial_vfe > 0.04:
                self.wind_est = np.clip(0.68 * self.wind_est + 0.32 * err_vec, -0.55, 0.55)
            else:
                self.wind_est *= 0.90

        wd = self.check_safety_watchdog(battery_pct, tuple(meas.tolist()), heartbeat_age_sec=heartbeat_age_sec)
        return {
            "spatial_vfe_3d": self.last_spatial_vfe,
            "error_vec_3d": [round(float(v), 4) for v in err_vec],
            "wind_est_3d": [round(float(v), 4) for v in self.wind_est],
            "discovered_voxels_3d": int((self.voxel_belief >= 0.35).sum()),
            "total_contacts": self.total_contacts,
            "watchdog": wd,
        }

    def avoidance_and_wind_compensation_3d(
        self,
        pos_3d: Tuple[float, float, float],
        goal_intent_3d: Tuple[float, float, float],
        step_scale: float = 0.45,
    ) -> Tuple[float, float, float]:
        """Compute 3D velocity command with learned 3D voxel tangent avoidance + online 3D wind counter-steering."""
        if self.failsafe_active:
            diff = self.home_pos - np.array(pos_3d, dtype=np.float32)
            n = float(np.linalg.norm(diff)) + 1e-6
            cmd = diff / n
            # Still compensate estimated wind during emergency RTH!
            cmd = cmd - (self.wind_est / max(0.15, step_scale)) * 0.75
            cn = float(np.linalg.norm(cmd)) + 1e-6
            cmd = cmd / max(1.0, cn)
            return float(cmd[0]), float(cmd[1]), float(cmd[2])

        px, py, pz = float(pos_3d[0]), float(pos_3d[1]), float(pos_3d[2])
        intent = np.array(goal_intent_3d, dtype=np.float32)
        avoid = np.zeros(3, dtype=np.float32)

        # Repulsive + tangent 3D voxel avoidance around nearby discovered obstacles
        cx, cy, cz = self._to_voxel(px, py, pz)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    ix, iy, iz = cx + dx, cy + dy, cz + dz
                    if 0 <= ix < self.nx and 0 <= iy < self.ny and 0 <= iz < self.nz:
                        b = float(self.voxel_belief[ix, iy, iz])
                        if b >= 0.35:
                            ox = -6.0 + (ix + 0.5) * (12.0 / self.nx)
                            oy = -6.0 + (iy + 0.5) * (12.0 / self.ny)
                            oz = (iz + 0.5) * (6.0 / self.nz)
                            rv = np.array([px - ox, py - oy, pz - oz], dtype=np.float32)
                            dist = float(np.linalg.norm(rv)) + 1e-5
                            if dist < 1.95:
                                w = b * (1.95 - dist) / 1.95
                                avoid += (rv / dist) * (1.15 * w)
                                # Deterministic 3D tangent slide (prefer going over/around obstacle!)
                                avoid += np.array([-rv[1] / dist, rv[0] / dist, 0.35], dtype=np.float32) * (0.65 * w)

        # Online 3D wind counter-steering: cancel estimated drift w_hat!
        wind_comp = -(self.wind_est / max(0.15, step_scale)) * 0.90
        out = intent + avoid + wind_comp
        n = float(np.linalg.norm(out))
        if n > 1.0:
            out = out / n
        return float(out[0]), float(out[1]), float(out[2])


class Drone3DPeripheralSimV26:
    """
    3D GPS-denied Bridge/Warehouse Drone Peripheral Simulator (with realistic VO noise + 3D wind gusts):
      - Vertical pillar obstacle at x in [-0.6, 0.6], y in [-1.5, 1.5], z in [0.0, 3.2]
      - Overhead bridge ceiling beam at x in [-1.0, 1.0], y in [-5.5, 5.5], z in [3.2, 6.0]
      - Crosswind gust tunnel for x in [-2.5, 2.5]: true 3D wind drift (+0.18, -0.14, +0.05) m/step
    """

    def __init__(self, sensor_noise_std: float = 0.025, wind_enabled: bool = True, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.sensor_noise_std = float(sensor_noise_std)
        self.wind_enabled = bool(wind_enabled)
        self.step_scale = 0.45
        self.reset()

    def reset(self, x: float = -4.0, y: float = 0.0, z: float = 2.0) -> None:
        self.pos = np.array([x, y, z], dtype=np.float32)
        self.goal = np.array([4.0, 0.0, 2.0], dtype=np.float32)
        self.battery = 88.0
        self.tick = 0

    @staticmethod
    def _in_obstacle(p: np.ndarray) -> bool:
        x, y, z = float(p[0]), float(p[1]), float(p[2])
        # Arena bounds
        if abs(x) > 5.7 or abs(y) > 5.7 or z < 0.25 or z > 5.55:
            return True
        # Vertical bridge pillar (blocks straight path at z <= 3.2)
        if (-0.65 <= x <= 0.65) and (-1.6 <= y <= 1.6) and (z <= 3.2):
            return True
        # Low ceiling overhang above x in [-0.9, 0.9] for z >= 4.4
        if (-0.9 <= x <= 0.9) and (z >= 4.4):
            return True
        return False

    def true_wind(self, p: np.ndarray) -> np.ndarray:
        if not self.wind_enabled:
            return np.zeros(3, dtype=np.float32)
        # Crosswind gust corridor in the middle of the underpass
        if -3.0 <= float(p[0]) <= 3.0:
            return np.array([0.04, -0.22, 0.09], dtype=np.float32)
        return np.array([0.01, -0.04, 0.02], dtype=np.float32)

    def step_physics(self, vx: float, vy: float, vz: float) -> Dict[str, Any]:
        self.tick += 1
        cmd = np.clip(np.array([vx, vy, vz], dtype=np.float32), -1.0, 1.0)
        n = float(np.linalg.norm(cmd))
        if n > 1.0:
            cmd = cmd / n

        prev = self.pos.copy()
        # What the drone's flight controller EXPECTED to reach (without knowing wind or dark obstacles)
        expected_pos = prev + cmd * self.step_scale
        # True physical movement including 3D crosswind gust
        wind = self.true_wind(prev)
        candidate = expected_pos + wind

        contact = self._in_obstacle(candidate)
        if contact:
            # Physically stopped / bounced back slightly from obstacle
            actual_true = prev + 0.15 * (candidate - prev)
            if self._in_obstacle(actual_true):
                actual_true = prev.copy()
        else:
            actual_true = candidate

        self.pos = actual_true
        self.battery = max(0.0, round(self.battery - (0.35 + 0.22 * float(np.linalg.norm(cmd))), 2))

        # Noisy Visual-Odometry measurement (realistic indoor/bridge drift noise!)
        noisy_meas = actual_true + self.rng.normal(0.0, self.sensor_noise_std, size=3).astype(np.float32)
        return {
            "tick": self.tick,
            "prev_pos_3d": [round(float(v), 4) for v in prev],
            "predicted_pos_3d": [round(float(v), 4) for v in expected_pos],
            "actual_true_3d": [round(float(v), 4) for v in actual_true],
            "measured_pos_3d": [round(float(v), 4) for v in noisy_meas],
            "contact": bool(contact),
            "true_wind_3d": [round(float(v), 4) for v in wind],
            "battery": self.battery,
            "dist_to_goal": round(float(np.linalg.norm(self.goal - actual_true)), 3),
        }
