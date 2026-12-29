"""
Meu Hardware Upper-Brain Bridge Sample (ROS 2 & PX4/ArduPilot MAVLink -> /api/v1/spatial_error_3d)
Author: O-lra | System: Meu

Shows how a real drone (PX4/ArduPilot via pymavlink) or agricultural/factory rover (ROS 2)
connects to Meu's offline 3D Voxel Spatial-VFE + 3D Wind Estimation + Safety Watchdog API
WITHOUT re-implementing any low-level flight/motor controller.

Run a live loopback dry-run against http://127.0.0.1:8789 right on a personal PC:
    python clients/ros2_mavlink_bridge_sample.py --dry-run
"""

from __future__ import annotations
import argparse
import json
import urllib.request
from typing import Any, Dict, Tuple


class Meu3DHardwareBridge:
    """Thin HTTP client connecting lower-level PX4 MAVLink or ROS 2 Odometry to Meu's 3D Upper Brain."""

    def __init__(self, base_url: str = "http://127.0.0.1:8789"):
        self.url = base_url.rstrip("/") + "/api/v1/spatial_error_3d"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def step_upper_brain(
        self,
        predicted_pos_3d: Tuple[float, float, float],
        measured_pos_3d: Tuple[float, float, float],
        goal_intent_3d: Tuple[float, float, float],
        contact: bool = False,
        battery: float = 80.0,
        heartbeat_age_sec: float = 0.0,
    ) -> Dict[str, Any]:
        payload = json.dumps({
            "predicted_pos_3d": list(predicted_pos_3d),
            "measured_pos_3d": list(measured_pos_3d),
            "goal_intent_3d": list(goal_intent_3d),
            "contact": bool(contact),
            "battery": float(battery),
            "heartbeat_age_sec": float(heartbeat_age_sec),
        }).encode("utf-8")
        req = urllib.request.Request(self.url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with self.opener.open(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Reference Mapping for Real Hardware Integration (uncomment on target edge PC)
# ---------------------------------------------------------------------------
# 1) PX4 / ArduPilot MAVLink (pymavlink):
#    msg = master.recv_match(type='LOCAL_POSITION_NED', blocking=True)
#    meas_enu = (msg.y, msg.x, -msg.z)  # NED -> ENU
#    res = bridge.step_upper_brain(pred_enu, meas_enu, goal_vec, contact=bump, battery=bat_pct)
#    vx, vy, vz = res["safe_cmd_3d"]
#    if res["spatial_3d_feedback"]["watchdog"]["failsafe_active"]:
#        # Trigger hardware MAV_CMD_NAV_RETURN_TO_LAUNCH immediately!
#    master.mav.set_position_target_local_ned_send(..., vx=vy, vy=vx, vz=-vz, ...)
#
# 2) ROS 2 Agricultural / Factory Rover (rclpy):
#    On nav_msgs/Odometry callback -> meas = (odom.pose.pose.position.x, y, z)
#    res = bridge.step_upper_brain(pred_pos, meas, goal_vec, contact=bumper_hit, battery=bat_pct)
#    twist.linear.x, twist.linear.y, twist.linear.z = res["safe_cmd_3d"]
#    cmd_vel_pub.publish(twist)


def run_dry_run(base_url: str) -> None:
    bridge = Meu3DHardwareBridge(base_url)
    # 1. Normal crosswind step (drifted -0.22m on Y) -> Meu estimates wind & counter-steers!
    r1 = bridge.step_upper_brain(
        predicted_pos_3d=(0.45, 0.0, 2.0),
        measured_pos_3d=(0.47, -0.22, 2.06),
        goal_intent_3d=(1.0, 0.0, 0.0),
        contact=False,
        battery=78.0,
    )
    # 2. Critical battery (14.0%) -> Deterministic Safety Watchdog overrides immediately to RTH!
    r2 = bridge.step_upper_brain(
        predicted_pos_3d=(0.90, -0.20, 2.0),
        measured_pos_3d=(0.88, -0.22, 2.0),
        goal_intent_3d=(1.0, 0.0, 0.0),
        contact=False,
        battery=14.0,
    )
    print("STEP_1_WIND:", json.dumps(r1, ensure_ascii=False))
    print("STEP_2_FAILSAFE:", json.dumps(r2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8789")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        run_dry_run(args.url)
    else:
        print("Pass --dry-run to test live against http://127.0.0.1:8789/api/v1/spatial_error_3d")
