# -*- coding: utf-8 -*-
"""
meu_sdk — Production-ready SDK wrapping the v50–v56 pure FEP composite organism
(uncapped v54 social dynamics, v55 online concept learning, v56 MuJoCo 3D bridge,
bounded-memory endurance runtime, and zero-dependency HTTP JSON bridge for Unity/Unreal/ROS 2).
"""

from meu_sdk.core import MeuOrganismSDK
from meu_sdk.bridge import create_bridge_server, run_bridge_selftest
from meu_sdk.endurance import run_endurance_benchmark

__all__ = [
    "MeuOrganismSDK",
    "create_bridge_server",
    "run_bridge_selftest",
    "run_endurance_benchmark",
]
__version__ = "0.56.0"
