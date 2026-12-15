"""Arm-pose and scalar-gripper tools shared across compatible environments."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pi_rua.embodied.manipulation.provider import GripperTools

__all__ = ["GripperTools"]


def __getattr__(name: str):
    if name == "GripperTools":
        from pi_rua.embodied.manipulation.provider import GripperTools
        return GripperTools
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
