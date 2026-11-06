"""PTZ control interface (implementation comes in a later stage).

The object-finder loop will only depend on this protocol, so an ONVIF
implementation (or a simulator for tests) can be plugged in without touching
capture or detector code.
"""
from typing import Protocol


class PTZController(Protocol):
    def move(self, pan: float, tilt: float, zoom: float = 0.0) -> None:
        """Continuous move; velocities in [-1, 1]."""

    def stop(self) -> None:
        ...
