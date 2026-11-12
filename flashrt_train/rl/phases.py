"""Where an iteration's time goes, phase by phase.

A lap ends with a device synchronization, so a phase is charged what it enqueued; that also takes away the overlap of
host and device a normal run has, so the phases of a profiled run add up to more than the run without it. Off (the
default), every call here does nothing and nothing is synchronized.
"""

from __future__ import annotations

import time


class Phases:
    def __init__(self, synchronize=None):
        self.on, self._sync, self.seconds, self._last = synchronize is not None, synchronize, {}, None

    def start(self) -> None:
        if self.on:
            self._sync()
            self._last = time.perf_counter()

    def lap(self, name: str) -> None:
        """Charges the time since the last start or lap to `name`."""
        if self.on:
            self._sync()
            now = time.perf_counter()
            self.seconds[name] = self.seconds.get(name, 0.0) + now - self._last
            self._last = now

    def take(self) -> dict:
        """The accumulated seconds by phase, and a fresh table."""
        out, self.seconds = self.seconds, {}
        return out
