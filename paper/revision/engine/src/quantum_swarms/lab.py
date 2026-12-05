"""Trusted lab; the agent interface returns counts and never a state or exact probabilities."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .physics import MPS, PAULI, probabilities


@dataclass(frozen=True)
class Strip:
    actor: str
    first: int
    last: int

    @property
    def windows(self):
        return tuple(range(self.first, self.last - 1))


def home_strips(n: int) -> tuple[Strip, ...]:
    if n < 3:
        raise ValueError("At least three qubits required")
    if n == 50:
        bounds = [(0, 12), (9, 22), (19, 32), (29, 41), (38, 49)]
    else:
        groups = np.array_split(np.arange(n - 2), min(5, n - 2))
        bounds = [(max(0, int(g[0]) - 1), min(n - 1, int(g[-1]) + 3)) for g in groups]
    return tuple(Strip(f"scout_{chr(65 + i)}", a, b) for i, (a, b) in enumerate(bounds))


class Lab:
    def __init__(self, state: MPS, budget: int, seed: int, strips=(), readout_errors=None):
        if not isinstance(budget, Integral) or isinstance(budget, bool) or budget < 1:
            raise ValueError("Budget must be a positive integer")
        self.__state = state
        self.n = state.n
        self.budget = int(budget)
        self.shots_used = 0
        self._rng = np.random.default_rng(seed)
        self._strips = {s.actor: s for s in strips}
        self._errors = dict(readout_errors or {})
        if any(not 0 <= p <= 1 for p in self._errors.values()):
            raise ValueError("Readout error must be a probability")
        self._cache = {}
        self._rdm_cache = {}

    @property
    def budget_left(self):
        return self.budget - self.shots_used

    def _check_shots(self, shots):
        if isinstance(shots, bool) or not isinstance(shots, Integral) or shots < 1:
            raise ValueError("Shots must be a positive integer")
        if shots > self.budget_left:
            raise ValueError("Measurement exceeds remaining budget")

    def measure(self, actor: str, window: int, setting: str, shots: int):
        self._check_shots(shots)
        if isinstance(window, bool) or not isinstance(window, Integral):
            raise ValueError("Window must be an integer")
        if not 0 <= window <= self.n - 3 or len(setting) != 3:
            raise ValueError("Invalid three-qubit patch")
        if actor not in self._strips or window not in self._strips[actor].windows:
            raise PermissionError(f"{actor} cannot measure window {window}")
        key = (window, setting)
        if key not in self._cache:
            if window not in self._rdm_cache:
                self._rdm_cache[window] = self.__state.rdm(window)
            self._cache[key] = probabilities(self._rdm_cache[window], setting)
        p = self._cache[key].copy()
        error = self._errors.get(actor, 0)
        if error:
            for bit in range(3):
                p = (1 - error) * p + error * p[np.arange(8) ^ (1 << bit)]
        counts = self._rng.multinomial(shots, p)
        self.shots_used += shots
        return {f"{i:03b}": int(c) for i, c in enumerate(counts)}

    def measure_parity_x(self, shots: int):
        self._check_shots(shots)
        expectation = self.__state.expectation([PAULI["X"]] * self.n)
        plus = int(self._rng.binomial(shots, np.clip((1 + expectation) / 2, 0, 1)))
        self.shots_used += shots
        return {"+1": plus, "-1": shots - plus}


class MeasurementPort:
    """Capability handed to a scout. This is a software boundary, not a security sandbox."""

    def __init__(self, lab: Lab, actor: str):
        self.__lab = lab
        self.actor = actor

    def measure(self, window, setting, shots):
        return self.__lab.measure(self.actor, window, setting, shots)
