"""Local linear inversion and a small-system, pure-state likelihood fitter."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .physics import PAULI, basis, kron_all, probabilities

WORDS = tuple("".join(w) for w in product("IXYZ", repeat=3))
OPERATORS = np.array([kron_all(PAULI[c] for c in word) for word in WORDS])
BITS = (np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1


class PatchModel:
    """An estimator that sees counts only; projection enforces local positivity."""

    def __init__(self, windows):
        self.sums = np.zeros((windows, 64))
        self.weights = np.zeros((windows, 64))
        self._cache = {}

    def update(self, window, setting, counts):
        counts = np.array([counts[f"{i:03b}"] for i in range(8)])
        for j, word in enumerate(WORDS):
            if all(c == "I" or c == setting[i] for i, c in enumerate(word)):
                mask = np.array([c != "I" for c in word])
                signs = (-1.0) ** BITS[:, mask].sum(axis=1)
                self.sums[window, j] += counts @ signs
                self.weights[window, j] += counts.sum()
        self._cache.pop(window, None)

    def rdm(self, window):
        if window not in self._cache:
            coefficients = np.divide(
                self.sums[window],
                self.weights[window],
                out=np.zeros(64),
                where=self.weights[window] > 0,
            )
            coefficients[0] = 1
            rho = np.einsum("k,kij->ij", coefficients, OPERATORS) / 8
            values, vectors = np.linalg.eigh((rho + rho.conj().T) / 2)
            values = np.maximum(values, 0)
            self._cache[window] = (vectors * (values / values.sum())) @ vectors.conj().T
        return self._cache[window]

    def predict(self, window, setting):
        return probabilities(self.rdm(window), setting)


@dataclass
class Fit:
    state: np.ndarray
    kl: float
    converged: bool
    iterations: int


def fit_pure_state(n, measurements, seed=0, steps=80):
    """Dense, complex pure-state MLE. Never receives the hidden state. Limit: 8 qubits."""
    if not 3 <= n <= 8 or not measurements:
        raise ValueError("Fitting requires data and 3–8 qubits")
    observations = {}
    for record in measurements:
        key = (record["window"], record["setting"])
        counts = np.array([record["counts"][f"{i:03b}"] for i in range(8)], dtype=float)
        observations[key] = observations.get(key, np.zeros(8)) + counts
    data = []
    total = sum(c.sum() for c in observations.values())
    for (window, setting), counts in observations.items():
        axes = list(range(window, window + 3))
        permutation = axes + [i for i in range(n) if i not in axes]
        data.append((basis(setting), counts / total, permutation, np.argsort(permutation)))

    def objective(x):
        raw = x[: 2**n] + 1j * x[2**n :]
        norm = np.linalg.norm(raw)
        psi = raw / norm
        gradient = np.zeros_like(psi)
        loss = 0.0
        for u, frequencies, permutation, inverse in data:
            block = psi.reshape([2] * n).transpose(permutation).reshape(8, -1)
            amplitudes = u.conj().T @ block
            p = np.maximum(np.sum(np.abs(amplitudes) ** 2, axis=1), 1e-14)
            loss -= frequencies @ np.log(p)
            g = u @ (-frequencies[:, None] / p[:, None] * amplitudes)
            gradient += g.reshape([2] * n).transpose(inverse).reshape(-1)
        gradient = 2 * (gradient - psi * np.vdot(psi, gradient).real) / norm
        return float(loss), np.concatenate([gradient.real, gradient.imag])

    rng = np.random.default_rng(seed)
    initial = rng.normal(size=2 * 2**n)
    result = minimize(
        objective,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": steps, "ftol": 1e-10, "gtol": 1e-7},
    )
    state = result.x[: 2**n] + 1j * result.x[2**n :]
    state /= np.linalg.norm(state)
    entropy = sum(
        -np.sum((c[c > 0] / total) * np.log(c[c > 0] / c.sum())) for c in observations.values()
    )
    return Fit(state, max(0.0, float(result.fun - entropy)), bool(result.success), result.nit)
