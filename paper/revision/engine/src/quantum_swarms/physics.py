"""Small exact states and scalable MPS contractions. Qubit 0 is the leftmost bit."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.diag([1, -1]).astype(complex),
}
SETTINGS = tuple("".join(s) for s in product("XYZ", repeat=3))


def kron_all(matrices):
    result = np.array([[1]], dtype=complex)
    for matrix in matrices:
        result = np.kron(result, matrix)
    return result


@lru_cache(maxsize=64)
def basis(setting: str) -> np.ndarray:
    """Columns are eigenvectors in +1 (bit 0), -1 (bit 1) order."""
    vectors = {
        "X": np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2),
        "Y": np.array([[1, 1], [1j, -1j]], dtype=complex) / np.sqrt(2),
        "Z": np.eye(2, dtype=complex),
    }
    if not setting or any(s not in vectors for s in setting):
        raise ValueError("Settings must contain only X, Y, Z")
    return kron_all(vectors[s] for s in setting)


def probabilities(rho: np.ndarray, setting: str) -> np.ndarray:
    u = basis(setting)
    p = np.maximum(np.real(np.diag(u.conj().T @ rho @ u)), 0)
    return p / p.sum()


def dense_rdm(state: np.ndarray, window: int, width: int = 3) -> np.ndarray:
    n = int(np.log2(state.size))
    if 2**n != state.size or not 0 <= window <= n - width:
        raise ValueError("Invalid state or patch")
    axes = list(range(window, window + width))
    rest = [i for i in range(n) if i not in axes]
    block = state.reshape([2] * n).transpose(axes + rest).reshape(2**width, -1)
    return block @ block.conj().T / np.vdot(state, state).real


@dataclass
class MPS:
    """Open-boundary tensors with axes (left bond, physical qubit, right bond)."""

    tensors: list[np.ndarray]

    @property
    def n(self):
        return len(self.tensors)

    @classmethod
    def from_dense(cls, state: np.ndarray):
        state = np.asarray(state, dtype=complex).reshape(-1)
        n = int(np.log2(state.size))
        if state.size != 2**n or n < 1 or np.linalg.norm(state) == 0:
            raise ValueError("A nonzero power-of-two statevector is required")
        remainder = state / np.linalg.norm(state)
        tensors, left = [], 1
        for _ in range(n - 1):
            u, s, vh = np.linalg.svd(remainder.reshape(left * 2, -1), full_matrices=False)
            rank = max(1, int(np.sum(s > 1e-12)))
            tensors.append(u[:, :rank].reshape(left, 2, rank))
            remainder = s[:rank, None] * vh[:rank]
            left = rank
        tensors.append(remainder.reshape(left, 2, 1))
        return cls(tensors)

    def rdm(self, window: int, width: int = 3):
        if not 0 <= window <= self.n - width:
            raise ValueError("Patch outside chain")
        left = np.ones((1, 1), dtype=complex)
        for a in self.tensors[:window]:
            left = np.einsum("ab,air,bis->rs", left, a, a.conj(), optimize=True)
        right = np.ones((1, 1), dtype=complex)
        for a in reversed(self.tensors[window + width :]):
            right = np.einsum("air,bis,rs->ab", a, a.conj(), right, optimize=True)
        block = self.tensors[window]
        for a in self.tensors[window + 1 : window + width]:
            block = np.tensordot(block, a, axes=(-1, 0))
        block = block.reshape(block.shape[0], 2**width, block.shape[-1])
        rho = np.einsum("ab,air,bjs,rs->ij", left, block, block.conj(), right, optimize=True)
        return rho / np.trace(rho)

    def expectation(self, operators):
        if len(operators) != self.n:
            raise ValueError("One operator per site is required")
        env = np.ones((1, 1), dtype=complex)
        norm = env.copy()
        for a, operator in zip(self.tensors, operators, strict=True):
            env = np.einsum("ab,air,bjs,ji->rs", env, a, a.conj(), operator, optimize=True)
            norm = np.einsum("ab,air,bis->rs", norm, a, a.conj(), optimize=True)
        return float(np.real(env[0, 0] / norm[0, 0]))

    def to_dense(self):
        if self.n > 10:
            raise ValueError("Dense conversion limited to 10 qubits; use MPS contractions")
        state = self.tensors[0]
        for a in self.tensors[1:]:
            state = np.tensordot(state, a, axes=(-1, 0))
        return state.reshape(-1)

    def fidelity(self, other):
        if self.n != other.n:
            raise ValueError("MPS lengths must match")

        def inner(a, b):
            env = np.ones((1, 1), dtype=complex)
            for x, y in zip(a.tensors, b.tensors, strict=True):
                env = np.einsum("ab,air,bis->rs", env, x, y.conj(), optimize=True)
            return env[0, 0]

        value = abs(inner(self, other)) ** 2 / (inner(self, self).real * inner(other, other).real)
        return float(np.clip(value, 0, 1))


def ghz(n: int, sign: int = 1) -> MPS:
    if n < 3 or sign not in (-1, 1):
        raise ValueError("GHZ requires n >= 3 and sign +/-1")
    first = np.zeros((1, 2, 2), dtype=complex)
    first[0, 0, 0] = first[0, 1, 1] = 1 / np.sqrt(2)
    middle = np.zeros((2, 2, 2), dtype=complex)
    middle[0, 0, 0] = middle[1, 1, 1] = 1
    last = np.zeros((2, 2, 1), dtype=complex)
    last[0, 0, 0], last[1, 1, 0] = 1, sign
    return MPS([first] + [middle.copy() for _ in range(n - 2)] + [last])


def product_state(n: int) -> MPS:
    if n < 3:
        raise ValueError("At least three qubits required")
    return MPS([np.array([1, 0], dtype=complex).reshape(1, 2, 1) for _ in range(n)])


def hotspot(n: int, seed: int = 0) -> MPS:
    """Two independent random 3-site entangled blocks, with product background."""
    if n < 8:
        raise ValueError("Hotspot fixture needs at least eight qubits")
    rng = np.random.default_rng(seed)
    starts = {1, n - 4}
    tensors, site = [], 0
    while site < n:
        if site in starts:
            vector = rng.normal(size=8) + 1j * rng.normal(size=8)
            tensors.extend(MPS.from_dense(vector).tensors)
            site += 3
        else:
            tensors.append(np.array([1, 0], dtype=complex).reshape(1, 2, 1))
            site += 1
    return MPS(tensors)


def ising(n: int, field: float = 1.0) -> MPS:
    """Exact open-chain ground state of H=-sum Z_i Z_(i+1)-field*sum X_i."""
    if not 3 <= n <= 10:
        raise ValueError("Exact Ising builder supports 3–10 qubits; large-chain solver is pending")
    indices = np.arange(2**n)
    z = [1 - 2 * ((indices >> (n - 1 - i)) & 1) for i in range(n)]
    diagonal = -sum(z[i] * z[i + 1] for i in range(n - 1))

    def matvec(vector):
        return diagonal * vector - field * sum(vector[indices ^ (1 << i)] for i in range(n))

    h = LinearOperator((2**n, 2**n), matvec=matvec, dtype=float)
    _, vectors = eigsh(h, k=1, which="SA", v0=np.ones(2**n), tol=1e-12)
    return MPS.from_dense(vectors[:, 0])


def make_state(name: str, n: int, seed: int = 0) -> MPS:
    builders = {
        "ising": lambda: ising(n),
        "product": lambda: product_state(n),
        "ghz_plus": lambda: ghz(n, 1),
        "ghz_minus": lambda: ghz(n, -1),
        "hotspot": lambda: hotspot(n, seed),
    }
    if name not in builders:
        raise ValueError(f"Unknown state {name!r}")
    return builders[name]()
