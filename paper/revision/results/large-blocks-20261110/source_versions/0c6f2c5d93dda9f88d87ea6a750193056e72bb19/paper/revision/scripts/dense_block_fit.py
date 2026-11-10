"""Compact JAX tracing for full-observation and block MPS likelihoods.

Contraction equations follow the MIT-licensed Quantum Swarm window_fit kernel
at ff56fb9. Dense gather maps avoid tracing a Python tensor list per site.
Only actual tensor entries enter the optimizer; padding is fixed at zero.
"""

from functools import lru_cache
from itertools import product

import numpy as np
from integrated_screen import WindowLikelihood, make_local_packet
from quantum_swarms.local_relay import _normalize
from quantum_swarms.physics import basis
from quantum_swarms.window_fit import WindowPacket


def pack(tensors):
    return np.concatenate([part.ravel() for t in tensors for part in (t.real, t.imag)])


def unpack(vector, shapes):
    result, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        result.append((vector[offset:offset + size] + 1j * vector[offset + size:offset + 2 * size]).reshape(shape))
        offset += 2 * size
    return result


def dense(tensors, bond):
    result = np.zeros((len(tensors), bond, 2, bond), dtype=complex)
    for i, t in enumerate(tensors):
        result[i, :t.shape[0], :, :t.shape[2]] = t
    return result


@lru_cache(maxsize=32)
def maps(shapes, bond):
    real = np.full((len(shapes), bond, 2, bond), -1, dtype=np.int32)
    imag = real.copy()
    offset = 0
    for i, shape in enumerate(shapes):
        size = int(np.prod(shape))
        real[i, :shape[0], :, :shape[2]] = np.arange(offset, offset + size).reshape(shape)
        imag[i, :shape[0], :, :shape[2]] = np.arange(offset + size, offset + 2 * size).reshape(shape)
        offset += 2 * size
    return np.where(real < 0, offset, real), np.where(imag < 0, offset, imag)


@lru_cache(maxsize=32)
def kernel(shapes, n, bond, k, whole):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    ri, ii = (jnp.asarray(a) for a in maps(shapes, bond))
    rotations = jnp.asarray(np.stack([basis(''.join(word)).conj().T for word in product('XYZ', repeat=k)]))
    boundary = np.zeros((bond, bond), dtype=complex)
    boundary[0, 0] = 1
    boundary = jnp.asarray(boundary)

    def tables(arrays):
        def forward(env, a):
            value = jnp.einsum('ab,asc,bsd->cd', env, a, a.conj())
            value /= jnp.trace(value)
            return value, value

        def backward(env, a):
            value = jnp.einsum('asc,bsd,cd->ab', a, a.conj(), env)
            value /= jnp.trace(value)
            return value, value

        _, left = jax.lax.scan(forward, boundary, arrays)
        _, right = jax.lax.scan(backward, boundary, arrays[::-1])
        left = jnp.concatenate((boundary[None], left))
        right = jnp.concatenate((right[::-1], boundary[None]))

        def patch(w):
            block = left[w][:, :, None, None]
            for j in range(k):
                a = arrays[w + j]
                block = jnp.einsum('cdPQ,cse,dtf->efPsQt', block, a, a.conj())
                e, f, p, s, q, t = block.shape
                block = block.reshape(e, f, p * s, q * t)
            rho = jnp.einsum('efPQ,ef->PQ', block, right[w + k])
            return rho / jnp.trace(rho)

        rho = jax.vmap(patch)(jnp.arange(n - k + 1))
        p = jnp.real(jnp.einsum('bij,wjk,bik->wbi', rotations, rho, rotations.conj()))
        return (1 - 1e-9) * jnp.maximum(p, 0) + 1e-9 / 2**k

    def loss(vector, background, first, counts):
        padded = jnp.concatenate((vector, jnp.zeros(1)))
        block = padded[ri] + 1j * padded[ii]
        zero = jnp.asarray(0, dtype=jnp.int32)
        arrays = block if whole else jax.lax.dynamic_update_slice(background, block, (first, zero, zero, zero))
        return -jnp.sum(counts * jnp.log(tables(arrays))) / jnp.sum(counts)

    return jax.jit(jax.value_and_grad(loss)), jax.jit(tables)


class DenseObjective:
    """Whole-chain objective with differentiation restricted to the selected core."""

    def __init__(self, chain, counts, first=0, last=None):
        import jax.numpy as jnp

        last = len(chain) - 1 if last is None else last
        self.first, self.last = first, last
        self.shapes = tuple(t.shape for t in chain[first:last + 1])
        self.bond = max(max(t.shape[0], t.shape[2]) for t in chain)
        self.initial_vector = pack(chain[first:last + 1])
        self.operation, self.table_operation = kernel(self.shapes, len(chain), self.bond,
                                                     counts.shape[-1].bit_length() - 1,
                                                     first == 0 and last == len(chain) - 1)
        self.background = jnp.asarray(dense(chain, self.bond))
        self.counts = jnp.asarray(counts)
        self.first_array = jnp.asarray(first, dtype=jnp.int32)

    def value_and_grad(self, x):
        value, gradient = self.operation(x, self.background, self.first_array, self.counts)
        return float(value), np.asarray(gradient)

    def tensors(self, x):
        return unpack(np.asarray(x), self.shapes)

    def probabilities(self):
        return np.asarray(self.table_operation(self.background))


def step_left(env, a):
    return _normalize(np.einsum('ab,asc,bsd->cd', env, a, a.conj(), optimize=True))


def step_right(env, a):
    return _normalize(np.einsum('asc,bsd,cd->ab', a, a.conj(), env, optimize=True))


class SweepCache:
    """Live norm context: update just the prefix/suffix affected during a sweep."""

    def __init__(self, chain):
        self.left = [np.ones((1, 1), dtype=complex)]
        for a in chain:
            self.left.append(step_left(self.left[-1], a))
        self.right = [None] * len(chain) + [np.ones((1, 1), dtype=complex)]
        for i in reversed(range(len(chain))):
            self.right[i] = step_right(self.right[i + 1], chain[i])
        self.left_valid, self.right_valid = len(chain), 0

    def packet(self, chain, counts, first, last):
        k = counts.shape[-1].bit_length() - 1
        for i in range(self.left_valid, first):
            self.left[i + 1] = step_left(self.left[i], chain[i])
        self.left_valid = max(self.left_valid, first)
        for i in range(self.right_valid - 1, last, -1):
            self.right[i] = step_right(self.right[i + 1], chain[i])
        self.right_valid = min(self.right_valid, last + 1)
        a, b = max(0, first - k + 1), min(len(chain) - 1, last + k - 1)
        # A halo boundary can lie inside the invalidated region after overlapping
        # updates. Extend the relevant cache through that exact boundary.
        for i in range(self.left_valid, a):
            self.left[i + 1] = step_left(self.left[i], chain[i])
        for i in range(self.right_valid - 1, b, -1):
            self.right[i] = step_right(self.right[i + 1], chain[i])
        windows = tuple(range(max(0, first - k + 1), min(last, len(chain) - k) + 1))
        return WindowPacket(len(chain), first, last, a, tuple(chain[a:b + 1]), windows,
                            counts[list(windows)], self.left[a], self.right[b + 1])

    def changed(self, first, last):
        self.left_valid = min(self.left_valid, first)
        self.right_valid = max(self.right_valid, last + 1)


__all__ = ["DenseObjective", "SweepCache", "WindowLikelihood", "make_local_packet"]
