"""Independent checks for compact tracing and incremental context."""

import numpy as np
import pytest
from dense_block_fit import (
    DenseObjective,
    SweepCache,
    WindowLikelihood,
    make_local_packet,
    pack,
)
from integrated_screen import optimize
from quantum_swarms._window_widths import allow_two_site_windows
from quantum_swarms.transfer_targets import random_mps


@pytest.mark.parametrize("k", [2, 3])
def test_dense_full_and_block_gradients_match_reference(k):
    rng = np.random.default_rng(82)
    chain = random_mps(8, 3, 819).tensors
    counts = rng.integers(1, 30, (9 - k, 3**k, 2**k))
    with allow_two_site_windows():
        reference = WindowLikelihood(make_local_packet(chain, counts, 0, 7), eta=1e-9)
        full = DenseObjective(chain, counts)
        value, gradient = reference.value_and_grad(reference.initial_vector)
        actual = full.value_and_grad(full.initial_vector)
        np.testing.assert_allclose(actual[0], value, atol=1e-12)
        np.testing.assert_allclose(actual[1], gradient, atol=1e-12)
        block = DenseObjective(chain, counts, 2, 4)
        offset = 2 * sum(t.size for t in chain[:2])
        expected = gradient[offset:offset + len(block.initial_vector)]
        np.testing.assert_allclose(block.value_and_grad(block.initial_vector)[1], expected, atol=1e-12)
        direction = rng.normal(size=block.initial_vector.shape)
        h = 1e-6
        finite = (block.value_and_grad(block.initial_vector + h * direction)[0]
                  - block.value_and_grad(block.initial_vector - h * direction)[0]) / (2 * h)
        np.testing.assert_allclose(expected @ direction, finite, atol=1e-8, rtol=1e-6)
        np.testing.assert_array_equal(pack(full.tensors(full.initial_vector)), full.initial_vector)


@pytest.mark.parametrize("reverse", [False, True])
def test_incremental_sweep_packets_equal_fresh_contractions(reverse):
    rng = np.random.default_rng(91)
    chain = random_mps(22, 4, 92).tensors
    counts = rng.integers(1, 20, (21, 9, 4))
    plan = [(i, min(i + 7, 21)) for i in (0, 6, 12, 18)]
    if reverse:
        plan.reverse()
    cache = SweepCache(chain)
    with allow_two_site_windows():
        for first, last in plan:
            a = cache.packet(chain, counts, first, last)
            b = make_local_packet(chain, counts, first, last)
            np.testing.assert_allclose(a.left_boundary, b.left_boundary, atol=1e-12)
            np.testing.assert_allclose(a.right_boundary, b.right_boundary, atol=1e-12)
            np.testing.assert_array_equal(a.counts, b.counts)
            chain[first:last + 1] = [t + .03 * (rng.normal(size=t.shape) + 1j * rng.normal(size=t.shape))
                                      for t in chain[first:last + 1]]
            cache.changed(first, last)


def test_compact_optimizer_keeps_outside_coordinates_fixed():
    chain = random_mps(8, 3, 55).tensors
    counts = np.ones((7, 9, 4))
    problem = DenseObjective(chain, counts, 3, 4)
    x, info = optimize(problem, 5, maxiter=2)
    assert np.isfinite(info["cpu_seconds"])
    updated = list(chain)
    updated[3:5] = problem.tensors(x)
    for i in (0, 1, 2, 5, 6, 7):
        np.testing.assert_array_equal(updated[i], chain[i])
