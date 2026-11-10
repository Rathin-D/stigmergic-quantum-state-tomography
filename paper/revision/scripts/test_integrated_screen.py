"""Independent numerical checks for new policy/control code."""

import numpy as np
from integrated_screen import (
    MaskedProblem,
    WindowLikelihood,
    gate,
    gate_gain,
    logs,
    make_local_packet,
    marginal_probabilities,
)
from quantum_swarms.bitstring_fit import local_counts, patterns
from quantum_swarms.physics import MPS, basis
from quantum_swarms.transfer_targets import random_mps


def test_masked_global_gradient_and_frozen_coordinates():
    state = random_mps(6, 3, 109).tensors
    axes = patterns(6, 4)
    bits = np.random.default_rng(5).integers(0, 2, (81, 20, 6), dtype=np.uint8)
    problem = WindowLikelihood(make_local_packet(state, local_counts(bits, axes, 4), 0, 5), eta=1e-9)
    masked = MaskedProblem(problem, 2, 3)
    rng = np.random.default_rng(21)
    x = masked.initial_vector + .01 * rng.normal(size=masked.initial_vector.shape)
    direction = rng.normal(size=x.shape)
    _, grad = masked.value_and_grad(x)
    h = 1e-6
    numerical = (masked.value_and_grad(x + h * direction)[0]
                 - masked.value_and_grad(x - h * direction)[0]) / (2 * h)
    np.testing.assert_allclose(grad @ direction, numerical, rtol=1e-6, atol=2e-8)
    tensors = problem.tensors(masked.vector(x))
    for i in (0, 1, 4, 5):
        np.testing.assert_array_equal(tensors[i], state[i])
    full_x = masked.vector(x)
    value, gradient = problem.value_and_grad(full_x)
    np.testing.assert_allclose(masked.value_and_grad(x)[0], value)
    np.testing.assert_array_equal(masked.value_and_grad(x)[1], gradient[masked.slice])


def test_regional_predictions_match_independent_dense_projectors():
    state = random_mps(8, 3, 913).tensors
    axes = np.random.default_rng(14).integers(0, 3, (3, 8))
    p = marginal_probabilities(state, 0, axes)
    psi = MPS(state).to_dense()
    for j, row in enumerate(axes):
        u = basis(''.join('XYZ'[a] for a in row))
        expected = (1 - 1e-9) * abs(u.conj().T @ psi)**2 + 1e-9 / 256
        np.testing.assert_allclose(p[j], expected, atol=1e-13)


def test_gate_responds_to_predictive_gain_and_preserves_physical_shots():
    rng = np.random.default_rng(80)
    noise = rng.normal(scale=.05, size=(81, 128))
    assert gate_gain(noise + .08)["escalate"]
    assert not gate_gain(noise - .08)["escalate"]
    assert not gate_gain(noise + .001)["escalate"]
    expected = np.sqrt(noise.var(axis=1, ddof=1).sum() / (81**2 * 128))
    np.testing.assert_allclose(gate_gain(noise)["paired_stratified_se"], expected)


def test_raw_observation_gate_detects_wrong_marginals_but_not_hidden_ghz_phase():
    from quantum_swarms.physics import ghz

    axes = np.full((1, 32), 2, dtype=np.uint8)
    train = np.zeros((1, 1000, 32), dtype=np.uint8)
    train[:, 500:] = 1
    validation = np.zeros((1, 128, 32), dtype=np.uint8)
    validation[:, 64:] = 1
    plus = [np.array([1, 1], dtype=complex).reshape(1, 2, 1) / np.sqrt(2)] * 32
    assert gate(plus, axes, train, validation)["escalate"]
    a = gate(ghz(32).tensors, axes, train, validation)
    b = gate(ghz(32, -1).tensors, axes, train, validation)
    assert not a["escalate"] and not b["escalate"]
    np.testing.assert_allclose(a["gain"], b["gain"], atol=1e-12)


def test_final_log_evaluation_uses_normalized_uniform_hedge():
    state = random_mps(4, 3, 53)
    axes = patterns(4, 2)
    bits = np.random.default_rng(54).integers(0, 2, (9, 13, 4), dtype=np.uint8)
    actual = logs(state.tensors, axes, bits)
    psi = state.to_dense()
    for i, row in enumerate(axes):
        u = basis(''.join('XYZ'[a] for a in row))
        p = (1 - 1e-9) * np.abs(u.conj().T @ psi)**2 + 1e-9 / 16
        ids = bits[i] @ (2 ** np.arange(3, -1, -1))
        np.testing.assert_allclose(actual[i], np.log(p[ids]), atol=1e-13)
