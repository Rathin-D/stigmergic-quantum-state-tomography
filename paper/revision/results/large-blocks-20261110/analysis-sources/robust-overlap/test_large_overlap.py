"""Check scaled scoring independently of any benchmark observations."""

import numpy as np
from quantum_swarms.physics import MPS
from quantum_swarms.transfer_targets import random_mps
from verify_large_blocks import scaled_fidelity


def test_scaled_overlap_retains_geometric_metric_beyond_underflow():
    n = 1024
    a = MPS([np.array([1., 0.]).reshape(1, 2, 1).astype(complex)] * n)
    b = MPS([np.sqrt(np.array([.1, .9])).reshape(1, 2, 1).astype(complex)] * n)
    result = scaled_fidelity(a, b)
    assert result["whole_state_fidelity"] == 0.
    np.testing.assert_allclose(result["log_whole_state_fidelity"], n * np.log(.1), atol=1e-9)
    np.testing.assert_allclose(result["per_site_fidelity"], .1, atol=1e-12)


def test_scaled_overlap_matches_small_chain_and_handles_exact_orthogonality():
    a, b = random_mps(9, 4, 82), random_mps(9, 3, 91)
    np.testing.assert_allclose(scaled_fidelity(a, b)["whole_state_fidelity"], a.fidelity(b), atol=1e-14)
    zero = MPS([np.array([1., 0.]).reshape(1, 2, 1).astype(complex)] * 8)
    one = MPS([np.array([0., 1.]).reshape(1, 2, 1).astype(complex)] * 8)
    value = scaled_fidelity(zero, one)
    assert value == {"whole_state_fidelity": 0., "log_whole_state_fidelity": None, "per_site_fidelity": 0.}


def test_scaled_overlap_preserves_tiny_local_amplitudes():
    a = MPS([np.array([1., 0.]).reshape(1, 2, 1).astype(complex)] * 3)
    b = MPS([np.array([1e-170, 1.]).reshape(1, 2, 1).astype(complex)] * 3)
    result = scaled_fidelity(a, b)
    np.testing.assert_allclose(result["log_whole_state_fidelity"], 6 * np.log(1e-170), atol=1e-9)
