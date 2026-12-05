"""Measured all-X sector evidence and exact finite-MPS parity projection.

This adds a global observable to local tomography. It is neither a Cramer
construction nor a whole-state fidelity certificate. No Nature or fitter is used.
"""

import hashlib
from numbers import Integral, Real

import numpy as np
from scipy.stats import beta


def infer_sector(bits, alpha=.01, min_lower_mass=.99):
    """Infer a parity sector from independent all-X full-register readout rows.

The caller must supply all-X measurement outcomes (bit0 means +1). Two one-sided
Clopper-Pearson lower bounds use alpha/2 each, so choosing the observed majority
sign preserves simultaneous coverage at least 1-alpha. This is evidence for the
sector's population, not fidelity with any particular state in that sector.
    """
    for name, value in (("alpha", alpha), ("min_lower_mass", min_lower_mass)):
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite real scalar")
    if not 0 < alpha < 1 or not .5 < min_lower_mass <= 1:
        raise ValueError("Require 0<alpha<1 and .5<min_lower_mass<=1")
    observed = np.asarray(bits)
    if (
        observed.ndim != 2 or min(observed.shape) < 1
        or observed.dtype.kind not in "biuf" or not np.isfinite(observed).all()
        or not np.all((observed == 0) | (observed == 1))
    ):
        raise ValueError("Expected a nonempty matrix of all-X binary readout outcomes")
    odd = np.sum(observed, axis=1, dtype=np.int64) % 2
    n = len(observed)
    negative, positive = int(odd.sum()), int(n - odd.sum())
    sign = 1 if positive >= negative else -1
    successes = max(positive, negative)
    lower = float(beta.ppf(float(alpha) / 2, successes, n - successes + 1))
    return {
        "apply": bool(positive != negative and lower >= min_lower_mass),
        "sign": sign, "lower_sector_mass": lower,
        "observed_sector_mass": successes / n, "physical_copies": n,
        "positive_outcomes": positive, "negative_outcomes": negative,
        "qubits": observed.shape[1], "alpha": float(alpha),
        "one_sided_tail_per_sign": float(alpha) / 2,
        "simultaneous_confidence": 1 - float(alpha),
        "min_lower_mass": float(min_lower_mass),
        "method": "Exact one-sided Clopper-Pearson with Bonferroni over both selected signs",
        "basis_contract": "All sites measured in X; independent physical preparation per row",
        "scope": "Sector population evidence; not a reconstructed-state fidelity certificate",
    }


def _tensors(tensors):
    arrays = [np.asarray(t) for t in tensors]
    if not arrays or any(
        t.dtype.kind not in "biufc" or t.ndim != 3 or t.shape[1] != 2
        or min(t.shape) < 1 or not np.isfinite(t).all() for t in arrays
    ):
        raise ValueError("Expected finite nonempty MPS tensors with axes (left,physical,right)")
    if arrays[0].shape[0] != 1 or arrays[-1].shape[2] != 1 or any(
        a.shape[2] != b.shape[0] for a, b in zip(arrays[:-1], arrays[1:], strict=True)
    ):
        raise ValueError("MPS must have compatible open-boundary bonds")
    real = all(np.all(np.imag(t) == 0) for t in arrays)
    return [np.array(t.real if real else t, dtype=float if real else complex, copy=True) for t in arrays]


def _inner(first, second):
    env = np.ones((1, 1), dtype=np.result_type(*[t.dtype for t in first + second]))
    for a, b in zip(first, second, strict=True):
        env = np.einsum("ab,asc,bsd->cd", env, a, b.conj(), optimize=True)
    return complex(env[0, 0])


def _hash(arrays):
    checksum = hashlib.sha256()
    for t in arrays:
        checksum.update(str((t.shape, t.dtype.str)).encode())
        checksum.update(np.ascontiguousarray(t).tobytes())
    return checksum.hexdigest()


def project_tensors(tensors, sign):
    """Return the unnormalized exact state ``(I+sign*X**N)|psi>/2``.

An MPS block sum doubles each interior bond, without truncation or fitting. Real
input tensors remain real. A zero/numerically vanishing requested sector (mass
at most 1e-14) raises ValueError rather than returning an unusable zero state.
    """
    if isinstance(sign, bool) or not isinstance(sign, Integral) or sign not in (-1, 1):
        raise ValueError("Parity sign must be +1 or -1")
    arrays = _tensors(tensors)
    flipped = [t[:, ::-1, :].copy() for t in arrays]
    norm = _inner(arrays, arrays)
    if not np.isfinite(norm) or norm.real <= 0 or abs(norm.imag) > 1e-10 * norm.real:
        raise ValueError("Input MPS has zero, non-finite or numerically invalid norm")
    overlap = _inner(arrays, flipped)
    if not np.isfinite(overlap) or abs(overlap.imag) > 1e-10 * norm.real:
        raise ValueError("Global parity contraction is numerically invalid")
    parity = overlap.real / norm.real
    if abs(parity) > 1 + 1e-9:
        raise ValueError("Global parity expectation outside [-1,1]")
    parity = float(np.clip(parity, -1, 1))
    fraction = (1 + sign * parity) / 2
    if fraction <= 1e-14:
        raise ValueError("Requested parity sector has zero or numerically vanishing norm")
    if len(arrays) == 1:
        projected = [(arrays[0] + sign * flipped[0]) / 2]
    else:
        projected = [np.concatenate((arrays[0], sign * flipped[0]), axis=2) / 2]
        for a, b in zip(arrays[1:-1], flipped[1:-1], strict=True):
            left, physical, right = a.shape
            block = np.zeros((2 * left, physical, 2 * right), dtype=a.dtype)
            block[:left, :, :right], block[left:, :, right:] = a, b
            projected.append(block)
        projected.append(np.concatenate((arrays[-1], flipped[-1]), axis=0))
    projected_norm = _inner(projected, projected)
    expected_norm = norm.real * fraction
    if (
        not np.isfinite(projected_norm) or projected_norm.real <= 0
        or abs(projected_norm.imag) > 1e-9 * projected_norm.real
        or not np.isclose(projected_norm.real, expected_norm, rtol=1e-8, atol=1e-11 * norm.real)
    ):
        raise ValueError("Projected MPS failed its norm identity")
    projected_parity = _inner(projected, [t[:, ::-1, :] for t in projected]).real / projected_norm.real
    if not np.isclose(projected_parity, sign, rtol=0, atol=1e-8):
        raise ValueError("Projected MPS failed its parity identity")
    return projected, {
        "method": "Exact (I+sign*global-X)/2 MPS block sum; no truncation",
        "sign": int(sign), "qubits": len(arrays),
        "model_parity_before": parity, "model_parity_after": float(projected_parity),
        "input_norm_squared": norm.real, "projected_norm_squared": projected_norm.real,
        "projected_norm_fraction": projected_norm.real / norm.real,
        "predicted_norm_fraction": fraction,
        "input_tensor_sha256": _hash(arrays), "projected_tensor_sha256": _hash(projected),
        "input_bond_max": max(t.shape[2] for t in arrays),
        "projected_bond_max": max(t.shape[2] for t in projected),
        "returned_state_normalized": False, "additional_measurement_shots": 0,
        "referee_calls": 0,
        "scope": "Projection assumes selected parity sector; neither a Cramer algorithm nor fidelity certificate",
    }
