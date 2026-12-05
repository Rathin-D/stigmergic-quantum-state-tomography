"""Observable diagnostics; optimization failure is never an impossibility proof."""

import numpy as np

from .physics import PAULI


def diagnose_fits(fits, kl_limit, agreement=0.95):
    accepted = [fit for fit in fits if fit.kl <= kl_limit]
    if len(accepted) < 2:
        return {"verdict": "INCONCLUSIVE", "reason": "Fewer than two adequate independent fits"}
    pairwise = [
        float(abs(np.vdot(a.state, b.state)) ** 2)
        for i, a in enumerate(accepted)
        for b in accepted[i + 1 :]
    ]
    return {
        "verdict": "RECOVERABLE" if min(pairwise) >= agreement else "AMBIGUOUS",
        "agreement_min": min(pairwise),
        "agreement_max": max(pairwise),
        "accepted_fits": len(accepted),
        "fit_kl": [fit.kl for fit in fits],
        "scope": "Heuristic within the tested pure-state model and restart set; not uniqueness proof",
    }


def bell_overlap_witness(rho_ab, rho_bc):
    """F_AB + F_BC <= lambda_max(Phi_AB + Phi_BC) = 1.5 for any 3-qubit state.

    Exact-input witness. Finite-shot use needs confidence intervals before certifying.
    """
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    projector = np.outer(bell, bell.conj())
    operator = np.kron(projector, PAULI["I"]) + np.kron(PAULI["I"], projector)
    bound = float(np.linalg.eigvalsh(operator).max())
    observed = float(np.trace(rho_ab @ projector).real + np.trace(rho_bc @ projector).real)
    overlap_a = np.einsum("abad->bd", rho_ab.reshape(2, 2, 2, 2))
    overlap_b = np.einsum("abcb->ac", rho_bc.reshape(2, 2, 2, 2))
    return {
        "verdict": "IMPOSSIBLE" if observed > bound + 1e-10 else "INCONCLUSIVE",
        "observed": observed,
        "compatible_bound": bound,
        "certificate": max(0.0, observed - bound),
        "overlap_difference": float(np.linalg.norm(overlap_a - overlap_b)),
        "scope": "Exact supplied two-qubit density matrices; witness normalization differs from guide",
    }


def parity_decision(counts, alpha=0.01):
    """Hoeffding interval for an independently sampled +/-1 observable."""
    shots = sum(counts.values())
    if shots < 1:
        raise ValueError("Parity evidence must contain shots")
    mean = (counts["+1"] - counts["-1"]) / shots
    radius = float(np.sqrt(2 * np.log(2 / alpha) / shots))
    return {
        "mean": mean,
        "radius": radius,
        "alpha": alpha,
        "sign": 1 if mean > radius else -1 if mean < -radius else None,
        "scope": "Distinguishes the two GHZ sign candidates under the stated GHZ-family promise",
    }
