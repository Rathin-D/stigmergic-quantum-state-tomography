"""Bayesian measurement design for a fixed, finite set of candidate hypotheses.

This is not a posterior over arbitrary quantum states. Callers supply only candidate
predictions and observed counts; there is no Nature/referee or fitting capability.
Candidate identities must stay fixed while their log likelihoods accumulate. A
bootstrap may construct the candidates beforehand, but its fitting data must not be
counted again as independent posterior-update evidence. Posterior collapse is possible.
"""

from numbers import Integral, Real

import numpy as np
from scipy.special import logsumexp

PROBABILITY_SUM_RTOL = 1e-8
PROBABILITY_SUM_ATOL = 1e-10
COLLAPSE_MAX_WEIGHT = 0.99
MAX_EXACT_COUNT = 2**53


class ParticlePosterior:
    """Normalized log weights and exact single-shot information gain, in nats.

    A uniform prior is used over ``particles`` fixed hypotheses. Component outcome
    distributions must sum to one within the documented floating-point tolerances.
    After removing sum roundoff, probabilities are floored and renormalized in both
    updating and design. The information gain is exact for this explicitly regularized
    finite model. The floor changes zero-probability claims; it is not new evidence.

    Equal weights initially give Jensen-Shannon disagreement. Subsequent weights are
    obtained from observed multinomial likelihoods, rather than kept equal or relabeled
    as a general Bayesian tomography method. No training or resampling is performed.
    """

    def __init__(self, particles: int, *, probability_floor: float = 1e-12):
        if isinstance(particles, bool) or not isinstance(particles, Integral) or particles < 1:
            raise ValueError("particles must be a positive integer")
        if (
            isinstance(probability_floor, bool)
            or not isinstance(probability_floor, Real)
            or not np.isfinite(probability_floor)
            or not 0 < probability_floor < 1
        ):
            raise ValueError("probability_floor must be finite and strictly between zero and one")
        self._particles = int(particles)
        self._probability_floor = float(probability_floor)
        self._log_weights = np.full(self._particles, -np.log(self._particles), dtype=float)
        self._updates = 0
        self._total_shots = 0

    @property
    def particles(self):
        return self._particles

    @property
    def probability_floor(self):
        return self._probability_floor

    @property
    def log_weights(self):
        """Return a copy; finite log weights survive probability underflow."""
        return self._log_weights.copy()

    @property
    def weights(self):
        """Return a copy of the normalized posterior probabilities."""
        return np.exp(self._log_weights)

    def _probabilities(self, value):
        supplied = np.asarray(value)
        if supplied.dtype.kind not in "iuf":
            raise ValueError("probabilities must be a real numeric array")
        probabilities = np.asarray(supplied, dtype=float)
        if (
            probabilities.ndim < 2
            or probabilities.shape[0] != self.particles
            or any(size == 0 for size in probabilities.shape)
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
        ):
            raise ValueError(
                "probabilities require finite nonnegative shape (particles, ..., outcomes)"
            )
        totals = probabilities.sum(axis=-1, keepdims=True)
        if not np.allclose(totals, 1, rtol=PROBABILITY_SUM_RTOL, atol=PROBABILITY_SUM_ATOL):
            raise ValueError("Each component outcome distribution must sum to one")
        regularized = np.maximum(probabilities / totals, self.probability_floor)
        return regularized / regularized.sum(axis=-1, keepdims=True)

    def update(self, probabilities, counts):
        """Accumulate one multinomial batch: probabilities K×O, integer counts O.

        The particle-independent multinomial coefficient cancels in normalization.
        Counts must be finite nonnegative integers with total at most 2**53, keeping
        their float64 likelihood representation exact. A zero-shot batch is a no-op.
        No input or state is changed when validation fails.
        """
        probabilities = self._probabilities(probabilities)
        if probabilities.ndim != 2:
            raise ValueError("update probabilities must have shape (particles, outcomes)")
        supplied = np.asarray(counts)
        if supplied.dtype.kind not in "iuf":
            raise ValueError("counts must be a real integer-valued numeric array")
        counts = np.asarray(supplied, dtype=float)
        if (
            counts.shape != (probabilities.shape[-1],)
            or not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or np.any(counts != np.floor(counts))
            or np.any(supplied > MAX_EXACT_COUNT)
        ):
            raise ValueError("counts must be finite nonnegative integers with total at most 2**53")
        shots = sum(int(value) for value in supplied.flat)
        if shots > MAX_EXACT_COUNT:
            raise ValueError("counts must have total at most 2**53")
        if not shots:
            return
        log_likelihood = np.log(probabilities) @ counts
        # Remove the common likelihood offset before adding prior weights, retaining
        # prior odds even for huge batches with identical component likelihoods.
        log_likelihood -= np.max(log_likelihood)
        updated = self._log_weights + log_likelihood
        updated -= np.max(updated)
        updated -= logsumexp(updated)
        if not np.all(np.isfinite(updated)):
            raise ValueError("Posterior log weights became non-finite")
        self._log_weights = updated
        self._updates += 1
        self._total_shots += shots

    def information_gain(self, predictions):
        """Return exact expected one-shot information gain for K×...×O predictions.

        For K×W×S×O inputs the result is W×S. It is the entropy of the weighted
        predictive mixture minus weighted component entropy, under current posterior
        weights. It is not the information gain of a whole multi-shot batch, a
        calibrated probability of global recovery, or information about omitted states.
        """
        probabilities = self._probabilities(predictions)
        weights = self.weights
        mixture = np.tensordot(weights, probabilities, axes=(0, 0))
        component_entropy = -np.sum(probabilities * np.log(probabilities), axis=-1)
        mixture_entropy = -np.sum(mixture * np.log(mixture), axis=-1)
        gain = mixture_entropy - np.tensordot(weights, component_entropy, axes=(0, 0))
        return np.maximum(gain, 0)  # Remove only negative floating-point cancellation.

    def diagnostics(self):
        """JSON-compatible finite-model diagnostics; collapse is explicitly operational."""
        weights = self.weights
        ess = float(np.clip(1 / np.sum(weights**2), 1, self.particles))
        entropy = max(0.0, float(-np.dot(weights, self._log_weights)))
        maximum = float(weights.max())
        return {
            "particles": self.particles,
            "updates": self._updates,
            "total_shots": self._total_shots,
            "effective_sample_size": ess,
            "ess_fraction": ess / self.particles,
            "entropy_nats": entropy,
            "max_weight": maximum,
            "collapsed": self.particles > 1 and maximum >= COLLAPSE_MAX_WEIGHT,
            "collapse_max_weight_threshold": COLLAPSE_MAX_WEIGHT,
            "numerically_zero_weight_particles": int(np.count_nonzero(weights == 0)),
            "probability_floor": self.probability_floor,
            "scope": "Fixed finite hypotheses with floored/renormalized likelihoods; no general-state posterior or resampling",
        }
