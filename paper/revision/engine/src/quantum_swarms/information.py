"""Observed-data information policies, with no state or referee capabilities.

Predictive disagreement is an uncertainty heuristic, not a calibrated posterior or a
certificate of global identifiability. These array functions deliberately give current
scores and stored marks identical action-selection rules.
"""

from numbers import Integral, Real

import numpy as np

INFORMATION_POLICIES = (
    "coverage_only",
    "centralized_information",
    "stigmergic_information",
)
EXPLORATION_PERIOD = 5


def _nonnegative_array(value, name, ndim=None):
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array")
    array = np.asarray(array, dtype=float)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not array.size or not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError(f"{name} must be nonempty, finite and nonnegative")
    return array


def _window_mask(legal_windows, windows):
    if legal_windows is None:
        return np.ones(windows, dtype=bool)
    supplied = np.asarray(legal_windows)
    if supplied.dtype.kind == "b":
        if supplied.shape != (windows,):
            raise ValueError("Boolean legal_windows must have one entry per window")
        return supplied.copy()
    if supplied.ndim != 1 or (supplied.size and supplied.dtype.kind not in "iu"):
        raise ValueError("legal_windows must contain integer window indices or a boolean mask")
    if np.any(supplied < 0) or np.any(supplied >= windows):
        raise ValueError("A legal window index is outside the score table")
    mask = np.zeros(windows, dtype=bool)
    mask[supplied.astype(int)] = True
    return mask


def predictive_disagreement(probabilities):
    """Return Jensen–Shannon disagreement in nats for K×W×S×O probabilities.

    Each outcome distribution must sum to one (within floating-point tolerance).
    Exact zeros are allowed. Identical candidates, including a one-member committee,
    have zero disagreement. The returned table has shape windows×settings.
    """
    probabilities = _nonnegative_array(probabilities, "probabilities", ndim=4)
    totals = probabilities.sum(axis=-1, keepdims=True)
    if not np.allclose(totals, 1, rtol=1e-8, atol=1e-10):
        raise ValueError("Each candidate outcome distribution must sum to one")
    probabilities = probabilities / totals

    def entropy(values):
        logs = np.zeros_like(values)
        np.log(values, out=logs, where=values > 0)
        return -np.sum(values * logs, axis=-1)

    disagreement = entropy(probabilities.mean(axis=0)) - entropy(probabilities).mean(axis=0)
    return np.maximum(disagreement, 0)


def update_information_marks(marks, reports, *, evaporation=0.2, legal_windows=None):
    """Fade old marks and incorporate normalized, pointwise-averaged reports.

    ``marks`` is W×S; ``reports`` is W×S or R×W×S. Legal windows can be indices,
    a W boolean mask shared by reporters, or an R×W boolean reporter mask. Only legal
    reports contribute. Average overlapping reports per action BEFORE normalizing the
    covered score table to sum one, so overlap alone does not increase a window's weight.

    Apply one aggregated update per mark epoch, not one update per reporter:
    ``new = (1-evaporation)*old + evaporation*normalized_report``. All old marks fade,
    including currently unreported windows. Zero reports add no new marks. No input is
    mutated. Caller identities/deduplication belong to the upstream provenance layer.
    """
    old = _nonnegative_array(marks, "marks", ndim=2)
    scores = _nonnegative_array(reports, "reports")
    if (
        isinstance(evaporation, bool)
        or not isinstance(evaporation, Real)
        or not np.isfinite(evaporation)
        or not 0 <= evaporation <= 1
    ):
        raise ValueError("evaporation must be between zero and one")
    if scores.ndim == 2:
        scores = scores[None, :, :]
    if scores.ndim != 3 or scores.shape[1:] != old.shape:
        raise ValueError("reports must have shape W×S or R×W×S matching marks")
    reporters, windows, _ = scores.shape
    supplied = None if legal_windows is None else np.asarray(legal_windows)
    if supplied is not None and supplied.ndim == 2:
        if supplied.dtype.kind != "b" or supplied.shape != (reporters, windows):
            raise ValueError("Reporter legal_windows must be an R×W boolean mask")
        legal = supplied
    else:
        legal = np.broadcast_to(_window_mask(legal_windows, windows), (reporters, windows))
    # Divide each reporter contribution before summing, avoiding an overlap-dependent
    # scale (and overflow when finite reports have large absolute magnitudes).
    contributors = legal.sum(axis=0)[:, None]
    average = np.sum(
        np.where(legal[:, :, None], scores, 0) / np.maximum(contributors[None, :, :], 1),
        axis=0,
    )
    scale = float(average.max())
    normalized = average / scale if scale else np.zeros_like(average)
    total = float(normalized.sum())
    if total:
        normalized /= total
    return (1 - evaporation) * old + evaporation * normalized


def select_information_action(
    policy,
    legal_windows,
    visits,
    rng,
    step,
    *,
    current_scores=None,
    marks=None,
    shot_totals=None,
    batch_shots=1,
):
    """Choose a legal (window, setting), returning both indices and decision metadata.

    ``step`` is zero-based. Actions 5, 10, ... use least-covered legal actions in EVERY
    arm. Coverage-only and zero-information fallbacks do so on all other actions too.
    Otherwise maximize a normalized information score divided by ``1+effective_visits``.
    Effective visits are observed shots/batch_shots when shot totals are supplied, or
    visits otherwise. Ties use the same tolerance and exactly one scalar scout uniform
    per action, even for unique winners; repair randomness never enters this function.
    """
    if policy not in INFORMATION_POLICIES:
        raise ValueError("Unknown information policy")
    if isinstance(step, bool) or not isinstance(step, Integral) or step < 0:
        raise ValueError("step must be a nonnegative integer")
    counts = _nonnegative_array(visits, "visits", ndim=2)
    legal = _window_mask(legal_windows, counts.shape[0])
    if not np.any(legal):
        raise ValueError("At least one legal measurement action is required")
    if (
        isinstance(batch_shots, bool)
        or not isinstance(batch_shots, Real)
        or not np.isfinite(batch_shots)
        or batch_shots <= 0
    ):
        raise ValueError("batch_shots must be finite and positive")
    precision = None
    effective_visits = counts
    if shot_totals is not None:
        precision = _nonnegative_array(shot_totals, "shot_totals", ndim=2)
        if precision.shape != counts.shape:
            raise ValueError("shot_totals must match the visits shape")
        with np.errstate(over="ignore"):
            effective_visits = precision / batch_shots
        if not np.all(np.isfinite(effective_visits)):
            raise ValueError("Effective precision must be finite")
    score_source = {
        "coverage_only": "none",
        "centralized_information": "current_disagreement",
        "stigmergic_information": "stored_marks",
    }[policy]
    table = None
    if policy != "coverage_only":
        supplied = current_scores if policy == "centralized_information" else marks
        table = _nonnegative_array(supplied, score_source, ndim=2)
        if table.shape != counts.shape:
            raise ValueError("Information scores must match the visits shape")
    windows, settings = np.nonzero(np.broadcast_to(legal[:, None], counts.shape))
    exposure = effective_visits[windows, settings]
    normalized = np.zeros(len(windows))
    if table is not None:
        values = table[windows, settings]
        scale = float(values.max())
        if scale:
            normalized = values / scale
            normalized /= normalized.sum()
    adjusted = normalized / (1 + exposure)
    scheduled_exploration = (int(step) + 1) % EXPLORATION_PERIOD == 0
    if scheduled_exploration or policy == "coverage_only" or not np.any(normalized):
        choices = np.flatnonzero(np.isclose(exposure, exposure.min(), rtol=1e-12, atol=1e-15))
        reason = (
            "scheduled_exploration"
            if scheduled_exploration
            else "coverage_only"
            if policy == "coverage_only"
            else "zero_information_coverage"
        )
    else:
        choices = np.flatnonzero(np.isclose(adjusted, adjusted.max(), rtol=1e-12, atol=1e-15))
        reason = "information_exploitation"
    draw = np.asarray(rng.random())
    if draw.ndim or not np.isfinite(draw) or not 0 <= draw < 1:
        raise ValueError("Scout RNG must return one uniform scalar in [0, 1)")
    index = int(choices[min(int(float(draw) * len(choices)), len(choices) - 1)])
    window, setting = int(windows[index]), int(settings[index])
    metadata = {
        "policy": policy,
        "step": int(step),
        "selection": reason,
        "exploration": scheduled_exploration,
        "exploration_period": EXPLORATION_PERIOD,
        "score_source": score_source,
        "raw_score": None if table is None else float(table[window, setting]),
        "normalized_score": float(normalized[index]),
        "penalized_score": float(adjusted[index]),
        "effective_visits": float(exposure[index]),
        "visits": float(counts[window, setting]),
        "observed_shots": None if precision is None else float(precision[window, setting]),
        "legal_action_count": len(windows),
        "tie_count": len(choices),
        "scout_uniform": float(draw),
        "uncertainty_scope": "predictive_disagreement_heuristic",
    }
    return window, setting, metadata
