"""Count-only scout policies and the bounded Designer action contract."""

import json

import numpy as np

from .physics import SETTINGS

STRATEGIES = (
    "uniform",
    "random",
    "single_agent",
    "board_off",
    "stigmergic",
    "uncertainty",
    "uncertainty_trail",
)


def select_measurement(
    strategy, windows, visits, marks, rng, step, disagreement=None, disagreement_scale=10.0
):
    windows = np.asarray(windows, dtype=int)
    if strategy == "uniform":
        # Complete a pass over windows before advancing the Pauli setting.
        return int(windows[step % len(windows)]), int((step // len(windows)) % 27)
    if strategy == "uncertainty":
        # Query by committee: measure where the candidate MPS fits disagree most about the
        # outcome distribution. `disagreement` is (windows, 27) of mean pairwise TV between
        # candidates; it is computed from model predictions only, never from Nature.
        if disagreement is None:
            raise ValueError("uncertainty strategy needs a candidate disagreement table")
        curiosity = 1 / (1 + visits[windows].sum(axis=1))
        weights = disagreement_scale * disagreement[windows].max(axis=1) + curiosity
        window = int(rng.choice(windows, p=weights / weights.sum()))
        row = disagreement[window]
        # Most-disputed setting; among near-ties prefer the least measured one.
        near = np.flatnonzero(row >= row.max() - 1e-12)
        least = near[visits[window, near] == visits[window, near].min()]
        return window, int(rng.choice(least))
    if strategy == "random":
        window = int(rng.choice(windows))
    else:
        curiosity = 1 / (1 + visits[windows].sum(axis=1))
        weights = marks[windows] + curiosity
        window = int(rng.choice(windows, p=weights / weights.sum()))
    least_used = np.flatnonzero(visits[window] == visits[window].min())
    return window, int(rng.choice(least_used))


def validate_action(raw: str | dict, budget_left: int, n: int):
    action = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(action, dict) or set(action) != {"action", "args", "reason"}:
        raise ValueError("Expected exactly action, args, reason")
    if not isinstance(action["reason"], str) or not 1 <= len(action["reason"]) <= 2000:
        raise ValueError("Action requires a nonempty reason of at most 2000 characters")
    args = action["args"]
    if not isinstance(args, dict):
        raise ValueError("args must be an object")
    name = action["action"]
    if not isinstance(name, str):
        raise ValueError("action must be a string")
    allowed = {
        "measure_parity_x": {"shots"},
        "measure_patch": {"window", "setting", "shots"},
        "run_restart_test": {"n_fits"},
        "decline": set(),
    }
    if name not in allowed or set(args) != allowed[name]:
        raise ValueError("Unknown action or invalid argument keys")
    for key in ("shots", "window", "n_fits"):
        if key in args and (type(args[key]) is not int):
            raise ValueError(f"{key} must be an integer")
    if "shots" in args and not 1 <= args["shots"] <= budget_left:
        raise ValueError("Requested shots exceed budget or are not positive")
    if name == "measure_patch" and (
        not 0 <= args["window"] <= n - 3 or args["setting"] not in SETTINGS
    ):
        raise ValueError("Invalid patch or Pauli setting")
    if name == "run_restart_test" and not 2 <= args["n_fits"] <= 8:
        raise ValueError("Restart count must be between 2 and 8")
    return action


def execute_designer_action(raw, *, board, round_number, budget_left, n, handlers, parents=()):
    """Validate a proposal, retain rejection evidence, and dispatch only granted capabilities.

    Callers supply handlers; this function has no Nature access. A rejected action returns
    None and never reaches a handler. The lab still enforces its budget at execution time.
    """
    request = board.append(
        round_number, "designer", "action_request", {"proposal": raw}, parents=parents
    )
    try:
        action = validate_action(raw, budget_left, n)
        if action["action"] == "decline":
            result = {"declined": True}
        elif action["action"] not in handlers:
            raise ValueError("Action has no granted executor capability")
        else:
            result = handlers[action["action"]](**action["args"])
    except (ValueError, TypeError, PermissionError) as error:
        board.append(
            round_number,
            "executor",
            "action_rejected",
            {
                "error": str(error),
                "budget_left_at_validation": budget_left,
            },
            parents=[request],
        )
        return None
    event = board.append(
        round_number,
        "executor",
        "action_executed",
        {
            "action": action,
            "result": result,
        },
        parents=[request],
    )
    return result, event
