"""Explicit, context-local opt-in for experimental two-site tomography.

The production recipes retain their historical three-/four-site validation.
An opt-in changes accepted dimensions only; it does not certify identifiability.
"""

from contextlib import contextmanager
from contextvars import ContextVar

_WIDTHS = ContextVar("quantum_swarms_window_widths", default=(3, 4))


def allowed_window_widths():
    return _WIDTHS.get()


@contextmanager
def allow_two_site_windows():
    """Accept complete two-site tables within this context, restoring on exit.

    This scope is local to the current thread/context. New worker processes must
    opt in themselves; no imported functions or process-global defaults change.
    """
    token = _WIDTHS.set((2, 3, 4))
    try:
        yield
    finally:
        _WIDTHS.reset(token)
