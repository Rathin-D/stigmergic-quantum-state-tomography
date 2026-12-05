"""Locate the unchanged numerical model in current, historical and packaged layouts."""

from pathlib import Path


def original_model_path(checkout=None):
    """Return the actual model source, never an import shim.

    Explicit checkouts may use either repository layout. Without one, also support
    an installed wheel and the existing ``source/original`` run snapshot layout.
    """
    if checkout is not None:
        root = Path(checkout).resolve()
        candidates = (root / "legacy/original/model.py", root / "model.py")
    else:
        package = Path(__file__).resolve().parent
        root = package.parents[1]
        candidates = (
            root / "legacy/original/model.py",
            package / "_original_model.py",
            package.parent / "original/model.py",
            root / "model.py",
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise ValueError(
        "Original model source not found; expected legacy/original/model.py, "
        "a historical root model.py, a saved source/original/model.py, "
        "or the wheel's quantum_swarms/_original_model.py"
    )
