# Numerical engine snapshot (commit ff56fb9)

This folder is a copy of the Quantum Swarm numerical engine at commit
`ff56fb9a6f53d027f373ec1c319afce36c967815`, the version used for the quench, matched-record and two-core runs in
`paper/revision`. It contains the engine package (`src/quantum_swarms`), the research scripts used for those runs
(`scripts/research`), the Guo-Yang benchmark code (`benchmark/guo_yang/*.py`), the project file and lock file, and
the MIT licence of the Quantum Swarm contributors (`LICENSE`).

To rerun fits, from the repository root:

```
cd paper/revision/engine
uv sync --extra research --locked
export QS_ENGINE_ROOT="$(pwd)"
```

Regenerating figures or checking quoted values needs only the archived results in `paper/revision`, not this engine.
