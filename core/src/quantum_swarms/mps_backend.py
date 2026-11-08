"""Optional shared global MPS inference using the preserved original JAX model."""

import importlib.util
from pathlib import Path

import numpy as np

from .physics import MPS, SETTINGS


def original_model():
    path = Path(__file__).resolve().parents[2] / "model.py"
    if not path.is_file():
        raise ValueError("MPS backend requires a repository checkout with the original model.py")
    spec = importlib.util.spec_from_file_location("quantum_swarm_original_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ising_mps(n):
    """Trusted large-chain Nature builder. Conversion does not expose tensors to policies."""
    import quimb.tensor as qtn

    # quimb uses spin-1/2 operators: this is H=-sum ZZ-sum X, as in the small builder.
    hamiltonian = qtn.MPO_ham_ising(n, j=-4.0, bx=2.0)
    # A fixed initial product MPS makes preparation reproducible across run seeds.
    initial = qtn.MPS_computational_state("0" * n)
    solver = qtn.DMRG2(hamiltonian, bond_dims=[8, 16, 32], cutoffs=1e-10, p0=initial)
    solver.solve(tol=1e-9, verbosity=0)
    state = solver.state
    state.normalize()
    arrays = []
    for i in range(n):
        indices = ([state.bond(i - 1, i)] if i else []) + [state.site_ind(i)]
        indices += [state.bond(i, i + 1)] if i < n - 1 else []
        array = np.asarray(state[i].transpose(*indices).data)
        left = state.bond_size(i - 1, i) if i else 1
        right = state.bond_size(i, i + 1) if i < n - 1 else 1
        arrays.append(array.reshape(left, 2, right))
    return MPS(arrays)


class GlobalMPSModel:
    """One global candidate. Scouts add counts; stitchers make local tensor repairs."""

    def __init__(self, n, bond_dimension=4, seed=0, learning_rate=0.03):
        import jax
        import jax.numpy as jnp
        import optax

        self.model = original_model()
        self.n = n
        self.params = self.model.random_params(n, bond_dimension, seed=seed)
        self.counts = np.zeros((n - 2, 27, 8))
        self.optimizer = optax.adam(learning_rate)
        self.optimizer_state = self.optimizer.init(self.params)
        self._cache = None
        self.last_loss = None
        self.update_steps = 0

        @jax.jit
        def step(params, optimizer_state, counts, mask):
            loss, gradients = jax.value_and_grad(self.model.nll)(
                params, windows=list(range(n - 2)), counts=counts
            )
            gradients = [(mask[i] * re, mask[i] * im) for i, (re, im) in enumerate(gradients)]
            updates, optimizer_state = self.optimizer.update(gradients, optimizer_state, params)
            updates = [(mask[i] * re, mask[i] * im) for i, (re, im) in enumerate(updates)]
            return optax.apply_updates(params, updates), optimizer_state, loss

        self._step = step
        self._jnp = jnp

        @jax.jit
        def predict_all(params):
            arrays = self.model.tensors(params)
            left, right = self.model.envs(arrays)
            probabilities = []
            rotations = jnp.asarray(self.model.U_ALL)
            for window in range(n - 2):
                rho = self.model.patch_rdm(arrays, left, right, window)
                probabilities.append(
                    jnp.real(jnp.einsum("bij,jk,bik->bi", rotations, rho, rotations.conj()))
                )
            return jnp.stack(probabilities)

        self._predict_all = predict_all

    def update(self, window, setting, counts):
        self.counts[window, SETTINGS.index(setting)] += [counts[f"{i:03b}"] for i in range(8)]

    def predict(self, window, setting):
        if self._cache is None:
            # Parameters, not observed counts, determine these probabilities. Share one
            # environment contraction across every window until a repair changes them.
            p = np.maximum(np.asarray(self._predict_all(self.params)), 0)
            self._cache = p / p.sum(axis=-1, keepdims=True)
        return self._cache[window, SETTINGS.index(setting)]

    def repair(self, window, steps):
        mask = (
            np.ones(self.n)
            if window is None
            else np.array(
                [
                    float(max(0, window - 1) <= site < min(self.n, window + 4))
                    for site in range(self.n)
                ]
            )
        )
        for _ in range(steps):
            self.params, self.optimizer_state, loss = self._step(
                self.params,
                self.optimizer_state,
                self._jnp.asarray(self.counts),
                self._jnp.asarray(mask),
            )
        self.last_loss = float(loss)
        if not np.isfinite(self.last_loss):
            raise ValueError("Non-finite MPS loss; preserve the failed run as inconclusive")
        self.update_steps += steps
        self._cache = None
        return self.last_loss

    def candidate(self):
        return MPS([np.asarray(a) for a in self.model.tensors(self.params)])
