"""Optional shared global MPS inference using the preserved original JAX model."""

import importlib.util

import numpy as np

from ._source_paths import original_model_path
from .physics import MPS, SETTINGS


def original_model():
    path = original_model_path()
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


def ising_defect_mps(n, lo=None, hi=None, bx_bulk=6.0, bx_defect=2.0, j=4.0):
    """Trusted Nature: transverse Ising chain whose middle fifth sits at the reference
    coupling (j=4, bx=2, spin-1/2 operators) inside a strongly paramagnetic bulk (bx=6).

    A localised, more entangled region in an otherwise easy chain: the case where
    adaptive allocation has something to find. At n=50 the half-chain entropy is ~0.55
    inside the defect and ~0.06 in the bulk; a bond-4 compression keeps F ~ 0.999998.
    """
    import quimb.tensor as qtn

    lo = 2 * n // 5 if lo is None else lo
    hi = 3 * n // 5 if hi is None else hi
    hamiltonian = qtn.SpinHam1D(S=1 / 2)
    for i in range(n - 1):
        hamiltonian[i, i + 1] += -j, "Z", "Z"
    for i in range(n):
        hamiltonian[i] += -(bx_defect if lo <= i < hi else bx_bulk), "X"
    initial = qtn.MPS_computational_state("0" * n)
    solver = qtn.DMRG2(hamiltonian.build_mpo(n), bond_dims=[8, 16, 32], cutoffs=1e-10, p0=initial)
    solver.solve(tol=1e-9, verbosity=0)
    return _to_mps(solver.state, n)


def _to_mps(state, n):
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

    def __init__(self, n, bond_dimension=4, seed=0, learning_rate=0.03, fast_predict=True):
        self.fast_predict = bool(fast_predict)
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

        windows = list(range(n - 2))
        unitaries = jnp.asarray(self.model.U_ALL)

        @jax.jit
        def all_probs(params):
            # Predicted outcome probabilities for every window and setting: (n-2, 27, 8).
            tensors = self.model.tensors(params)
            left, right = self.model.envs(tensors)
            out = []
            for w in windows:
                rho = self.model.patch_rdm(tensors, left, right, w)
                out.append(jnp.real(jnp.einsum("bij,jk,bik->bi", unitaries, rho, unitaries.conj())))
            return jnp.stack(out)

        @jax.jit
        def train_loss(params, counts):
            return self.model.nll(params, windows=windows, counts=counts)

        self._step = step
        self._all_probs = all_probs
        self._train_loss = train_loss
        self._all_window_probs = all_probs
        self._jnp = jnp
        self._jax = jax
        self._optax = optax
        self._windows = windows
        self._bond_dimension = bond_dimension
        self._learning_rate = learning_rate
        self._parity_step = None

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
        if not self.fast_predict:
            # Preserve the per-window arithmetic of historical research recipes.
            if not isinstance(self._cache, dict):
                self._cache = {}
            if window not in self._cache:
                p = np.maximum(self.model.model_probs(self.params, window), 0)
                self._cache[window] = p / p.sum(axis=1, keepdims=True)
            return self._cache[window][SETTINGS.index(setting)]
        if self._cache is None or isinstance(self._cache, dict):
            # Historical research drivers invalidate predictions with an empty dict.
            # The unified backend rebuilds its complete table for either sentinel.
            # Parameters, not observed counts, determine these probabilities. Share one
            # environment contraction across every window until a repair changes them.
            p = np.maximum(np.asarray(self._predict_all(self.params)), 0)
            self._cache = p / p.sum(axis=-1, keepdims=True)
        return self._cache[window, SETTINGS.index(setting)]

    def window_residuals(self, gate=1.0):
        """Noise-gated per-window misfit of the current candidate on all received counts.

        For each window, G = 2 * sum n log(n / (N p)) over its measured settings is the
        likelihood-ratio statistic against the saturated (empirical) model. If the
        candidate were correct, G would be roughly chi-squared with 7 degrees of freedom
        per measured setting. The returned value is the per-shot excess
        max(0, G - gate * 7k) / (2 N); zero where nothing was measured. Uses only
        training counts and the candidate, never the hidden state.
        """
        p = np.maximum(np.asarray(self._all_window_probs(self.params)), 1e-12)
        p = p / p.sum(axis=2, keepdims=True)
        counts = self.counts
        per_setting = counts.sum(axis=2, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            empirical = np.where(counts > 0, counts / np.maximum(per_setting, 1), 1.0)
            g = 2 * np.where(counts > 0, counts * np.log(empirical / p), 0.0).sum(axis=(1, 2))
        settings_seen = (per_setting[:, :, 0] > 0).sum(axis=1)
        shots = counts.sum(axis=(1, 2))
        excess = np.maximum(0.0, g - gate * 7 * settings_seen) / (2 * np.maximum(shots, 1))
        return np.where(shots > 0, excess, 0.0), g, settings_seen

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

    def window_probs(self, window):
        """One window's prediction table; fast mode may populate the whole cache."""
        self.predict(window, SETTINGS[0])
        return self._cache[window]

    def all_probs(self):
        """Agent-visible model predictions for all windows; uses no hidden state."""
        p = np.maximum(np.asarray(self._all_probs(self.params)), 0)
        return p / p.sum(axis=2, keepdims=True)

    def train_loss(self):
        """Negative log-likelihood per shot on the posted training counts."""
        return float(self._train_loss(self.params, self._jnp.asarray(self.counts)))

    def parity(self):
        """The candidate's own predicted global X-parity; a model prediction, not Nature."""
        return float(self.model.parity_x(self.params))

    def fit_with_parity(self, target, steps, weight=5.0, restart_seed=None):
        """Global refit on the posted counts plus a measured X-parity term.

        `target` must come from a charged lab measurement. With `restart_seed` the
        candidate restarts from fresh random tensors instead of its current state.
        """
        jax, jnp, optax = self._jax, self._jnp, self._optax
        optimizer = optax.adam(self._learning_rate)
        if self._parity_step is None:

            @jax.jit
            def parity_step(params, optimizer_state, counts, goal, strength):
                def loss(p):
                    fit = self.model.nll(p, windows=self._windows, counts=counts)
                    # strength = 0 gives a plain global refit (the H3 control).
                    return fit + strength * (self.model.parity_x(p) - goal) ** 2

                value, gradients = jax.value_and_grad(loss)(params)
                updates, optimizer_state = optimizer.update(gradients, optimizer_state, params)
                return optax.apply_updates(params, updates), optimizer_state, value

            self._parity_step = parity_step
        if restart_seed is not None:
            self.params = self.model.random_params(
                self.n, self._bond_dimension, seed=restart_seed
            )
        state = optimizer.init(self.params)
        counts = jnp.asarray(self.counts)
        for _ in range(steps):
            self.params, state, value = self._parity_step(
                self.params, state, counts, jnp.asarray(float(target)), jnp.asarray(float(weight))
            )
        self.last_loss = float(self._train_loss(self.params, counts))
        if not np.isfinite(self.last_loss):
            raise ValueError("Non-finite loss after parity refit; keep the run as inconclusive")
        self.update_steps += steps
        self._cache = None
        return float(value)

    def candidate(self):
        return MPS([np.asarray(a) for a in self.model.tensors(self.params)])
