"""The shared global state (an MPS) and the likelihood of the posted data under it.
Written in JAX so stitchers can follow gradients."""
import itertools
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
SDG = np.diag([1, -1j])
ROT = {"Z": np.eye(2), "X": H, "Y": H @ SDG}
SETTINGS = ["".join(s) for s in itertools.product("XYZ", repeat=3)]          # 27
U_ALL = np.stack([np.kron(np.kron(ROT[s[0]], ROT[s[1]]), ROT[s[2]]) for s in SETTINGS])


def bond_dims(L, chi):
    return [1] + [min(chi, 2 ** i, 2 ** (L - i)) for i in range(1, L)] + [1]


def random_params(L, chi, seed=0, scale=0.3):
    rng = np.random.default_rng(seed)
    D = bond_dims(L, chi)
    out = []
    for i in range(L):
        shape = (D[i], 2, D[i + 1])
        A = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        A *= scale / np.sqrt(D[i])
        if D[i] == D[i + 1]:                   # start near a product state |+...+>-like
            eye = np.zeros(shape, complex)
            for a in range(D[i]):
                eye[a, 0, a] = eye[a, 1, a] = 1 / np.sqrt(2)
            A += eye
        out.append((jnp.asarray(A.real), jnp.asarray(A.imag)))
    return out


def tensors(params):
    return [re + 1j * im for re, im in params]


def envs(As):
    L = len(As)
    left = [jnp.ones((1, 1), complex)]
    for A in As:
        E = jnp.einsum("ab,asc,bsd->cd", left[-1], A, A.conj())
        left.append(E / jnp.trace(E))
    right = [jnp.ones((1, 1), complex)]
    for A in reversed(As):
        E = jnp.einsum("asc,bsd,cd->ab", A, A.conj(), right[-1])
        right.append(E / jnp.trace(E))
    right = right[::-1]                         # right[i] = environment right of site i-1
    return left, right


def patch_rdm(As, left, right, w):
    """Density matrix (8x8) of sites w, w+1, w+2."""
    T = left[w][:, :, None, None]
    for i in range(w, w + 3):
        A = As[i]
        T = jnp.einsum("cdPQ,cse,dtf->efPsQt", T, A, A.conj())
        e, f, P, s, Q, t = T.shape
        T = T.reshape(e, f, P * s, Q * t)
    rho = jnp.einsum("efPQ,ef->PQ", T, right[w + 3])
    return rho / jnp.trace(rho)


def nll(params, windows, counts):
    """Negative log-likelihood per shot of all posted counts.
    windows: list of window starts; counts: array (n_windows, 27, 8)."""
    As = tensors(params)
    left, right = envs(As)
    total = 0.0
    for k, w in enumerate(windows):
        rho = patch_rdm(As, left, right, w)
        p = jnp.real(jnp.einsum("bij,jk,bik->bi", U_ALL, rho, U_ALL.conj()))
        total = total - jnp.sum(counts[k] * jnp.log(jnp.clip(p, 1e-12)))
    return total / jnp.maximum(jnp.sum(counts), 1.0)


def model_probs(params, w):
    As = tensors(params)
    left, right = envs(As)
    rho = patch_rdm(As, left, right, w)
    return np.real(np.einsum("bij,jk,bik->bi", U_ALL, np.asarray(rho), U_ALL.conj()))


def to_quimb(params):
    import quimb.tensor as qtn
    As = [np.asarray(A) for A in tensors(params)]
    arrays = [As[0][0]] + [A for A in As[1:-1]] + [As[-1][:, :, 0]]
    arrays[0] = arrays[0].T if False else arrays[0]          # (phys, right) -> need (right, phys)
    arrays[0] = As[0][0].T                                    # (right, phys)
    arrays[-1] = As[-1][:, :, 0]                              # (left, phys)
    mids = [A.transpose(0, 2, 1) for A in As[1:-1]]           # (left, right, phys)
    return qtn.MatrixProductState([arrays[0]] + mids + [arrays[-1]], shape="lrp")


def parity_x(params):
    """Model value of the global X-parity <X X ... X>, normalised. Used only after escalation."""
    As = tensors(params)
    X = jnp.array([[0., 1.], [1., 0.]])
    E = jnp.ones((1, 1)); N = jnp.ones((1, 1))
    for A in As:
        E = jnp.einsum("ab,asc,st,btd->cd", E, A, X, A.conj())
        N = jnp.einsum("ab,asc,bsd->cd", N, A, A.conj())
        s = jnp.abs(N).max(); E = E / s; N = N / s
    return jnp.real(E[0, 0] / N[0, 0])
