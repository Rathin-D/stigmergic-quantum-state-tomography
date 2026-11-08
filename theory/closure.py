"""Map the four boundary sectors to actual open and wrapped marginals."""
import csv
import itertools

import numpy as np
from scipy.linalg import svdvals

from fisher import local_view
from production import DATA


def amplitudes(a, n):
    dim = a.shape[-1]
    paths = np.eye(dim, dtype=complex)[None]
    for _ in range(n):
        paths = np.einsum("xab,sbc->xsac", paths, a).reshape(-1, dim, dim)
    return paths.reshape(-1, dim**2)


def evaluate(n, width, a, tag, seed=""):
    paths = amplitudes(a, n)
    u, s, vh = np.linalg.svd(paths, full_matrices=False)
    assert s[-1] > 1e-12*s[0]
    true = u.conj().T @ np.trace(paths.reshape(-1, 2, 2), axis1=1, axis2=2)
    true /= np.linalg.norm(true)
    sigma = np.outer(true, true.conj())
    size = len(sigma)
    tests = [np.eye(size)[i:i+1].T @ np.eye(size)[j:j+1] for i, j in itertools.product(range(size), repeat=2)]
    tests = [t for k in range(size) for t in tests if t[k, k]] + [
        t for i in range(size) for j in range(i+1, size)
        for t in ((tests[i*size+j] + tests[j*size+i])/np.sqrt(2),
                  1j*(tests[i*size+j] - tests[j*size+i])/np.sqrt(2))
    ]
    blocks, errors = [], []
    for i in range(n):
        rolled = u.reshape((2,)*n + (size,)).transpose(
            list(range(i, n)) + list(range(i)) + [n]).reshape(-1, size)
        m = local_view(rolled, 0, width, n)
        obs = np.einsum("aek,tkl,bel->tab", m, tests, m.conj(), optimize=True)
        blocks.append(np.concatenate([obs.real.reshape(len(tests), -1),
                                      obs.imag.reshape(len(tests), -1)], axis=1).T)
        err = np.einsum("aek,kl,bel->ab", m, np.eye(size)/size-sigma, m.conj(), optimize=True)
        errors.append(np.linalg.norm(err))
    r = []
    for arm, selection in (("open", slice(n-width+1)), ("ring", slice(n))):
        spectrum = svdvals(np.vstack(blocks[selection]))
        good = spectrum > 1e-10*spectrum[0]
        r.append(dict(case=tag, n=n, L=width, seed=seed, arm=arm, rank=good.sum(),
                      sigma_min_nonzero=spectrum[good][-1], sigma_max=spectrum[0],
                      max_mixture_rdm_error=max(errors[selection]), mixture_F=1/size,
                      mixture_purity=1/size))
    return r


def main():
    results = []
    for n in (10, 14, 18):
        for g in (-0.5, -1.0):
            a = np.array([[[0, 0], [1, 1]], [[1, g], [0, 0]]])
            results.extend(evaluate(n, 4, a, f"Wolf g={g}"))
    for seed in range(3):
        rng = np.random.default_rng(seed)
        a = rng.standard_normal((2, 2, 2)) + 1j*rng.standard_normal((2, 2, 2))
        a /= np.linalg.norm(a)
        results.extend(evaluate(10, 4, a, "random TI qubit MPS", seed))
    with (DATA / "F-closure.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row)


if __name__ == "__main__":
    main()
