"""An explicit physical direction invisible to first order in every window."""
import csv

import numpy as np
from scipy.linalg import null_space

from fisher import dense, local_view
from production import C, DATA, ROOT


def tables(psi, n, width):
    from quantum_swarms.physics import basis

    rotations = np.asarray([basis(s).conj() for s in C.G.settings(width)])
    result = []
    for i in range(n-width+1):
        m = local_view(psi[:, None], i, width, n)[:, :, 0]
        result.append(np.sum(abs(np.einsum("sao,ae->soe", rotations, m))**2, axis=-1))
    return np.array(result)


def main():
    C.G.use_hans(ROOT.parent / "hans")
    rows = []
    n, width, chi = 10, 3, 3
    for seed in range(3):
        psi = dense(C.random_target(n, chi, seed))
        left = null_space(psi.reshape(8, -1).conj().T)[:, 0]
        right = null_space(psi.reshape(-1, 8).conj())[:, 0]
        mid = np.eye(16)[0]
        d = np.kron(np.kron(left, mid), right)
        np.testing.assert_allclose(np.vdot(psi, d), 0, atol=1e-12)
        p = tables(psi, n, width)
        previous = None
        for t in (0.2, 0.1, 0.05, 0.025):
            plus = (psi+t*d)/np.sqrt(1+t*t)
            minus = (psi-t*d)/np.sqrt(1+t*t)
            q = tables(plus, n, width)
            f = abs(np.vdot(psi, plus))**2
            kl = C._kl(p, q)
            rows.append(dict(N=n, L=width, chi=chi, seed=seed, t=t, one_minus_F=1-f, KL=kl,
                             KL_local_exponent=np.log2(previous/kl) if previous else "",
                             F_loss_over_sqrt_KL=(1-f)/np.sqrt(kl),
                             max_plus_minus_probability_gap=np.max(np.abs(q-tables(minus, n, width)))))
            previous = kl
    with (DATA / "D-flat-path.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
