"""Check the ordinary state truncation bound on the shared target ensemble."""
import csv

import numpy as np

from fisher import dense
from production import C, DATA


def check(n, chi, rank, seed):
    psi = dense(C.random_target(n, chi, seed))
    original_tails = []
    residual = psi.reshape(1, -1)
    projected_tails, kept = [], []
    for cut in range(1, n):
        original_s = np.linalg.svd(psi.reshape(2**cut, -1), compute_uv=False)
        original_tails.append(sum(original_s[rank:]**2))
        u, s, vh = np.linalg.svd(residual.reshape(residual.shape[0]*2, -1), full_matrices=False)
        keep = min(rank, len(s))
        kept.append(u[:, :keep].reshape(residual.shape[0], 2, keep))
        projected_tails.append(sum(s[keep:]**2))
        residual = s[:keep, None]*vh[:keep]
    guess = dense(kept + [residual.reshape(-1, 2, 1)])
    loss = 1-abs(np.vdot(guess, psi))**2/np.vdot(guess, guess).real
    np.testing.assert_allclose(loss, sum(projected_tails), atol=2e-12)
    assert loss <= sum(original_tails)+2e-12
    return dict(N=n, target_bond=chi, retained_bond=rank, seed=seed, one_minus_F=loss,
                sum_discarded_on_original_cuts=sum(original_tails),
                sum_discarded_during_sweep=sum(projected_tails))


def main():
    rows = [check(10, 4, rank, seed) for rank in (2, 3) for seed in range(3)]
    with (DATA / "H-truncation.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
