"""Pauli likelihood Fisher spectra in coordinates of unit state displacement."""
import csv
import itertools

import numpy as np
from scipy.linalg import null_space, svdvals

from production import C, DATA, ROOT


def dense(tensors):
    state = np.ones((1, 1), dtype=complex)
    for tensor in tensors:
        state = np.tensordot(state, tensor, axes=1).reshape(-1, tensor.shape[-1])
    return state[:, 0]


def matched_tangent(tensors):
    """Complex orthonormal tangent basis for normalized states modulo phase."""
    center = [a.copy() for a in tensors]
    tangent = []
    for i in range(len(center)):
        left, physical, right = center[i].shape
        q, r = np.linalg.qr(center[i].reshape(left*physical, right), mode="complete")
        for a, b in itertools.product(range(right, left*physical), range(right)):
            change = np.zeros((left*physical, right), dtype=complex)
            change[:, b] = q[:, a]
            tangent.append(dense(center[:i] + [change.reshape(left, physical, right)] + center[i+1:]))
        center[i] = q[:, :right].reshape(left, physical, right)
        if i+1 < len(center):
            center[i+1] = np.tensordot(r[:right], center[i+1], axes=1)
    return np.column_stack(tangent)


def local_view(states, start, width, n):
    order = list(range(start, start+width)) + list(range(start)) + list(range(start+width, n))
    return states.reshape((2,)*n + (-1,)).transpose(order + [n]).reshape(2**width, -1, states.shape[-1])


def jacobian(psi, tangent, n, width):
    from quantum_swarms.physics import basis

    settings = [basis(s) for s in C.G.settings(width)]
    blocks = []
    for i in range(n-width+1):
        wave = local_view(psi[:, None], i, width, n)[:, :, 0]
        variants = local_view(tangent, i, width, n)
        cross = np.einsum("aek,be->abk", variants, wave.conj())
        rotated = np.einsum("sao,abk,sbo->sok", np.conj(settings), cross, settings, optimize=True)
        amplitudes = np.einsum("sao,ae->soe", np.conj(settings), wave)
        p = np.sum(abs(amplitudes)**2, axis=-1)
        assert p.min() > 0
        blocks.append(2*np.concatenate((rotated.real, -rotated.imag), axis=-1).reshape(p.size, -1)
                      / np.sqrt(p.reshape(-1, 1)))
    return np.vstack(blocks)


def measure(psi, tangent, n, width, chi, seed, chart):
    np.testing.assert_allclose(tangent.conj().T @ tangent, np.eye(tangent.shape[1]), atol=2e-10)
    np.testing.assert_allclose(psi.conj() @ tangent, 0, atol=2e-10)
    j = jacobian(psi, tangent, n, width)
    spectrum = svdvals(j)**2
    spectrum = np.pad(spectrum, (0, j.shape[1] - len(spectrum)))
    keep = spectrum > spectrum[0] * 1e-18
    positive = spectrum[keep]
    label = f"N{n}-L{width}-chi{chi}-seed{seed}-{chart}"
    return label, spectrum, dict(N=n, L=width, chi=chi, seed=seed, chart=chart,
                                 directions=len(spectrum), null=np.sum(~keep), lambda_min=positive[-1],
                                 lambda_median=np.median(positive), lambda_max=positive[0],
                                 inverse_trace=sum(1/positive), inverse_trace_per_site=sum(1/positive)/n)


def main():
    C.G.use_hans(ROOT.parent / "hans")
    rows, spectra = [], {}
    for n, width, chi in [(n, 3, chi) for n in (8, 10, 12) for chi in (3, 4, 5)] + [
            (n, 4, chi) for n in (8, 10) for chi in (6, 7, 8)]:
        for seed in range(3):
            tensors = C.random_target(n, chi, seed)
            psi = dense(tensors)
            charts = [("matched", matched_tangent(tensors))]
            if (n, width, chi) == (8, 3, 3):
                charts.append(("oversized-16", null_space(psi.conj()[None, :])))
            for chart, tangent in charts:
                label, spectrum, row = measure(psi, tangent, n, width, chi, seed, chart)
                rows.append(row)
                spectra[label] = spectrum
                print(row, flush=True)
    np.savez_compressed(DATA / "D-spectra.npz", **spectra)
    with (DATA / "D-spectra.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
