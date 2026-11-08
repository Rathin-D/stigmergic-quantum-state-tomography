# Rathin's independent theory notes

Baseline `d62deafd3fca1dfc9692bf7422f7a5d32f724541` (`benchmark`), production fitter
`979ab581f1dd89a2532b3677638f9f1c54f3ee5e` (sibling checkout `../hans`). The baseline has
neither the previous theory notes nor the scripts named in step 1. I used the shared recap
in [the part 2 prompt](../../THEORY_PROMPT_2.md) and made independent calculations. The
specified setup test ended in **ALL OK** with `python benchmark/guo_yang/test_mixed_fit.py --hans ../hans`. The sibling checkout shares the first clone's Git objects and is pinned at the requested commit. [Setup log](data/setup.txt)

All commands start at the repository root with the setup virtual environment active.
`nproc` was unavailable on macOS. Python's `os.cpu_count()` reported the available logical
core count in [the environment log](data/environment.txt). For the commands below, set
`PYTHONDONTWRITEBYTECODE=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
JAX_PLATFORMS=cpu` and point `NUMBA_CACHE_DIR` to a writable cache outside the source tree.
Independent cases ran in separate processes. Every new random target uses seeds 0–2.
The optimizer's start seed and, where relevant, the shot seed are recorded separately.

## A. Fit bond = chi vs fit bond 16

The fit-bond flag sets a cap on the size of the matrices in the matrix product state
(MPS). The fit holds the actual matrix sizes chosen by its initialization fixed.
Fidelity $F=|\langle\psi_{\rm target}|\psi_{\rm fit}\rangle|^2$ compares the whole
pure states. Excess training loss is the fit's mean negative log likelihood minus
the truth's on the same input. Held-out KL is the mean Kullback–Leibler divergence
between exact outcome distributions on longer windows excluded from the fit.

The bond-five, three-site fits already miss the target at the shorter chain length, where
the dimension bound below leaves open the possibility of unique recovery. Their strictly
positive training excess gives room for improvement. For the larger bond, six, dimension
counting gives an exact obstruction at every length in the grid, independently of what the
fitter returns. Lowering the cap greatly improves other cells. The archived comparison
uses the same target seeds and the original zone fits. That archive has no three-site
bond-six cap-16 cell.

Commands (the per-case CSV also records the exact production command, actual bond, start,
iterations, fidelity and losses).

```sh
python benchmark/theory/contrib/rathin/production.py A24 --workers 6
python benchmark/theory/contrib/rathin/production.py A48 --workers 6
python benchmark/theory/contrib/rathin/production.py A64 --workers 6
python benchmark/theory/contrib/rathin/compare_a.py > benchmark/theory/contrib/rathin/data/A-dimensions.txt
```

[24 sites](data/A24.csv) · [48 sites](data/A48.csv) · [64 sites](data/A64.csv) ·
[Joined per-seed comparison and diagnostics](data/A-comparison.csv)

### Dimension bound with the ends included

Write $b_i$ for the Schmidt rank across cut $i$, the number of terms in the
decomposition of the state into paired orthogonal left and right states. The
maximal-rank stratum of this open-chain MPS family has
$b_i=\min(\chi,2^i,2^{N-i})$ and $b_0=b_N=1$. The real dimension after removing
virtual changes of basis and the overall complex scalar is
$P=2\sum_{i=1}^N 2b_{i-1}b_i-2\sum_{i=1}^{N-1}b_i^2-2$.
Each invertible complex $b_i$-by-$b_i$ basis change uses $2b_i^2$ real dimensions.
Counting distinct Pauli strings of span at most $L$ gives
$M=4^L-1+(N-L)3\,4^{L-1}$ independent linear coordinates on the *ambient* window data.
One starts with all strings on the first window and then adds the strings with a
nonidentity factor on each newly included rightmost site.

The end $L$-site density matrices have rank at most $b_L$ and $b_{N-L}$. A
rank-$r$ density matrix on $q$ levels has real codimension $(q-r)^2$ inside
trace-one Hermitian matrices. For $N\ge 2L$ the two end windows are disjoint.
Their Pauli coordinates are independent subsets of the ambient coordinates, so
both codimensions reduce the upper bound on the differential rank. This gives
$M_{\rm edge}=M-(2^L-b_L)^2-(2^L-b_{N-L})^2$. At generic maximal-rank
points the differential rank is locally constant. The constant-rank theorem
then gives genuine nearby distinct pure states with exactly the same data if
$P>M_{\rm edge}$, with at least $P-M_{\rm edge}$ real parameters in the family.
The statement is about the continuously sampled ensemble, for which a proper
real-analytic rank-drop set has measure zero.

For $L=3,\chi=5$, the ambient count first forces ambiguity at $N=56$.
The end-rank count already forces it at $N=47$ and gives at least three
independent real directions at $N=48$. This can happen earlier if there are
additional constraints. The small-chain optimizer failures do not locate that
onset. [Count output and comparison table](data/A-dimensions.txt)

| N | L | Target bond | Matched F, seeds 0 / 1 / 2 | Zone cap-16 F, seeds 0 / 1 / 2 |
|---:|---:|---:|---|---|
| 24 | 3 | 3 | 0.999996 / 0.999981 / 1.000000 | 0.9925 / 0.9886 / 0.9870 |
| 24 | 3 | 4 | 0.999971 / 0.999859 / 0.999868 | 0.8810 / 0.9252 / 0.9208 |
| 24 | 3 | 5 | 0.727980 / 0.880969 / 0.933606 | 0.3334 / 0.6956 / 0.5652 |
| 24 | 3 | 6 | 0.431523 / 0.155351 / 0.506454 | — / — / — |
| 24 | 4 | 6 | 0.999995 / 0.999997 / 0.999985 | 0.9959 / 0.9963 / 0.9967 |
| 24 | 4 | 7 | 0.999943 / 0.999904 / 0.999904 | 0.9832 / 0.9865 / 0.9855 |
| 24 | 4 | 8 | 0.999776 / 0.999702 / 0.999377 | 0.9076 / 0.9263 / 0.9570 |
| 48 | 3 | 3 | 0.999997 / 0.999991 / 0.999996 | 0.9803 / 0.9726 / 0.9704 |
| 48 | 3 | 4 | 0.999887 / 0.999486 / 0.999576 | 0.6759 / 0.7507 / 0.7395 |
| 48 | 3 | 5 | 0.431632 / 0.680686 / 0.615062 | 0.0085 / 0.2002 / 0.2515 |
| 48 | 3 | 6 | 0.168176 / 0.037210 / 0.115307 | — / — / — |
| 48 | 4 | 6 | 0.999958 / 0.999847 / 0.999957 | 0.9858 / 0.9794 / 0.9865 |
| 48 | 4 | 7 | 0.999829 / 0.999753 / 0.999580 | 0.9203 / 0.9056 / 0.9151 |
| 48 | 4 | 8 | 0.998797 / 0.998510 / 0.998513 | 0.6679 / 0.6444 / 0.7769 |
| 64 | 3 | 5 | 0.246087 / 0.374685 / 0.434650 | 0.0051 / 0.0464 / 0.1195 |
| 64 | 3 | 6 | 0.051239 / 0.004683 / 0.035216 | — / — / — |

> **Claims (A)**
>
> - *proved* The rank restrictions at the ends lower the ambient count. For generic bond-five targets the three-site map has an exact ambiguity by 47 sites. Bond six is underdetermined at all the tested lengths.
> - *numerically supported* The matched cap strongly improves recovery for three-site bonds three and four and four-site bonds six through eight across the grid. Three-site bond five remains poor even at the shorter length, where the count alone is inconclusive.
> - *conjecture* At 24 sites, poor conditioning and initialization can account for part of the bond-five error. At 48 and 64 sites they can coexist with genuine ambiguity.
> - *falsified* The prediction that the standard matched-bond fit would return fidelity one at 48 sites for three-site bond five failed for all three targets. The ambient-only counting argument for excluding ambiguity up to 55 sites also fails.
> - *must not claim* A finite positive training excess certifies a second exact solution, or near-unit fidelity certifies uniqueness.
>
> **Predictions for the next experiments**
>
> Follow the smallest Jacobian directions around the truth at lengths straddling the edge-count crossing. Use a nonlinear continuation with a fixed nonzero state displacement to construct exact alternatives, and compare truth-near and data-built starts at the shorter length.

## B. Choosing the bond from longer-window data

I scanned caps $\chi-1,\chi,\chi+1,\chi+2,16$ at both three-site bond-four
and bond-five points at the shorter length in A. I reused A's matched fits.
For each frozen candidate I calculated the exact validation KL separately at
each start of a four-site window and averaged over the window starts. The
minimum-KL candidate, breaking ties toward smaller caps, is the reference.
For another candidate I subtract the reference loss at every window. I use
the sample standard deviation of these paired differences averaged in
consecutive complete blocks of four starts, divided by the square root of
the number of blocks. I accept the candidate if its mean difference on all
windows is within twice this standard error of zero, and select the smallest
accepted cap. The blocking accounts partly for overlapping windows. With
few blocks and exact validation probabilities this is a rule for trading
off typical spatial variation against bond, rather than a confidence
interval for true-state fidelity. The fidelity in the table is computed
after this choice.

```sh
python benchmark/theory/contrib/rathin/production.py B --workers 8
python benchmark/theory/contrib/rathin/select_bond.py
```

[Per-seed fit and validation windows](data/B.csv) · [Selection table](data/B-selection.csv)

Selecting the correct bond still left substantial state error at the harder point.
Both rules chose the target bond at every seed, including all three bond-five targets.

| Target bond | Target seed | Minimum-KL cap | Caps within the paired margin | Selected cap | Selected fidelity | Validation KL |
|---:|---:|---:|---|---:|---:|---:|
| 4 | 0 | 4 | 4 | 4 | 0.999971 | 6.69e-8 |
| 4 | 1 | 4 | 4, 5 | 4 | 0.999859 | 2.85e-7 |
| 4 | 2 | 4 | 4 | 4 | 0.999868 | 1.43e-7 |
| 5 | 0 | 5 | 5 | 5 | 0.727980 | 6.90e-4 |
| 5 | 1 | 5 | 5 | 5 | 0.880969 | 2.56e-4 |
| 5 | 2 | 5 | 5 | 5 | 0.933606 | 1.46e-4 |

> **Claims (B)**
>
> - *proved* The stated selection rule uses only the validation probabilities and the fitted candidates.
> - *numerically supported* Minimum KL and the paired-margin rule both select the matched cap on this scan. The cap-five result remains inaccurate despite correct selection.
> - *conjecture* Finite validation shots, a shorter measurement window, or an optimizer miss at one cap can move the selected cap away from the physical one.
> - *falsified* Correct bond selection is sufficient for near-unit state recovery at every point in this scan.
> - *must not claim* The paired spatial margin is a calibrated confidence interval, or the validation optimum estimates the true bond on hardware.
>
> **Predictions for the next experiments**
>
> Repeat the same selection with independently acquired longer-window validation shots and repeated starts at each cap. Compare the choices to untouched test windows, and in simulation check whole-state fidelity separately.

## C. Does the cap-16 fit improve with more optimization?

I ran the production central fit at three iteration caps on two exact-data
points from the zone map. I then restarted each longest fit from its frozen
tensors on the same counts with a stricter projected-gradient threshold
and relative objective-change threshold. The restart gives more iterations
and resets the optimizer's history. It tests whether more optimization can
improve the result, with neither the model nor the data changed.

If the displacement of the ket is first order in $t$ while the change in
each measured probability is $t^2 b+O(t^3)$, then at strictly positive
probabilities the KL along this direction is proportional to $t^4$.
The fidelity loss is proportional to $t^2$. The square-root relation
is a prediction for a path dominated by such a direction. A fit can also
move in directions with a linear data response, change which weak
direction dominates, or approach a distinct solution.

The restart uses a projected-gradient tolerance of `1e-10`, a relative
loss-change tolerance of `1e-15`, and an additional cap of 12,000
iterations. The two points are three-site windows at `(N, chi) = (24, 5)`
and `(32, 4)`. The fit cap is 16 throughout. The table lists fidelity
first and exact-data training excess second in each cell.

```sh
python benchmark/theory/contrib/rathin/production.py C --workers 8
printf '24 0\n24 1\n24 2\n32 0\n32 1\n32 2\n' |
  xargs -n 2 -P 6 python -u benchmark/theory/contrib/rathin/tight_c.py
python benchmark/theory/contrib/rathin/compare_c.py > benchmark/theory/contrib/rathin/data/C-table.md
```

[Standard runs and per-case commands](data/C.csv) · [Restart outputs and table](data/)

| N | Seed | Cap 500 | Cap 2,000 | Cap 20,000 | Tight restart |
|---:|---:|---|---|---|---|
| 24 | 0 | 0.31781, 5.08e-07 | 0.33217, 1.99e-08 | 0.33336, 1.57e-08 | 0.33970, 5.33e-11 |
| 24 | 1 | 0.68250, 5.41e-07 | 0.69454, 2.38e-08 | 0.69560, 1.08e-08 | 0.70030, 2.26e-10 |
| 24 | 2 | 0.54346, 4.66e-07 | 0.56438, 7.52e-09 | 0.56522, 5.45e-09 | 0.57483, 8.68e-11 |
| 32 | 0 | 0.72697, 5.64e-07 | 0.75007, 2.46e-08 | 0.75287, 1.21e-08 | 0.76582, 1.44e-10 |
| 32 | 1 | 0.81460, 4.49e-07 | 0.85117, 4.98e-09 | 0.85254, 3.82e-09 | 0.86535, 7.75e-11 |
| 32 | 2 | 0.83046, 4.79e-07 | 0.85468, 1.10e-08 | 0.85616, 7.99e-09 | 0.86786, 5.50e-11 |

Substantial fidelity loss survives every restart, despite the large reduction in
training mismatch. Every seed improved with extra work. The loss changed by
orders of magnitude while fidelity changed much less, so a single square-root
curve through the origin is an inadequate description of these entire trajectories.
The individual restart files record which fits hit the extra cap.

> **Claims (C)**
>
> - *proved* With exact data and a representable truth, the mean training KL is nonnegative and reaches zero at the truth. A positive KL at a fit means it has yet to reach that objective value.
> - *numerically supported* Every seed gained fidelity with larger budgets and again with the stricter restart. All endpoints still have sizable whole-state error.
> - *conjecture* Weakly visible directions explain part of the residual error. An exact ambiguity in the cap-16 family and slow motion along weak directions could coexist.
> - *falsified* Every fidelity failure in these exact-data cap-16 fits is attributable to missing information alone.
> - *must not claim* This continuation determines how much of the remaining loss is recoverable, or that a small training KL certifies exact ambiguity.
>
> **Predictions for the next experiments**
>
> Continue from a fitted endpoint and separately from a truth-near padded control. Profile the KL along the softest direction while reoptimizing regular directions. This distinguishes a finite loss barrier, a quartic rise and an exactly flat family.

## D. Fisher spectra, soft directions and chain length

The small spectra here can test for weak directions. They cannot measure
the large-chain plateau directly. The Fisher information is the curvature
of the exact window-data KL at the truth. Let $J$ be the derivative of all
Born probabilities with respect to a real coordinate vector of physical
state displacements. With positive probabilities $p$, the Hessian of the
sum of window and setting KLs is $I=J^\mathsf{T}\operatorname{diag}(1/p)J$.
The measured spectrum uses orthonormal physical tangent directions, so
each unit displacement has the same leading effect on state fidelity.
I remove the redundant tensor basis changes by varying each left-isometric
site tensor in its orthogonal complement, with orthonormal right block
states. The last site's complement removes norm and phase. The enlarged
comparison at eight sites uses the entire physical pure-state tangent,
which is allowed by cap 16 on that length. It avoids counting null tensor
parameters at a rank-deficient embedding as physical directions.

For a regular, locally identified fit with independent copies per setting,
local quadratic likelihood and normalized state coordinates give
$\mathbb{E}[1-F]\simeq S^{-1}\operatorname{Tr}(I^{-1})$ at large shots $S$.
A small Fisher eigenvalue means one direction contributes a large error.
The production shot routine samples each whole-register pattern and
reuses the bitstrings across windows. For this composite likelihood the
trace instead involves $I^{-1}BI^{-1}$, with $B$ the per-copy score
covariance including the cross-window terms. The regular exponent stays
the same if these matrices are finite and nonsingular. The independent
window formula describes the separate Ising scaling design.

There is an explicit first-order invisible direction at larger bond. Take
a normalized product of a ket on the first three sites, a middle product
state, and a ket on the last three sites. Choose both end kets orthogonal
to the corresponding reduced-state support of the truth. Every three-site
window traces out at least one entire end block, killing the interference
with the truth. The path $(|\psi\rangle+t|v\rangle)/\sqrt{1+t^2}$ uses a
bond increase of at most two. The two signs have identical measured
probabilities. Relative to the truth, the data change starts at $t^2$,
the KL at $t^4$ and $1-F=t^2/(1+t^2)$. This proves the existence of the
mechanism in a physical family and leaves open whether a production
optimizer actually follows that path.

A bulk with many weak directions and a boundary with smaller Schmidt ranks
can explain a rise followed by levelling of the error per site. If distant
parts contribute approximately additively to $-\log F$, with a bulk rate
$a$ and a lower error at the two ends, the leading finite-size curve is
$a-b/N$ with $b>0$. The regular analogue is a Fisher inverse trace with
a bulk contribution proportional to $N$ and a boundary deficit. The cap-16
zone map can also have a changing optimizer or representation error, so this
is a hypothesis for the shape. The end-to-end log fidelity should be tested
for a boundary offset and a stable bulk slope. A rapidly growing inverse
response to increasing bond could amplify the loss several-fold per bond
step. The measured factors are in E. The spectra below do not derive those
multipliers for the cap-16 optimizer.

All tested matched spectra had full column rank at the stated tolerance.
At eight sites with three-site windows and target bond three, each cap-16
physical spectrum had 265 numerically null directions out of 510. The
nonzero eigenvalues were also much softer than in the matched fit. For
example, at 12 sites with three-site windows, the matched inverse trace
per site is 2.64 / 2.37 / 1.57 at bond three, 7.92 / 18.05 / 11.72 at bond
four, and 128.46 / 197.52 / 147.17 at bond five, in target-seed order.
The example quartic path gave local KL exponents 3.90 / 3.98 / 3.96 at
its smallest step, with the two signs agreeing in the windows to roundoff.

The production shot comparison used the same 12-site bond-three targets
with three-site windows. At 10,000 copies per full-register pattern,
matched fidelities were 0.995329 / 0.995783 / 0.997544 and cap-eight
fidelities were 0.977840 / 0.958061 / 0.962233. The exact controls and
iteration data are in the CSV. One shot level compares errors, with the
shot exponent addressed in I.

```sh
python benchmark/theory/contrib/rathin/fisher.py
python benchmark/theory/contrib/rathin/flat_path.py
python benchmark/theory/contrib/rathin/production.py D --workers 6
```

The numerical rank cutoff is a relative singular-value threshold of
`1e-9`. Start seed is zero, as is the shot seed for the finite-copy fits.
[Summary of spectra](data/D-spectra.csv) · [All eigenvalues](data/D-spectra.npz) ·
[Quartic paths](data/D-flat-path.csv) · [Exact and shot fits](data/D.csv)

> **Claims (D)**
>
> - *proved* The KL Hessian is the probability Jacobian's weighted Gram matrix. The explicit larger-bond paths have quadratic data response and quartic KL whenever their second-order response is nonzero.
> - *numerically supported* Matched spectra are full rank in the tested sizes, with inverse response rising strongly with bond. Larger-bond fits are much more shot-sensitive on the paired check.
> - *conjecture* A bulk density of weak directions and better-conditioned edges explain some of the per-site rise and apparent levelling.
> - *falsified* All physical directions in the tested cap-16 space have a nonzero first-order response.
> - *must not claim* Numerical rank tests or the explicit path establish the large-chain loss multipliers, or that a first-order null direction through the truth is an exact ambiguity of the truth.
>
> **Predictions for the next experiments**
>
> Measure the smallest Fisher eigenvalues and the site weights of their eigenvectors at longer lengths. Test the boundary-offset prediction against the measured inverse trace and the exact-data log fidelity. Vary shot count using paired exact controls.

## E. Does the steepening mark a bond threshold?

A universal boundary at $\chi=2^{L-1}$ fails as a description of recovery
with a matched fit. Those two cells recover well at the measured lengths
in A, whereas the cap-16 curve turns down. Neither the small matched
spectra nor the bulk count indicates a first-order singularity precisely
at that bond. The counting balance is $2\chi^2=3\,4^{L-1}$, giving
$\chi_c=\sqrt{3/2}\,2^{L-1}$ at large $N$. Beyond the count the generic
model loses local identifiability. Below it there is capacity for full
rank, and conditioning and actual rank still need to be checked. This
count is distinct from $2^L\ge\chi^2$, the dimension condition for
injectivity of a *single* block, meaning that its products of site
matrices span the space of virtual boundary matrices.
[Generic block injectivity](https://quantum-journal.org/papers/q-2024-05-02-1331/)

For the four-site zone at the largest length, successive per-site error
ratios from target bond four upward are approximately
2.74, 4.52, 5.71 and 3.92. For three-site bonds three to four and
four to five they are 11.45 and 7.68. The quoted three-to-eight multiplier
misses the larger three-site step. The late-size ratios from 48 to 64
sites range from nearly flat in some cells to another substantial increase
in others. The archival table has too few sizes to establish a plateau.
These ratios use the rounded mean values in the zone report.

The zone curve therefore supports an empirical steepening at this fit cap
and these sizes. The stronger matched fits in A, the weak directions in
D, and the optimizer sensitivity in C give mechanisms that can move
where a practical fidelity threshold is crossed. Edge ranks change at
some powers of two, but the finite-size correction in A is already
enough to separate the first count obstruction from the proposed
universal recovery boundary.

```sh
python benchmark/theory/contrib/rathin/archived_checks.py E > benchmark/theory/contrib/rathin/data/E-zone.txt
```

[Zone rates and ratios](data/E-zone.txt) · [Matched comparison](data/A-comparison.csv) ·
[Matched Fisher spectra](data/D-spectra.csv)

> **Claims (E)**
>
> - *proved* The large-chain dimension comparison yields a necessary condition on the first-order rank, with the boundary correction from A at finite length.
> - *numerically supported* The cap-16 decline steepens over the tested bonds, and the matched fits move the fidelity crossing substantially. The measured step ratios vary with window size and bond.
> - *conjecture* The visible steepening is a practical crossover controlled by conditioning, model size and stopping criteria.
> - *falsified* The cap-16 fidelity drop defines a fit-bond-independent recovery boundary.
> - *must not claim* A universal integer threshold, a measured thermodynamic plateau, or full rank everywhere below the bulk count.
>
> **Predictions for the next experiments**
>
> Report the recovery curve against the actual fit bond, iteration tolerance and a fixed whole-state or per-site error criterion. A practical crossover should shift when the cap or criterion changes. A genuine first-order rank crossing should persist at fixed observation design across those changes.

## F. Ring closure, exact ambiguity and weak visibility

The proposed exact ambiguity for every injective ring fails. Open-chain
measurements omit the short path across the closing link, but can still
carry information about the link through the long path. For the Wolf
tensors used in the benchmark at $g=-0.5$, the long-path signal can be
exponentially small while still fixing the ideal pure state in exact
arithmetic.

Let $A^s$ be the site matrices, and let $G_m$ be the span of the kets
with amplitudes $\operatorname{Tr}(X A^{s_1}\cdots A^{s_m})$ as $X$
varies over closing matrices. Assume an injective block of length $L_0$,
meaning its products span all bond-$D$ matrices, and use windows
$L>L_0$ on a sufficiently long chain. The standard parent-Hamiltonian
intersection property gives $G_N$ as the common support allowed by
the open-window projectors. A parent Hamiltonian is the sum of local
projectors penalizing components outside these supports. Any positive
density operator with matching marginals has zero expectation of
each projector and hence lies in their common kernel. The open kernel
has Hilbert-space dimension $D^2$. This is a space of candidate kets.
The measured reduced density matrices impose further equations inside it.

For the wrapped windows, impose the same open-kernel condition in a
cyclically shifted ordering. Divide the ring into two blocks of length
at least $L_0$. For a ket in both kernels,
$\operatorname{Tr}(XAB)=\operatorname{Tr}(YBA)$ for all block products
$A,B$ and hence, by spanning, for all matrices $A,B$. The trace pairing
gives $XA=AY$ for every $A$. Setting $A$ to the identity gives $X=Y$.
Commuting with every matrix forces $X$ to be scalar, so the common kernel
is the ideal ray. The positive-density argument gives uniqueness among
all physical states under these assumptions. [Parent Hamiltonian argument, Theorem 10](https://arxiv.org/pdf/quant-ph/0608197)

For the Wolf example, each $A^s$ has rank one. An open-chain amplitude
is a product of nearest-neighbour factors times a closure coefficient
depending only on the first and last physical bits. The four sector kets
indexed by those bits are orthogonal. In unnormalized sector coordinates,
a prefix window can determine each diagonal and each first-bit coherence
at fixed last bit by solving a two-by-two system. To see this, fix the
last prefix bit to $b$ and trace out the remaining sites. Up to known
nonzero prefix factors, the result is a sum over the final bit $y$
weighted by $(T^{N-L})_{by}$ with
$T=\begin{pmatrix}1&1\\g^2&1\end{pmatrix}$. Varying $b$ gives both
equations. The suffix gives the other single-bit coherences. If $g$ is
nonzero and $|g|\ne1$, $T$ is invertible and the ideal state has nonzero
amplitude in every sector. Its measured coherences saturate the positivity
bound $|\rho_{ij}|^2\le\rho_{ii}\rho_{jj}$ on the edges of a connected
graph of sectors. In a Gram factorization, saturation makes the
corresponding vectors proportional with fixed relative phases. They
are therefore all proportional, fixing the entire rank-one matrix.
An open linear map can thus have a kernel on arbitrary Hermitian matrices
and still identify this positive pure density operator.

When $g=-1$ the Wolf model is still injective and the transfer has
rank one. The equal mixture on the four orthonormal sectors then has
the same open marginals as the ideal state. More generally, if the
open data admit the maximally mixed state on a $D^2$-dimensional
sector space, it has maximum entropy there and overlap $1/D^2$
with every pure ket in that space. This is the overlap of that choice
of estimate. The ideal state itself is compatible, so the overlap
of compatible estimates has no such upper cap.


For the qubit example at $g=-1$, the magnitudes of all amplitudes are
equal and the sign is a product of nearest-neighbour signs. The equal
mixture is obtained by dephasing both endpoint bits. An open window
containing one endpoint and leaving the opposite endpoint and its other
neighbour outside has vanishing coherence across a flip of the included
endpoint. Summing over the opposite bit cancels the two signs. Thus
dephasing leaves every such open marginal unchanged. There is a related
example for arbitrary $D$ using two virtual $D$-level halves per site
mapped isometrically to the physical site, with maximally entangled
pairs on the internal links. The exposed edge halves can have any
joint density matrix with the same two maximally mixed marginals.
That affine family has real dimension $(D^2-1)^2$ and contains the
maximally mixed estimate and the ideal closing pair.

I computed the linear map from Hermitian sector matrices to stacked
window density matrices with an orthonormal basis on both spaces.
At $g=-0.5$, the open and wrapped ranks are 12 and 16. At $g=-1$
they are 7 and 16. For four-site windows and $g=-0.5$, the open
maximum Frobenius difference between the equal mixture and the
truth falls from $2.06\times10^{-3}$ at 10 sites to $3.14\times10^{-7}$
at 18 sites. The wrapped difference stays near 0.416. The ratio of
transfer eigenvalues in magnitude is $1/3$, consistent with losing
a factor near $3^{-(N-L)}$ in the long-path signal. For all three random
translation-invariant controls the open map already has rank 16.
These measurements explain why the archival open fit can return
an overlap of 0.25 and the ring-aware fit can recover the ideal ket.
The two fits need not be related by an exact ambiguity at $g=-0.5$.
[Archived ring simulation](../../../guo_yang/results/ring-sim-20261103/FINDINGS.md)

```sh
python benchmark/theory/contrib/rathin/closure.py
```

[Singular values, ranks and mixture discrepancies](data/F-closure.csv).
The random controls use seeds 0–2. Wolf controls are deterministic.
Numerical ranks use a relative singular-value cutoff of `1e-10`.

> **Claims (F)**
>
> - *proved* The open parent kernel has dimension $D^2$ under the stated assumptions. Wrapped windows fix the ideal state. An exact fixed-point ambiguity exists, and the finite Wolf open-window data at $g=-0.5$ identify the ideal state through the nonzero long-path signal and positivity.
> - *numerically supported* The open mixture discrepancy decays sharply with size for the Wolf control. The wrapped measurements resolve a much larger signal.
> - *conjecture* At practical shot and optimizer tolerances, the open fit is effectively insensitive to the long-path signal in these rings.
> - *falsified* Injectivity alone forces every open-window experiment to have an exact $D^2$-sector ambiguity or a universal $1/D^2$ overlap cap.
> - *must not claim* A $1/D^2$ fitted overlap proves exact ambiguity, or that adding wrap windows makes a noisy mixed device state globally identifiable.
>
> **Predictions for the next experiments**
>
> Vary numerical tolerance and copies with and without wrap windows, and measure the loss of the explicit sector mixture on the same data. For Wolf parameters away from the fixed point, the precision needed to resolve the open-chain signal should grow rapidly with length.

## G. Does allowing a hidden partner spoil pure-state recovery?

A locally purified model gives each site a hidden partner and traces
all partners out after forming a pure matrix product state on the
enlarged chain. Partner size one forces a pure physical state. Partner
size two contains the pure model by using only one partner level.
A worse fit at partner size two therefore cannot be attributed to
an inability to represent the pure truth.

I used exact four-site probabilities on a 16-site random target of
bond four. Both arms used the data-built initialization with cap four
and the same start seed. The extra partner slot was seeded with the
standard small perturbation from the mixed simulation recipe. I used
the production mixed likelihood and measured whole-state fidelity
with the pure truth, physical purity `Tr(rho^2)`, training excess,
and longer-window KL.

```sh
printf '0\n1\n2\n' | xargs -n 1 -P 3 python -u benchmark/theory/contrib/rathin/purity_test.py
```

[Target seed 0](data/G-purity-t0.csv) · [Target seed 1](data/G-purity-t1.csv) ·
[Target seed 2](data/G-purity-t2.csv)

The mixed fit loses a small amount of fidelity at every seed. The
physical state remains close to pure. Each mixed endpoint has positive
training excess, and the embedded pure truth attains zero in exact
arithmetic. The observed decrease therefore leaves the question of
distinct exact mixed solutions open.

| Target seed | Partner-one fidelity | Partner-two fidelity | Partner-two purity |
|---:|---:|---:|---:|
| 0 | 0.99999993 | 0.999043 | 0.998088 |
| 1 | 0.99999984 | 0.998772 | 0.997548 |
| 2 | 0.99999970 | 0.999576 | 0.999155 |

> **Claims (G)**
>
> - *proved* The same-bond partner-two family contains the pure truth.
> - *numerically supported* Adding the partner reduces fidelity and purity slightly in every tested fit. All of those fits remain close to the pure target.
> - *conjecture* The residual partner weight is weakly constrained and slow to remove. A small partner amplitude changes the physical density only quadratically when the extra slot is orthogonal to the initial partner state.
> - *falsified* The production endpoints are insensitive to allowing an extra partner level at this tested point.
> - *must not claim* The small fidelity loss establishes that exact recovery requires a pure-state prior, or that partner-two fits always recover a pure target.
>
> **Predictions for the next experiments**
>
> Continue the mixed runs with a tighter stop, varying the initial partner amplitude, and profile candidate purity at fixed training KL. Compare against a pure-state parent witness wherever the measured window size supports one.

## H. Relay context and discarded boundary information

The empirical relay factor near five is a property of the tested fits.
There is a direct truncation bound for a fixed state, and a separate
stability problem for an optimizer receiving altered messages.

A boundary message is an environment matrix summarizing the part of
the chain outside a worker's region. A transfer map contracts one
intervening site and passes that matrix to the next site. Assume that,
after normalization, products of transfer maps contract differences
in boundary conditions as $C e^{-h/\xi}$ over $h$ intervening sites.
For a uniform mixing MPS, this is controlled asymptotically by the
largest decaying transfer eigenvalue. Its decay length $\xi$ also
governs connected correlations that couple to that mode. With stable
normalization and bounded local contractions, a window in the
interior then sees a density-matrix error bounded by a constant times
$e^{-h/\xi}$ times the boundary perturbation. This suggests padding
the measured region by order $\xi\log(C/\epsilon)$ on each side to
achieve a chosen local tolerance $\epsilon$. The bound assumes
uniform mixing and does not control whether the local likelihood
update is well conditioned. Entanglement controls the number and
weights of Schmidt components. It need not set the decay length.

For a trace-one positive Schmidt environment, discarding weight $w$
and renormalizing changes it by trace distance $w$. For the state
itself, consider a left-to-right tensor train singular-value
decomposition. Each step keeps the best rank-$r$ prefix in the
previously kept subspace. These subspaces, extended by the untouched
suffix, are nested. The squared norms discarded at each step sum
to the squared error of the unnormalized final projection. At each
cut the discarded norm is bounded by the original state's Schmidt
tail weight at that cut. Projecting an original rank-$r$ approximation
onto the already kept prefix cannot increase its error or rank.
After normalizing the final projected ket, its fidelity loss equals
the squared discarded norm, so $1-F\le\sum_i w_i$ in this
construction. [Tensor train truncation bound](https://doi.org/10.1137/090752286)

I checked that identity and inequality at 10 sites for target bond
four and retained ranks two and three, using all three seeds. The
relay instead fits new tensors after perturbing environments, often
repeatedly. To bound its paired loss by the sum of dropped weights
requires a stable map from messages to the resulting predictions
or state. In particular, a uniformly well-conditioned response
and a contractive iteration can bound amplification, but soft
directions and repeated updates can invalidate that assumption.
The archived measurements support the empirical factor for their
tested settings. [Archived relay tests](../../../guo_yang/results/step4-20261102/FINDINGS.md)

```sh
python benchmark/theory/contrib/rathin/truncation.py
python benchmark/theory/contrib/rathin/archived_checks.py H > benchmark/theory/contrib/rathin/data/H-archive.txt
```

[Per-seed direct truncations](data/H-truncation.csv) · [Archived comparisons](data/H-archive.txt)

> **Claims (H)**
>
> - *proved* The trace-distance statement and the direct sequential state-truncation bound hold under the construction above. Under uniform transfer contraction, boundary perturbations in local windows decay with padding.
> - *numerically supported* Direct truncation obeys the bound for every control seed. The archived relay runs reported a small empirical amplification over the weights they discarded.
> - *conjecture* The relevant transfer decay length predicts useful padding when the local inverse problem is stable.
> - *falsified* No universal numerical relay factor was tested here. The direct truncation experiment checks a different map.
> - *must not claim* The state-truncation bound proves the empirical relay coefficient, or that entanglement entropy alone predicts context width.
>
> **Predictions for the next experiments**
>
> Measure the change in the same update under controlled boundary perturbations versus padding and retained weight. Compare fitted transfer lengths and inverse sensitivities across gapped and critical cases. Repeat single-update and many-pass tests separately.

## I. Shot-noise exponents for matched and enlarged bonds

The archived Ising runs are at an oversized cap and finite shot counts.
They can be compared with the predicted powers, with both the exact-data
floor and how far the optimization ran taken into account.

Let $S$ be the copies per setting and write the empirical frequency
perturbation as $\eta=O_p(S^{-1/2})$. Near a regular truth the model
probabilities change as $Ju$, and locally fitting the likelihood gives
$u=O_p(S^{-1/2})$ if the information has a positive minimum eigenvalue.
The ket infidelity is quadratic in $u$, yielding an expected error
proportional to $S^{-1}$ under the regular moment assumptions in D.
At fixed $N$ the same power applies to $-\log(F)/N$ near the truth.

For a first-order invisible physical direction $t$, write the leading
probability change as $Ju+qt^2$. First fit the regular coordinates $u$.
The remaining weighted least-squares problem fits $q_\perp t^2$ to the
projected frequency noise, where the perpendicular component is taken
relative to the range of $J$. If $q_\perp\ne0$, the scalar optimum has
$t^2=\big[\langle q_\perp,\eta_\perp\rangle_p/\|q_\perp\|_p^2\big]_+$,
where $\langle\cdot,\cdot\rangle_p$ uses weights $1/p$ and the brackets
mean positive part. Provided the projected noise has a nondegenerate
limit, typical $t$ is of order $S^{-1/4}$ and the mean infidelity
contribution is of order $S^{-1/2}$. The population loss in this direction
is quartic. If the second-order response can be absorbed by regular
directions, a higher-order term or an exact ambiguity may govern
the result. Multiple directions, representation error and incomplete
optimization can give crossovers or a floor over finite shot counts.

I used the same production targets and arms as in D. The exact and
10,000-copy data are in D. The additional shot levels are 1,000 and
100,000 copies per full-register pattern, with the same shot seed.
The saved exponents are adjacent log slopes of $-\log(F)/N$. The
archival Ising data used independent window samples, so the statistical
design differs even though the two power predictions can apply to both.

```sh
python benchmark/theory/contrib/rathin/production.py I --workers 6
python benchmark/theory/contrib/rathin/archived_checks.py I > benchmark/theory/contrib/rathin/data/I-exponents.txt
```

[New shot fits](data/I.csv) · [Shot exponents and archived controls](data/I-exponents.txt)

The measured slopes vary between target seeds and shot decades. The
matched slopes are closer to one and the enlarged slopes closer to
one-half for every target across the sweep. Both arms improve with
shots over these levels. The archival Ising two-decade exponents
range from about 0.52 to 0.58 across sizes and methods.

| Target seed | Matched slope, first / second decade | Enlarged slope, first / second decade |
|---:|---|---|
| 0 | 0.937 / 1.152 | 0.477 / 0.565 |
| 1 | 0.760 / 1.079 | 0.427 / 0.633 |
| 2 | 0.978 / 0.976 | 0.549 / 0.462 |

> **Claims (I)**
>
> - *proved* A regular local likelihood with quadratic fidelity loss gives the inverse-shot power under the stated assumptions. An identifiable second-order probability direction with nondegenerate projected noise gives a square-root inverse-shot contribution.
> - *numerically supported* On the paired random-target sweep, the matched cap follows a faster error decrease than the enlarged cap. The two-decade Ising rates are consistent with a substantial slower contribution.
> - *conjecture* The slower regime in the Ising study comes in part from enlarged-bond directions. Its effective target bond and the contribution of the exact-data floor have yet to be established.
> - *falsified* A single exact finite-range slope common to all target seeds and both bond caps describes these measurements.
> - *must not claim* Three target seeds and one shot seed establish universal asymptotic exponents, or that every oversized model has a quartic leading direction after profiling.
>
> **Predictions for the next experiments**
>
> Repeat the sweep over independent shot and start seeds, keeping the same exact controls and total-copy accounting. Use an Ising target explicitly truncated to a known bond and rebuild its input probabilities before comparing that bond with cap 16. Measure the mean error and track the optimizer floor separately.

## J. Why the relay stalls on critical chains

Removing the early stop did not restore descent in the archived
critical XXZ run. At anisotropy $0.5$ and $N=256$ the training
loss reached 1.32496 at pass three and ended at 1.32544 at pass
40, even as fidelity improved relative to the early endpoint.
The critical runs have larger training excess than the central fit.
The gapped comparison is much closer. This separates the observed
failure of global descent from a stopping-threshold explanation.

The red-black update fits even-numbered stretches in parallel, then
odd-numbered stretches. In the implementation, each colour uses
environments from the assembled state before that colour and each
worker fits windows touching its core. An update can also change
probabilities outside those windows through the contracted boundary
matrices. Simultaneous proposals can each be locally favourable but
interact when assembled. Adjacent colours can then modify the same
overlap in opposite directions. The recorded loss per full pass
shows a descent failure, with neither mechanism uniquely identified.

There is also a distinct slow-mode hypothesis. A simple model is a
chain of errors $x_i$ with objective $\tfrac12\sum_i(x_{i+1}-x_i)^2$.
A local coordinate update replaces a value by its neighbour average.
For a Fourier mode of wavenumber $k$, updating both colours multiplies
its amplitude on the original sublattice by $\cos^2 k$. Long wavelengths
barely change in a pass. This mechanism can coexist with ascent
in the actual algorithm. It does not by itself cause ascent in the
quadratic example. Critical correlations make long-range interactions
and slow modes plausible. The no-stop run did not measure either directly.

A local-data fix is to score each assembled colour with refreshed
environments. Each worker evaluates its assigned terms of the same
global objective, and workers exchange only environments and scalar
loss contributions. Backtrack the proposed steps until the assembled
loss decreases, then refresh before the next colour. For repeated
rejections, split the colour into smaller groups or try serial block
updates with the same acceptance rule. A halo-only guard can be
cheaper, with descent guaranteed for the halo score alone. If accepted
steps still leave long-wavelength residuals, coordinate overlapping
corrections on successively larger blocks using only exchanged
boundary summaries. This gives slow modes a larger update scale
while each worker retains local measurements.

```sh
python benchmark/theory/contrib/rathin/archived_checks.py J > benchmark/theory/contrib/rathin/data/J-relay.txt
```

The saved archive records the original no-stop command and control results.
[Critical and gapped relay results](data/J-relay.txt)

> **Claims (J)**
>
> - *proved* Exact acceptance on the summed global objective gives nonincreasing accepted loss. Local coordinate updates in the quadratic example become slow at small wavenumber.
> - *numerically supported* The archived critical relay can increase global loss after its early minimum and a tighter stop does not remove that behavior. The gapped case has a smaller relay-central gap.
> - *conjecture* Stale boundary effects and interaction of colour proposals explain the ascent. Long-wavelength modes are a separate possible source of slow progress.
> - *falsified* Increasing only the number of passes restores global descent in the critical no-stop control.
> - *must not claim* The accepted sequence converges to the central optimum, or the critical failure has been isolated to one mode.
>
> **Predictions for the next experiments**
>
> Score every half-pass with refreshed environments, and compare simultaneous, serial and damped proposals at the same starting state. If the residual after damping is dominated by long wavelengths, a larger-scale overlapping correction should remove more of it per pass.

## K. Why the fitted IBM overlap per qubit falls with size

Uniform independent depolarization of the ideal ring does not reproduce
the reported size trend. In the archived partner-two central fits,
the $g=-0.9$ per-qubit overlap falls from 0.9092 at 16 sites to
0.8364 at 80 sites. I see a lower final than initial value at all
three couplings. This is the overlap of a fitted device density
operator with the ideal ket, estimated from local measurement data.
The good agreement of local correlators and between local fitted
density matrices gives a separate check on the local predictions.

Write $F_N=\langle\psi_{\rm ideal}|\rho_{\rm fit}|\psi_{\rm ideal}\rangle$
and $f_N=F_N^{1/N}$. Then $-\log f_N=-\log F_N/N$ is the log-overlap
cost per site. A homogeneous model with an isolated dominant overlap
transfer eigenvalue naturally gives an extensive log cost at large
size. A finite prefactor $F_N\approx C e^{-aN}$ can shift the apparent
rate by $-\log C/N$. A fixed overlap penalty below one would suppress
the smaller sizes more strongly, which is the opposite trend.
A positive finite-size prefactor, a changing bulk rate, or a change
in fit bias can produce a decreasing per-qubit overlap.

I contracted the exact Wolf rings after identical independent
single-site depolarization at each site. The control spans the
archived sizes and couplings, at depolarization parameters 0.05
and 0.12. For instance at $g=-0.9$ and $p=0.12$ the result is about
0.91004 per qubit across the size range. This is one deterministic
model of noise applied after the ideal state, with a size-independent
rate. In hardware, different physical qubit subsets, idling times,
correlated errors or circuit schedules can change the effective
per-site noise. The source used approximate preparation and
size-specific layouts, with roughly constant entangling gate count
per qubit, so total gate count alone is insufficient as an explanation.
[Fischer et al., experimental demonstration and Appendix A](https://arxiv.org/html/2510.25640v1)

Another possibility is an $N$-dependent extrapolation by the mixed
fit. A fixed bond and partner size can reproduce short marginals
while missing longer correlations. A ring-aware model fixes the
closing geometry and still needs enough data to constrain a global
overlap. Agreement between fits on short windows does not give that
constraint. Separate preparation error from reconstruction bias by
computing the ideal overlap of the noiseless compiled circuit,
then running the same fitting procedure on synthetic shots from it
and from a calibrated noisy circuit. Compare direct measurements
of longer stabilizers or correlators outside the fitting windows.

```sh
python benchmark/theory/contrib/rathin/uniform_noise.py
python benchmark/theory/contrib/rathin/archived_checks.py K > benchmark/theory/contrib/rathin/data/K-device.txt
```

[Deterministic depolarization control](data/K-uniform-noise.csv) ·
[Archived central device rates](data/K-device.txt)

> **Claims (K)**
>
> - *proved* The per-qubit root removes a constant extensive log cost. Subextensive factors and size-dependent rates can still change the root.
> - *numerically supported* The archived root decreases across the size range at all three couplings. It is essentially flat in the stated uniform-noise controls.
> - *conjecture* Size-specific preparation noise and model bias can contribute to the drift. The present local data do not apportion their effects.
> - *falsified* The tested homogeneous output depolarization with a fixed parameter reproduces the observed size dependence.
> - *must not claim* Local fit agreement establishes the true device-wide overlap, or the drift measures a hardware error rate on its own.
>
> **Predictions for the next experiments**
>
> Compare noiseless and calibrated noisy circuit controls under the same fitting pipeline and split. At fixed hardware data, vary the partner size and bond, and measure how much the fitted overlap changes at comparable untouched-window prediction quality.

## L. Are two-site windows enough for the noisy benchmark?

The broad partner-two, bond-16 family has a severe information
deficit, and the archived runs also exhibit optimization failures.
The reported two-site fidelities at 20 sites are roughly 0.90–0.97
where a fit returned. Four-site windows reached roughly 0.99–0.998
in the reported comparisons. These are normalized Hilbert–Schmidt
fidelities, the inner product of density matrices divided by their
Hilbert–Schmidt norms. They differ from the pure-state overlap used
earlier. Some two-site amplitude-damping starts failed in the
eigensolver. Other endpoints had nonzero held-out KL. The holdout
alone cannot separate model bias, ambiguity and incomplete fitting.
[Archived benchmark](../../../guo_yang/results/gy-noisy-20261103/FINDINGS.md) ·
[Guo and Yang, Fig. 3](https://www.nature.com/articles/s42005-024-01813-4)

The data budget from A is $12N-9$ independent Pauli coordinates
for two-site windows. At $N=20$ that is 231, compared with 3,327
for four-site windows. Partner size two gives a local purification
space of dimension four. The generic full purification has
25,086 real state parameters at bond 16 before quotienting by
changes that leave the physical density operator unchanged. This
is an upper bound on the physical dimension. The actual initializer
can use smaller edge dimensions. The upper bound by itself cannot
prove a deficit.

A physical lower bound follows by taking the ordinary pure bond-16
family and applying the same fixed, nontrivial, invertible single-site
bit-flip channel to every site. Here invertible means invertible
as a linear map on operators. A bit flip with probability different
from one-half has that property. The channel has a two-operator
purification that preserves the pure state's virtual bond
dimensions, so this subfamily lies inside the partner-two model.
The channel product is injective on density operators and preserves
the pure family's physical dimension of 6,654 at 20 sites. Thus
the maximal physical rank of the purification-to-density map is
at least 6,654. At generic smooth points the physical and observation
maps have locally constant maximal ranks. Restricting to a regular
image chart, the difference in ranks gives at least 6,423 real
physical directions in an exact two-site data fibre. A fibre is
the family of states giving identical observations. Even the four-site
budget is smaller than this lower bound on physical dimension.
High fidelity there is compatible with a useful prior or strong
conditioning in the directions relevant to this particular target.

For a particular full-rank depolarized state, unrestricted exact
nonuniqueness is immediate. A nonzero Pauli string of span greater
than the observed windows has zero contribution to every measured
marginal. A sufficiently small signed addition preserves positivity
and trace. This construction need not stay inside the tested
purification bond. Conversely, if a known invertible sitewise
channel acts on an unknown pure state that is the unique ground
state of a nearest-neighbour Hamiltonian, inverting the channel
on each two-site marginal restores the ground-state energy witness.
That restricted physical model can be identified with two-site data.
The simulation uses noisy versions of a structured target, so
neither generic argument alone settles its exact feasible set.

To separate fit effects, start the solver near an exactly
representable noisy target, such as a known two-operator noise
channel at the same bond. Compare two-site training excess with
the objective at that target. In the depolarizing case, the direct
sitewise construction uses four partner levels. A partner-two fit
could also incur model error, so include the direct partner-four
control before attributing a loss to optimization. Search for
distinct positive states at the same exact training probabilities
once representability and solver accuracy are verified.

```sh
python benchmark/theory/contrib/rathin/archived_checks.py L > benchmark/theory/contrib/rathin/data/L-noisy.txt
```

[Dimension counts and archived results](data/L-noisy.txt)

> **Claims (L)**
>
> - *proved* Two-site windows are generically insufficient for this broad purified model. The invertible-channel subfamily makes the physical dimension lower bound independent of purification redundancy.
> - *numerically supported* The longer windows improve this benchmark and some short-window fits fail in their initialization.
> - *conjecture* Both weak information and incomplete fitting contribute in the structured target cases. Depolarizing targets may also expose partner-size bias.
> - *falsified* Two-site windows generically identify the whole partner-two, bond-16 family at the tested sizes.
> - *must not claim* The generic count proves exact ambiguity for every specific target in the benchmark, or that the two-to-four-site fidelity gap measures the optimizer error.
>
> **Predictions for the next experiments**
>
> Compare data-built and truth-near starts for a representable channel at fixed partner size. For depolarization, add the direct partner-four truth control. Report training excess relative to a feasible truth and search for exact alternatives independently of the fit endpoints.
