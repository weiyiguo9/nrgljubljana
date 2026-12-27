# Multipoint NRG

Multipoint NRG calculates the partial spectral functions (PSFs) of several operators
(S.-S. B. Lee, F. B. Kugler and J. von Delft, Phys. Rev. X 11, 041007 (2021)), from which correlators and vertex functions
follow. The calculation has two stages, similar to a [quench with two Hamiltonians](tdnrg.md#running-a-quench):

1. `mpnrg=snapshot`: an NRG run with the backward sweep of the full density matrix (FDM). It leaves everything that the
   second stage needs in its checkpoint directory, the **snapshot**.
2. `mpnrg=psf`: a run without NRG sweeps that reads the snapshot and writes the requested PSFs to `psf.h5`. Any number of
   such runs can use one snapshot.

**PSFs of one operator (expectation values) and of two operators are available.** Those of three and four operators are not
implemented yet.

This page describes the two runs, the definition of the PSFs, and, from [Files](#files) on, the conventions of the snapshot
for authors of code that uses `Snapshot<S>` in `c++/mpnrg/snapshot.hpp`. The parameters are listed under
[Multipoint NRG](parameter-reference.md#multipoint-nrg) and the error messages under
[Files and checkpoints](troubleshooting.md#files-and-checkpoints).

## Running the Two Stages

`param` of the first run contains, besides the model and the truncation,

```ini
symtype=QSZ
T=1e-3
ops=A_d
mpnrg=snapshot
resume=true
```

The operator `A_d` is required, others can be added. Generate `data` as usual and start `nrg --checkpoint-dir ckpt`. FDM is turned on automatically. Spectra can be requested
in the same run; without them, the second (`[DM]`) sweep is skipped, because it only calculates observables.

The second run has its own directory with a copy of the same `data`. Its `param` repeats the parameters of the first run and
replaces the last two lines by

```ini
mpnrg=psf
mpnrg_snapshot=../first/ckpt
mpnrg_request=request
```

The file `request` lists the [PSFs to be calculated](#request):

```text
# Green function of the spin-up electron, and the occupancy
d_up ddag_up
ddag_up d_up
n_up
```

Start `nrg` without `--checkpoint-dir`, and remove `resume=true`. A relative path refers to the directory of the run. Requested
spectra and averages have no effect in this run. The result is [`psf.h5`](hdf5-output.md#partial-spectral-functions-psfh5).

The run stops unless all of the following hold:

- `data`, and `chain_file` if used, are identical to those of the first run
- these parameters have the same values: `symtype`, `T`, `Lambda`, `z`, `discretization`, `bandrescale`, `Ninit`, `polarized`,
  `rungs`, `absolute`, `data_has_rescaled_energies`, `keep`, `keepenergy`, `keepmin`, `keepall`, `safeguard`, `safeguardmax` and
  `fixeps`, and also the number of iterations and channels.
- all files come from one calculation
- the [consistency checks](#consistency-checks) are satisfied

Do not repeat the first run while a second one reads its files. A repeated first run removes the manifest at the beginning and
writes it again at the end; without a manifest the snapshot is not accepted.

## Partial Spectral Functions

### Definition

The PSF of the operators $O_1,\ldots,O_\ell$ is the trace with the full density matrix $\rho$ at the temperature `T`, resolved in the
excitation energies relative to the first state:

$$
S[O_1,\ldots,O_\ell](\varepsilon_1,\ldots,\varepsilon_{\ell-1})=\sum_{1,\ldots,\ell}
\rho_1\thinspace(O_1)_{12}\cdots(O_\ell)_{\ell1}\prod_{j=1}^{\ell-1}\delta(\varepsilon_j-E_{j+1}+E_1) .
$$

It contains neither the sign of a permutation of fermionic operators nor a commutator, and disconnected parts are not
subtracted. For one operator it is the expectation value $\mathrm{Tr}\thinspace\rho O$. The two orders of a pair are two different PSFs.
The Green function of $A$ and $B$ is

$$
G_{AB}(z)=\int d\varepsilon\left[\frac{S[A,B](\varepsilon)}{z-\varepsilon}\mp\frac{S[B,A](\varepsilon)}{z+\varepsilon}\right],
$$

with the upper sign for bosonic and the lower one for fermionic operators; at $z=0$ a bosonic function has an additional term from states of equal energy.

The sum over the complete basis of discarded states is, for each shell, the sum over pairs of discarded (D) and kept (K)
states without KK, which is represented by the later shells:

$$
S[A,B](\varepsilon)=\sum_N\sum_{XY=DD,DK,KD}\sum_{s\in X,\thinspace t\in Y}(\rho_XA_{XY})_{st}(B_{YX})_{ts}\thinspace\delta(\varepsilon-E_t+E_s) .
$$

The density matrix of the kept states is not diagonal. In KD the energy is that of the **row** index of $\rho$.
The adjoint relation $S[A,B]=S[B^\dagger,A^\dagger]^{\ast}$ is therefore exact for the total weight and in the sectors DD and DK, but in KD only
up to a truncation error. The [greater FDM spectrum](output-formats.md#operator-order-and-spectral-sign) `A-B` is
$S[B^\dagger,A]^{\ast}$ and the lesser one $-s\thinspace S[B,A^\dagger](-\omega)$, also for complex matrix elements and truncated chains.

### Request

`mpnrg_request` is the name of a text file with one PSF per line: the names of the operators in the order of the trace,
separated by white space. `#` starts a comment, empty lines are ignored, and a repeated line is calculated once. The
names, for `up` and `down`, are

| Name | Operator |
| --- | --- |
| `d_up`, `ddag_up` | $d_\uparrow$, $d^\dagger_\uparrow$ |
| `q_up`, `qdag_up` | $q_\uparrow=[d_\uparrow,H_{\rm int}]$ and its adjoint |
| `n_up` | $n_\uparrow$ |
| `contact:q_up,ddag_down` | $\lbrace q_\uparrow,d^\dagger_\downarrow\rbrace$, and the other 15 combinations of `q` or `qdag` with `d` or `ddag` |

with $H_{\rm int}=Un_\uparrow n_\downarrow$; for the signs of the composite operators see
[operator conventions](operator-conventions.md#operators-of-multipoint-nrg). They are built from `A_d`. $U$ is not a parameter of this run:
it follows from the eigenvalues in `data`, is rounded to 12 digits, printed and stored in `psf.h5`. The run stops if the
eigenvalues are not consistent with this form of the interaction, e.g. with further interactions of the impurity.

`psf.h5` contains exactly one entry for each different line, in the order of the request. PSFs that vanish by symmetry, such as that of
`d_up d_up`, have no peaks.

All these operators are real multiples of $d_\sigma$, $q_\sigma$, $n_\sigma$, $d_\downarrow d_\uparrow$ and $d^\dagger_\downarrow d_\uparrow$, or of
their adjoints. `nrg` propagates only these eight, and calculates PSFs that differ by a factor once. The log contains the number of
different functions.

The PSFs are evaluated by [`nrg-mpvertex`](tools.md#nrg-mpvertex). `nrg-mpvertex --request FILE` writes the list of PSFs that its
evaluation needs, in this format. After the runs for all $z$, `nrg-mpvertex */psf.h5` merges the files and writes the self-energies, the
class $K_1$ of the four-point vertex and the vertex up to the order $U^2$ to [`mpvertex.h5`](hdf5-output.md#mpvertexh5).

### Frequency Grid

The weights are assigned to the points $\varepsilon_0=0$ and

$$
\varepsilon_{\pm m}=\pm\varepsilon_{\min}10^{(m-1)/n_{\rm dec}},\qquad m=1,\ldots,M .
$$

A peak between two points is divided between them linearly in $\ln\lvert\varepsilon\rvert$. Peaks below $\varepsilon_{\min}$ are assigned to
$\varepsilon_{\pm1}$, and those below $10^{-6}\varepsilon_{\min}$, i.e. transitions between degenerate states, to $\varepsilon_0$.
The defaults are $n_{\rm dec}=16$ (`mpnrg_bins`), $\varepsilon_{\min}=T/20$ (`mpnrg_emin`) and a range that contains all transitions
(`mpnrg_emax`). J.-M. Lihm *et al.*, Phys. Rev. B 109, 125138 (2024), use the same $\varepsilon_{\min}$ with 8 bins per decade at weak and
16 at strong interaction. The points do not depend on `mpnrg_emax` and, for the same `T`, on `z`, so
that weights can be averaged over `z`.

Discarded states whose weight in the density matrix is below $10^{-30}$ are omitted.

`mpnrg_poles=true` writes all peaks with their exact energies instead. The number of peaks is that of the nonzero matrix elements, so
use it for tests with small `keep` only.

### Checks Of The Result

The run calculates and prints for each PSF the deviation of its total weight from $\mathrm{Tr}\thinspace\rho O_1\cdots O_\ell$, evaluated with the
density matrix of the seed. This identity is exact also for truncated chains. A deviation above $10^{-8}$ ends the run. It contains
all sum rules, for example

$$
\int d\varepsilon\thinspace\bigl(S[q_\sigma,d^\dagger_\sigma]+S[d^\dagger_\sigma,q_\sigma]\bigr)=U\langle n_{\bar\sigma}\rangle .
$$

If the adjoint of a requested PSF is also requested, the run prints the difference of the total weights, which is a rounding error, and
the relative difference of the distributions, $\sum_b\lvert S_b-S'_b\rvert/\sum_b\lvert S_b\rvert$ (with the larger of the two denominators). The second number is a truncation error, see the
[definition](#definition). It decreases as `keep` increases.

The run keeps one shell of the snapshot in memory, and the matrices of the operators between the states of this shell.

## Files

Shells are numbered as in the names of the files, from `Ninit` to `Nmax-1`. `Nmax` is here the number of iterations.

| File | Shells | Contents |
| --- | --- | --- |
| `unitaryN` | all | Energies and eigenvectors of **all** states of the shell, kept and discarded, the number of kept states of each subspace and a marker of the last shell |
| `rhofdmN` | all | Not the last shell: [reduced density matrix](#density-matrices-and-weights) of the later shells, on the kept states of shell $N$. Last shell: weights of all states |
| `mpnrg_manifest` | | Text file, written last: version of the format, type of the matrix elements, fingerprints, the parameters listed above, the highest transition energy, and one line `shell` for each shell |

A line `shell` contains $N$, the unit of the eigenvalues, the ground energy relative to the last shell, and $w_N$,
$f_N$ and $E^{\min}_N$ defined below, and a hash of the numbers in the two other files. The weights of the discarded states are not stored: they
follow from these numbers and the energies. The file also contains the total ground-state energy and the logarithm of the
partition function. The other files are Boost archives with the restrictions described in
[Workdir files](output-formats.md#workdir-files): use the same build of `nrg` for both stages.

## Reading a Shell

`Snapshot<S>::shell(N)` reads one shell and returns `ShellData<S>`. Nothing but the energies and the numbers of kept states
of the other shells stays in memory. Because they determine the subspaces of the next shell, the shells must be read in their order the first
time; afterwards in any order.

| Member | Contents |
| --- | --- |
| `diag` | `DiagInfo<S>` with all states and the eigenvector blocks |
| `substruct` | `SubspaceStructure`, built from the kept states of the previous shell as in `iterate()` |
| `rho` | the matrices of `rhofdmN` |
| `discarded` | the [weights](#density-matrices-and-weights) $p_s$ for each subspace, with zeros for the kept states; empty for the last shell |
| `record` | the numbers from the line `shell` |

`diag` and `substruct` can be passed to the `recalc_*` functions of `Symmetry<S>` with an operator in the basis
`previous_basis(N)`. The result is defined on all states of shell $N$. The part between the kept states is the input for shell $N+1$.

## Conventions

### Eigenvectors

For each subspace $I$ of shell $N$, `eig.U.get(i)` is a block $U_I^{(i)}$ with one **row** for each eigenstate and one
**column** for each kept state of the ancestor subspace `substruct.at(I).ancestor(i)` of shell $N-1$:

$$
[U_I^{(i)}]_{sr} = \langle s; I, N \vert r, i \rangle .
$$

The rows are therefore bras: the expansion coefficients of the ket $\lvert s\rangle$ are the complex conjugates. The index
$i$ numbers the states of the added site from zero in `get(i)` and from one in the function-call operator and in the recalculation
tables. The blocks in the order of $i$, side by side, form a square unitary matrix. A block with no columns belongs to
an ancestor without kept states. It follows that

- an operator is transformed as $O_N = \sum U^{(i)} O_{N-1} U^{(j)\dagger}$ with the coefficients of the recalculation table;
  the row of $O$ is the bra
- a density matrix is reduced as $\rho_{N-1} = \sum U^{(i)\dagger} \rho_N U^{(i)}$

The first shell is built from the seed in `data`. All states of the seed are kept. `previous_basis(Ninit)` is this seed.

### Energies

FDM uses `eig.values.abs_zero(s)`:

- in the unit of energy of the model and of `T`, for all values of `absolute` and `bandrescale`
- relative to the lowest state of **the same shell**, over all subspaces
- not corrected for small splittings. `corr` and `abs_corr` contain the energies in which nearly degenerate levels were
  made equal (`fixeps`). They enter the Hamiltonian of the next shell, but not the FDM weights or spectra.

Differences of `abs_zero` are excitation energies within one shell. To compare states of different shells use `abs_G`, which adds
the ground energy of the shell relative to that of the last one. `Snapshot` sets this offset from the manifest; it is not
contained in `unitaryN`. `abs_T` contains the total energy, in which small differences are lost to rounding.

### Kept and discarded states

In each subspace the kept states come first.

| Shell | `Krange()` | `Drange()` | `kept()` |
| --- | --- | --- | --- |
| before the last | kept states | discarded states | same as `Krange()` |
| last | **empty** | **all states** | **all states** |

Use `Krange()` and `Drange()` in sums over the complete basis, which consists of the discarded states of all shells. They
have this meaning because a run with FDM keeps all states of the last shell. The seed is not a shell: it has no
discarded states and no weight, and only provides the first basis and the initial operators. No state is discarded in the
first shells of most calculations; their weight is zero and $E^{\min}_N$ is infinite.

### Density matrices and weights

Let $E_s$ be `abs_zero` of a discarded state $s$ of shell $N$, $E^{\min}_N$ the lowest of them (`fdm_min`), $g_s$ the
multiplicity of its subspace (`Sym.mult(I)`, 1 in `QSZ`), $d$ the number of states of the added site (4 for one channel) and $N_L$ the last shell. The weight of
the state $s$ in the full density matrix, **summed over all $d^{N_L-N}$ states of the later sites**, is

$$
p_s = e^{-(E_s-E^{\min}_N)/T} f_N, \qquad
f_N = \frac{w_N}{\sum_{s\in D_N} g_s\thinspace e^{-(E_s-E^{\min}_N)/T}}, \qquad
w_N = \sum_{s\in D_N} g_s\thinspace p_s .
$$

$f_N$ is `wnfactor` and $w_N$ is `wn`; $\sum_N w_N=1$. The factor $d^{N_L-N}$ is contained in $w_N$, and therefore
also in `wnfactor`. **Do not multiply it in again.** `ShellRecord::weight` evaluates $p_s$, and `discarded` contains these numbers.

For $N\lt N_L$ the matrix in `rhofdmN` is the part of the full density matrix from the discarded states of **later** shells, traced over the
later sites. It acts on the kept states of shell $N$, is in general not diagonal, and does not contain the weights $p_s$ of shell
$N$. The full reduced density matrix on all states of the shell is block diagonal, with `rho` on the kept and `discarded` on the
discarded states. The traces, with the multiplicity of each subspace, are

$$
\mathrm{Tr}\thinspace\rho_N = \sum_{n\gt N} w_n, \qquad \mathrm{Tr}\thinspace p_N = w_N .
$$

The last shell has no later sites. There `rhofdmN` is itself the diagonal matrix of the weights $p_s$ of **all** states, with
trace $w_{N_L}$. Do not add discarded weights to it.

A reduction by one shell contains the ratio of the multiplicities of the subspace $I$ and its ancestor $A$, which is 1 in `QSZ`:

$$
[\rho_{N-1}]_A = \sum_{I,i:\thinspace A(I,i)=A} \frac{g_I}{g_A}\thinspace U_I^{(i)\dagger}\thinspace [\rho_N \oplus p_N]_I\thinspace U_I^{(i)} .
$$

## Consistency Checks

Whenever a shell is read for the first time, `Snapshot<S>` verifies

- that both files belong to the calculation of the manifest and to this shell
- the subspaces, the number of states and the dimensions of all eigenvector blocks against the kept states of the previous
  shell
- the ranges of kept and discarded states, also for the last shell
- the dimensions of the density matrices
- the traces of the density matrices and of the weights $p_s$ against the weights of the shells, and in `rhofdmN` of the last shell each weight against
  the energy of the state
- the hash of the energies, eigenvectors and density matrices against the manifest. It also detects files from a repeated run with the same input, in
  which the phases of the eigenvectors can differ.

At the end of the `mpnrg=snapshot` run, all shells are read back and verified before the manifest is written. In addition to the first five points, this includes the reduction of the
density matrix from each shell to the previous one, which takes about as long as the backward sweep. A `mpnrg=psf` run reads each shell once. With
`mpnrg_verify=true` it first repeats the complete verification.

A failure ends the run with the message `Inconsistent snapshot`, and no `psf.h5` is written.

## Limits

Only `symtype=QSZ` is supported, with real or complex matrix elements. Not supported are `tdnrg`, `floquet=true`, `substeps=true`, `project`,
`lastalloverride=true` and partial diagonalization (`diagratio` below 1). `mpnrg=psf` cannot be used with a hook. It needs a model with a single impurity orbital
$d$ whose only interaction is $Un_\uparrow n_\downarrow$, and the operator `A_d` in `data`.
