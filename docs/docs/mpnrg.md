# Multipoint NRG: Snapshot and Conventions

Multipoint NRG calculates the partial spectral functions (PSFs) of three and four operators
(S.-S. B. Lee, F. B. Kugler and J. von Delft, Phys. Rev. X 11, 041007 (2021)). The calculation has two stages, similar
to a [quench with two Hamiltonians](tdnrg.md#running-a-quench):

1. `mpnrg=snapshot`: an NRG run with the backward sweep of the full density matrix (FDM). It leaves everything that the
   second stage needs in its checkpoint directory, the **snapshot**.
2. `mpnrg=psf`: a run without NRG sweeps that reads the snapshot. Any number of such runs can use one snapshot.

**The calculation of the PSFs is not implemented yet.** An `mpnrg=psf` run currently reads and checks the snapshot, prints
a message and ends normally.

This page describes how to make a snapshot and the conventions of its contents, for authors of code that uses
`Snapshot<S>` in `c++/mpnrg/snapshot.hpp`. The parameters are listed under
[Multipoint NRG](parameter-reference.md#multipoint-nrg) and the error messages under
[Files and checkpoints](troubleshooting.md#files-and-checkpoints).

## Running the Two Stages

`param` of the first run contains, besides the model and the truncation,

```ini
symtype=QSZ
T=1e-3
mpnrg=snapshot
resume=true
```

Generate `data` as usual and start `nrg --checkpoint-dir ckpt`. FDM is turned on automatically. Spectra can be requested
in the same run; without them, the second (`[DM]`) sweep is skipped, because it only calculates observables.

The second run has its own directory with a copy of the same `data`. Its `param` repeats the parameters of the first run and
replaces the last two lines by

```ini
mpnrg=psf
mpnrg_snapshot=../first/ckpt
```

Start `nrg` without `--checkpoint-dir`, and remove `resume=true`. A relative path refers to the directory of the run. Requested
spectra and averages have no effect in this run.

The run stops unless all of the following hold:

- `data`, and `chain_file` if used, are identical to those of the first run
- these parameters have the same values: `symtype`, `T`, `Lambda`, `z`, `discretization`, `bandrescale`, `Ninit`, `polarized`,
  `rungs`, `absolute`, `data_has_rescaled_energies`, `keep`, `keepenergy`, `keepmin`, `keepall`, `safeguard`, `safeguardmax` and
  `fixeps`, and also the number of iterations and channels.
- all files come from one calculation
- the [consistency checks](#consistency-checks) are satisfied

Do not repeat the first run while a second one reads its files. A repeated first run removes the manifest at the beginning and
writes it again at the end; without a manifest the snapshot is not accepted.

## Files

Shells are numbered as in the names of the files, from `Ninit` to `Nmax-1`. `Nmax` is here the number of iterations.

| File | Shells | Contents |
| --- | --- | --- |
| `unitaryN` | all | Energies and eigenvectors of **all** states of the shell, kept and discarded, the number of kept states of each subspace and a marker of the last shell |
| `rhofdmN` | all | Not the last shell: [reduced density matrix](#density-matrices-and-weights) of the later shells, on the kept states of shell $N$. Last shell: weights of all states |
| `rhoddN` | all but the last | Weights of the discarded states, stored as a diagonal matrix on all states, with zeros for the kept ones |
| `mpnrg_manifest` | | Text file, written last: version of the format, type of the matrix elements, fingerprints, the parameters listed above, and one line `shell` for each shell |

A line `shell` contains $N$, the unit of the eigenvalues, the ground energy relative to the last shell, and $w_N$,
$f_N$ and $E^{\min}_N$ defined below. The file also contains the total ground-state energy and the logarithm of the
partition function. The other files are Boost archives with the restrictions described in
[Workdir files](output-formats.md#workdir-files): use the same build of `nrg` for both stages.

## Reading a Shell

`Snapshot<S>::shell(N)` reads one shell and returns `ShellData<S>`. Nothing but the energies and the numbers of kept states
of the other shells stays in memory.

| Member | Contents |
| --- | --- |
| `diag` | `DiagInfo<S>` with all states and the eigenvector blocks |
| `substruct` | `SubspaceStructure`, built from the kept states of the previous shell as in `iterate()` |
| `rho` | the matrices of `rhofdmN` |
| `discarded` | the diagonal of `rhoddN` for each subspace; empty for the last shell |
| `record` | the numbers from the line `shell` |

`diag` and `substruct` can be passed to the `recalc_*` functions of `Symmetry<S>` with an operator in the basis
`previous_basis(N)`. The result is defined on all states of shell $N$. `MatrixElements::trim(kept_basis(N))` reduces it to the
input for shell $N+1$.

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
also in `wnfactor` and in `rhoddN`. **Do not multiply it in again.** `ShellRecord::weight` evaluates $p_s$. The numbers in `rhoddN` and `discarded` are $p_s$.

For $N\lt N_L$ the matrix in `rhofdmN` is the part of the full density matrix from the discarded states of **later** shells, traced over the
later sites. It acts on the kept states of shell $N$, is in general not diagonal, and does not contain the weights $p_s$ of shell
$N$. The full reduced density matrix on all states of the shell is block diagonal, with `rho` on the kept and `discarded` on the
discarded states. The traces, with the multiplicity of each subspace, are

$$
\mathrm{Tr}\thinspace\rho_N = \sum_{n\gt N} w_n, \qquad \mathrm{Tr}\thinspace p_N = w_N .
$$

The last shell has no later sites. There `rhofdmN` is itself the diagonal matrix of the weights $p_s$ of **all** states, with
trace $w_{N_L}$, and no file `rhoddN` exists. Do not add discarded weights to it.

A reduction by one shell contains the ratio of the multiplicities of the subspace $I$ and its ancestor $A$, which is 1 in `QSZ`:

$$
[\rho_{N-1}]_A = \sum_{I,i:\thinspace A(I,i)=A} \frac{g_I}{g_A}\thinspace U_I^{(i)\dagger}\thinspace [\rho_N \oplus p_N]_I\thinspace U_I^{(i)} .
$$

## Consistency Checks

`Snapshot<S>` reads all shells once when it is constructed and verifies

- the subspaces, the number of states and the dimensions of all eigenvector blocks against the kept states of the previous
  shell
- the ranges of kept and discarded states, also for the last shell
- the dimensions of the density matrices
- each weight in `rhoddN`, and in `rhofdmN` of the last shell, against the energy of the state
- the traces of the density matrices against the weights of the shells
- the reduction of the density matrix from each shell to the previous one

A failure ends the run with the message `Inconsistent snapshot`. The time needed is comparable to that of the backward sweep.

## Limits

Only `symtype=QSZ` is supported, with real or complex matrix elements. Not supported are `tdnrg`, `floquet=true`, `substeps=true`, `project`,
`lastalloverride=true` and partial diagonalization (`diagratio` below 1). `mpnrg=psf` cannot be used with a hook.
