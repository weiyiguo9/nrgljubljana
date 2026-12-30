# Multipoint NRG

Multipoint NRG calculates the partial spectral functions (PSFs) of several operators
(S.-S. B. Lee, F. B. Kugler and J. von Delft, Phys. Rev. X 11, 041007 (2021)), from which correlators and vertex functions
follow. The calculation has two stages, similar to a [quench with two Hamiltonians](tdnrg.md#running-a-quench):

1. `mpnrg=snapshot`: an NRG run with the backward sweep of the full density matrix (FDM). It leaves everything that the
   second stage needs in its checkpoint directory, the **snapshot**.
2. `mpnrg=psf`: a run without NRG sweeps that reads the snapshot and writes the requested PSFs to `psf.h5`. Any number of
   such runs can use one snapshot.

PSFs of one operator (expectation values) and of two, three and four operators are available. The functions of three and four operators need much more time
and memory, see [Cost](#cost-of-three-and-four-operators).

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

Without magnetic field, `symtype=QS` gives the same functions from multiplets, see [SU(2) spin symmetry](#su2-spin-symmetry).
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

It contains neither the sign of a permutation of fermionic operators nor a commutator. For one operator it is the expectation
value $\mathrm{Tr}\thinspace\rho O$. The two orders of a pair are two different PSFs.

Disconnected parts are not subtracted from the PSFs of two and of four operators. Those of three operators are calculated without the
averages of the operators,

$$
S[O_1-\langle O_1\rangle,\thinspace O_2-\langle O_2\rangle,\thinspace O_3-\langle O_3\rangle] ,
$$

which is the PSF without its disconnected part. Only $n_\sigma$ and the contacts $\lbrace q_\sigma,d^\dagger_\sigma\rbrace=Un_{\bar\sigma}$ have an
average. The entries that differ from the PSF above are marked as [`connected`](hdf5-output.md#partial-spectral-functions-psfh5) in the file. The reason is the
[grid](#frequency-grid): $S[A,C,B]$ contains $\langle C\rangle S[A,B](\varepsilon_1)\thinspace\delta(\varepsilon_2-\varepsilon_1)$. Each energy is divided
between two grid points on its own, which assigns a part of this line to the cells beside it, whereas a program that reads the file can subtract
$\langle C\rangle S[A,B]$ on the line only. In the calculation for the strong interaction in the
[guide of `nrg-mpvertex`](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md#time-and-accuracy-of-the-classes-with-three-and-four-operators),
with 8 bins per decade, the part that remained violated the symmetry of $K_2$ in the $t$ channel between $\nu$ and $-\nu$ at half filling by $0.08\thinspace U$, where $K_2$ reaches
$1.7\thinspace U$. Without the averages the violation is $10^{-7}\thinspace U$.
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

### Three and Four Operators

The PSFs of three and four operators follow from Eqs. (62)–(71) of the paper. As for two operators, the sector of a shell in which all states are kept is
represented by the later shells. A sector such as KKDK, with the first state kept and a discarded state between two of the operators, is refined by the later shells:
the product of these operators through the discarded states, e.g. $\sum_{s\in D}B_{Ks}C_{sK}$, is a new operator between the kept states, resolved in the
energies of $s$. Two rules complete the definition for truncated chains:

- The energies of the direct traces are relative to the row index of $\rho$. Those of the composite operators are relative to their own row index.
- In the sector KKDK, Eq. (71b) resolves $\varepsilon_2-\varepsilon_1$ instead of $\varepsilon_2$. Both $\varepsilon_1$ and the difference are assigned to grid points
  first. The sum of the two grid points is then divided between grid points like any other energy.

The second rule is not specified in the paper. It displaces a small $\varepsilon_2$ by up to the distance of the grid points at $\varepsilon_1$; the effect on the vertex
is discussed in the [guide of `nrg-mpvertex`](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md#time-and-accuracy-of-the-classes-with-three-and-four-operators).

For three and four operators the adjoint relation holds only for the total weight.

### SU(2) Spin Symmetry

With `symtype=QS` in both runs, the operators are tensors and the states are multiplets. The request and `psf.h5` do not change: they contain the
functions of the spin components listed below, and `nrg-mpvertex` reads the files like those of a `QSZ` run. `keep` counts multiplets
in `QS` and states in `QSZ`. To compare the two, select the states by their energy with `keepenergy`, and choose a `keep` that is large enough not to
limit their number. In such a comparison with up to 1136 kept states (492 multiplets, 42 shells, `mpnrg_bins=4`), all functions of two, three and four operators agreed to $10^{-12}$ of
their largest weights.

`nrg` calculates functions without spin components, and each requested function is a linear combination of them. A product of two operators of
spin 1/2 has a singlet and a triplet part, so that four operators $d$ or $q$ have two functions, with the first two operators coupled to $K=0$ or 1:

$$
S_K[A,B,C,D]=\mathrm{Tr}\thinspace\rho\left[(A\times B)^K\times(C\times D)^K\right]^0 .
$$

All six spin components of the vertex follow from the same functions. Request them together: this needs hardly more time than one of them.

The conventions are described in `c++/mpnrg/algebra.hpp`, which contains everything that depends on the symmetry type: the possible subspaces, and the
factors of products, traces, adjoint operators and of the propagation to the next shell. The other parts of the code combine blocks of matrices with these
factors. An additional symmetry type needs an implementation of this interface, and the canonical operators in `registry.hpp`.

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
their adjoints. `nrg` propagates only these eight, and calculates PSFs that differ by a factor once. In `QS` the operators are five tensors:
$d$, $q$, $n_\uparrow+n_\downarrow$, the spin and $d_\downarrow d_\uparrow$. The log contains the number of
different functions.

The PSFs are evaluated by [`nrg-mpvertex`](tools.md#nrg-mpvertex). `nrg-mpvertex --request FILE` writes the list of PSFs that its
evaluation needs, in this format. After the runs for all $z$, `nrg-mpvertex */psf.h5` merges the files and writes the self-energies and
the four-point vertex to [`mpvertex.h5`](hdf5-output.md#mpvertexh5). With PSFs of two operators the vertex contains the terms up to the order $U^2$, with those of
three and four operators (`--operators 4`) it is complete.

The request can be divided between several runs with the same snapshot, for example on different computers. `nrg-mpvertex` accepts any number of files
for one $z$. Keep lines with the same second and third operator together, because these PSFs share a large part of the work. To run
one request on several processors or computers it is simpler to use [MPI](#mpi-ranks).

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

If four operators are requested, the default range is longer by a factor of $2\cdot10^{1/n_{\rm dec}}$, because one of the energies is a sum of two
grid points. For three and four operators, bins with weights up to $10^{-18}$ of the sum of the absolute values of all weights of the
function are not written.

`mpnrg_poles=true` writes all peaks with their exact energies instead. The number of peaks is that of the nonzero matrix elements, so
use it for tests with small `keep` only. For three and four operators it requires a chain in which no states are discarded before the last shell.

### Checks Of The Result

The run calculates and prints for each PSF the deviation of its total weight from $\mathrm{Tr}\thinspace\rho O_1\cdots O_\ell$, evaluated with the
density matrix of the seed, for three operators with the operators without their averages. This identity is exact also for truncated chains. A deviation above $10^{-8}$ ends the run. It contains
all sum rules, for example

$$
\int d\varepsilon\thinspace\bigl(S[q_\sigma,d^\dagger_\sigma]+S[d^\dagger_\sigma,q_\sigma]\bigr)=U\langle n_{\bar\sigma}\rangle .
$$

If the adjoint of a requested PSF is also requested, the run prints the difference of the total weights, which is a rounding error, and
the relative difference of the distributions, $\sum_b\lvert S_b-S'_b\rvert/\sum_b\lvert S_b\rvert$ (with the larger of the two denominators). The second number is a truncation error, see the
[definition](#definition). It decreases as `keep` increases.

For one and two operators the run keeps one shell of the snapshot in memory, and the matrices of the operators between the states of this shell.

### Cost of Three and Four Operators

The log contains the estimated memory and number of floating-point operations before the calculation begins, and then the time for each shell. Start a run
to see the estimate, and stop it if it is too large. The following measurements are for the 384 functions of four operators of one spin component
(`nrg-mpvertex --request FILE --operators 4 --spins uudd`), for one $z$ and 42 shells with $\Lambda=2$, $T=10^{-5}$ and real matrices, on an Apple M4 with 10 cores and 24 GB,
application OpenMP and `taskth=10`, with `QSZ`:

| `keep` | `mpnrg_bins` | Operations | Time | Memory | `psf.h5` |
| --- | --- | --- | --- | --- | --- |
| 100 | 4 | $1.7\cdot10^{12}$ | 24 s | 1.2 GB | 0.3 GB |
| 100 | 8 | $8.8\cdot10^{12}$ | 84 s | 5.6 GB | 1.4 GB |
| 300 | 2 | $4.6\cdot10^{12}$ | 1.3 min | 1.3 GB | 0.1 GB |
| 300 | 4 | $1.7\cdot10^{13}$ | 3 min | 2.6 GB | 0.4 GB |
| 300 | 8 | $8.9\cdot10^{13}$ | 17 min | 8.1 GB (estimate) | 1.7 GB |
| 1000 | 2 | $7.5\cdot10^{13}$ | 37 min | 5.9 GB (estimate) | 0.1 GB |
| 1000 | 4 | $2.5\cdot10^{14}$ | 79 min | 11 GB (estimate) | 0.3 GB |
| 1000 | 8 | $1.2\cdot10^{15}$ | not measured | 17 GB (estimate), 2 passes | |
| 1000 | 16 | $6.9\cdot10^{15}$ | not measured | 18 GB (estimate), 16 passes | |

Other programs ran at the same time during some of these measurements. The rate was between $3\cdot10^{10}$ and $1.1\cdot10^{11}$ operations per second, so the last two rows correspond to several hours
and to about a day or more. The time is proportional to the number of shells, and increases by a factor of 3 to 6 if the number of bins is doubled. The memory of
the results is proportional to the number of functions and to the third power of the number of bins.

`symtype=QS` needs about a quarter of the operations and a third of the memory of `QSZ`. For the same kept states (2040 in 856 multiplets in the largest shell, `mpnrg_bins=4`),
`nrg` estimates $1.6\cdot10^{13}$ operations and 2.9 GB with `QS`, and $6.9\cdot10^{13}$ operations and 10 GB with `QSZ`. On 32 cores of the cluster
[below](#mpi-ranks), with 32 ranks and the same request for both, the run for 1136 states in 492 multiplets took 36 s with `QS` and 93 s with `QSZ`, and that for
568 states in 254 multiplets 18 s and 36 s. The states were selected with `keepenergy`, so that both symmetry types keep the same ones.

For a vertex at low temperature (`QS`, $\Lambda=4$, 18 shells, `keep=450` multiplets, the 277 functions of one spin component), one $z$ took 110 s, 500 s and 2600 s for 4, 8 and 16 bins per decade
with 4 ranks of 8 threads on that cluster, and 160 s and 1700 s for `keep=300` and 700 with 8 bins. Each rank estimated $2.7\cdot10^{13}$ operations and 3.7 GB for 8 bins, and $1.7\cdot10^{14}$ operations and
10 GB for 16. `psf.h5` has 0.4 GB, 1.0 GB and 6 GB. Four such runs, for four values of $z$, fit side by side on one node of 128 cores. The
[results](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md#time-and-accuracy-of-the-classes-with-three-and-four-operators) needed 16 bins.

To reduce the cost, use `symtype=QS` if there is no magnetic field, and reduce first `mpnrg_bins`, then `keep` and the number of spin components. The number of Matsubara frequencies does not matter here. More bins
than 4 per decade can be necessary, and at low temperatures the vertex needs a large `keep`, see the
[example](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md#time-and-accuracy-of-the-classes-with-three-and-four-operators). Compare the results for two values.

- `taskth` has an effect only in programs with [application OpenMP](parallelism.md). The gain depends on the computer. If the cores share the units for matrix products, as on
  Apple processors, it is small.
- `mpnrg_memory` limits the estimated memory. Functions that do not fit together are calculated in several passes over the snapshot, which repeats
  some work. The run stops with a message if a single function does not fit. The estimate does not contain the program itself and the fragmentation of the
  memory: up to 0.6 GB more was used in the measurements. The default, 70% of the memory of the computer, does not know the limit of a batch system:
  set `mpnrg_memory` below the memory of the job there.

The log ends the calculation of these functions with a line `mpnrg: time in s:` with the time spent in its parts. In a small calculation
(`keep=100`, 4 bins per decade, 528 functions) the traces of the single functions took about 80% of the time, the composites
about 12%, and reading the shells, propagating the operators and `Y` and `Z` a few percent.

#### MPI Ranks

`mpiexec -n N nrg` (or `srun`) divides the functions of three and four operators between $N$ ranks. Each rank reads the snapshot
itself, so that all of them must see the directory of the run and the snapshot, e.g. on the parallel file system of a cluster.
Functions of one and two operators and `mpnrg_poles=true` are calculated by rank 0 alone. See
[Parallelism](parallelism.md#mpi-in-mpnrgpsf-runs) for the memory and threads.

The functions are divided before the calculation, such that the estimated numbers of floating-point operations of the ranks are
equal, and that functions which share composite operators stay together where this is possible. A rank calculates everything that
its functions need: the operators on all shells, `Y` and `Z`, and its composites, also those which other ranks calculate as well.
The work of all ranks together therefore increases with their number. The log of rank 0 lists the number of functions, the
estimated operations and the time of each rank.

The following times are those of the whole `mpnrg=psf` run for the 552 functions of
`nrg-mpvertex --request FILE --operators 4 --spins uudd`, with `QSZ`, 42 shells with $\Lambda=2$ and `mpnrg_bins=4`, on nodes of
JURECA-DC with 128 cores (two AMD EPYC 7742) and 512 GB, with GCC 14, MKL and Open MPI. `taskth` and the number of BLAS threads
were the number of threads of a rank.

| Nodes | Ranks on each node × threads | `keep=300` | `keep=1000` |
| --- | --- | --- | --- |
| 1 | 1 × 1 | 1234 s | |
| 1 | 1 × 128 | 61 s | |
| 1 | 4 × 32 | 30 s | 662 s |
| 1 | 8 × 16 | 26 s | 601 s |
| 1 | 16 × 8 | 25 s | 593 s |
| 1 | 32 × 4 | 28 s | 575 s |
| 1 | 64 × 2 | 27 s | 669 s |
| 1 | 128 × 1 | 34 s | 1060 s |
| 2 | 128 × 1 | 28 s | 617 s |
| 4 | 128 × 1 | 28 s | 546 s |
| 4 | 16 × 8 | 20 s | 215 s |

- With `keep=300`, 128 ranks needed between 16 s and 28 s each, and the run a few seconds more for its start, the functions of one
  and two operators and the output. More than one node gains little for a calculation of this size.
- With `keep=1000`, ranks alone do not use a node well. The estimated work of all 128 ranks is $5.1\cdot10^{14}$ operations, that of
  16 ranks $3.3\cdot10^{14}$. Moreover, the memory of the node divided by 128 does not hold `Y` and `Z` of all shells. They are
  then calculated in segments of the chain, which doubles their time and is not part of these estimates: on rank 0 they took 578 s
  of 777 s. On four nodes, each of the 512 ranks has about one function and repeats nearly all the common work.
- Use therefore a few ranks with several threads on each node for large matrices, e.g. 16 ranks with 8 threads. Between 4 and 64
  ranks on a node the time changes little.

The result does not depend on the number of ranks, of nodes and of `taskth`, bit for bit, if BLAS/LAPACK uses one thread, e.g. with
`MKL_NUM_THREADS=1`. This was the case in all these runs with one thread per rank, and also with ranks spread unevenly over the
nodes and with results from the [cache](#cache). A threaded BLAS/LAPACK is used with all its threads in loops of a single task, and
everywhere with `taskth=1`. The result can then depend on the division in the last digits: with MKL, 5 of the 552 functions with
`keep=300` and 64 ranks × 2 threads differed from the others by at most $10^{-18}$ of the largest weight, and all values with
`keep=1000` and 32 × 4 or 64 × 2 agreed with the others to a relative difference of $10^{-14}$. The other divisions of the table gave
the same bits also with threads. `MKL_CBWR=AUTO` did not remove the differences.

#### Cache

With `mpnrg_cache=DIR` each finished function of three or four operators is written to `DIR`, and a later run takes it from there
instead of calculating it. This is of use if a request is extended or divided between runs, or if a run is repeated after it was
stopped. A run stores the functions of a pass over the snapshot when the pass is complete, so that a run with one pass stores
nothing until its end; several ranks store their results independently.

An entry is used only if all of the following are the same: the program (a hash of the library or executable that contains the
calculation, so that every new build starts anew), the parameters and the files of the snapshot, the grid and the operators. A
different `mpnrg_bins`, `mpnrg_emin` or `mpnrg_emax` therefore calculates everything again, and so does a request which changes the
upper end of the default grid, e.g. the first one with four operators. A repeated `mpnrg=snapshot` run also does, unless all its
files have the same contents. A damaged file is reported with a warning and replaced. `DIR` can be shared by runs that work at the same
time, and can be deleted at any time when no run uses it. Old entries are not removed.

Nothing else is cached: a change of the grid requires the calculation of all functions.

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
density matrix from each shell to the previous one, which takes about as long as the backward sweep. A `mpnrg=psf` run reads each shell once for functions of one
and two operators, and several times for three and four. With
`mpnrg_verify=true` it first repeats the complete verification.

A failure ends the run with the message `Inconsistent snapshot`, and no `psf.h5` is written.

## Limits

`symtype=QSZ` and, for one channel, `symtype=QS` are supported, with real or complex matrix elements. Not supported are `tdnrg`, `floquet=true`, `substeps=true`, `project`,
`lastalloverride=true` and partial diagonalization (`diagratio` below 1). `mpnrg=psf` cannot be used with a hook. It needs a model with a single impurity orbital
$d$ whose only interaction is $Un_\uparrow n_\downarrow$, and the operator `A_d` in `data`.
