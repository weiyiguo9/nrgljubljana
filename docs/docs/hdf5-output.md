# HDF5 Output And Shell Indices

The HDF5 files `raw.h5` and `raw-dm.h5` contain the eigenvalues, eigenvectors and operator matrices of the shells
in double precision, and [`psf.h5`](#partial-spectral-functions-psfh5) partial spectral functions. The numbering of the shells [below](#shell-indices) applies to all output files. The text files are described in
[Output formats](output-formats.md).

## HDF5 Output

With `h5raw=true`, `nrg` writes `raw.h5` in the forward sweep and, if an algorithm needs density matrices,
`raw-dm.h5` in the backward sweep. Existing files are overwritten. `h5all=true` selects all iterations and `h5last=true` (the default) the last one.
The parameters `h5ham`, `h5ops`, `h5vectors`, `h5U`, and `h5struct`
[add further data](parameter-reference.md#logging-diagnostics-hdf5-and-compatibility) for the selected iterations.

In the following table `<N>` is the iteration number printed in the log,
`Iteration N/Nmax`, and `<I>` the quantum numbers of a sector joined by underscores, e.g. `-1_2` in `QS` for $Q=-1$,
$2S+1=2$. The seed is stored in the group `<Ninit>`, with `h5all=true` only. With `absolute=true` the unit $\omega_N$ in the table is replaced by
the unit of energy. With `diagratio<1`, `eigen` contains only the calculated eigenpairs.

| Dataset | Content | Unit | Written with |
| --- | --- | --- | --- |
| `params/<name>` | Value of each solver parameter | | always |
| `<N>/eigen/<I>/value_orig` | Eigenvalues of the rescaled Hamiltonian as computed | $\omega_N$ | `h5all`, `h5last` |
| `<N>/eigen/<I>/value_zero` | As above, relative to the ground state of the shell | $\omega_N$ | " |
| `<N>/eigen/<I>/value_corr` | As above, after `fixeps` | $\omega_N$ | " |
| `<N>/eigen/<I>/crit` | Truncation criterion | $\omega_N$ | " |
| `<N>/eigen/<I>/nrkept` | Number of kept multiplets | | " |
| `<N>/eigen/<I>/absenergy_zero` | `value_zero` times $\omega_N$ | energy | " |
| `<N>/eigen/<I>/absenergy` | Total energy, including the ground-state energies of all shells up to `<N>`; not for the seed | energy | " |
| `<N>/eigen/<I>/matrix` | Eigenvectors, one per **row** | | `h5vectors`; seed always |
| <code>&lt;N&gt;/U/&lt;I&gt;/&lt;I'&gt;&#124;nr=&lt;k&gt;</code> | Blocks of the eigenvectors that belong to the sector `<I'>` of the preceding shell and the state `k` of the added site | | `h5U` |
| `<N>/structure/<I>/ancestors` | Sectors of the preceding shell that contribute to `<I>` | | `h5struct` |
| `<N>/hamiltonian/<I>/matrix` | Hamiltonian before diagonalization | $\omega_N$ | `h5ham` |
| `<N>/<type>/<name>/<I1>/<I2>/matrix` | Reduced matrix elements of an operator | that of the operator | `h5ops`; seed always |
| `stats/<N>/scale`, `stats/<N>/energyscale` | Unit of the stored eigenvalues, and $\omega_N$. They differ only for `absolute=true`, where `scale` is 1. | energy | always |
| `stats/<N>/Teff` | $T_N=\omega_N/\mathtt{betabar}$ | energy | " |
| `stats/<N>/rel_Egs`, `stats/<N>/abs_Egs` | Lowest eigenvalue of the shell | $\omega_N$, energy | " |
| `stats/<N>/energy_offset` | Sum of `abs_Egs` through `<N>` and the ground-state energy of the seed | energy | " |
| `stats/GS_energy`, `total_energy` | Ground-state energy after the last iteration | energy | " |
| `expv/<name>` | Expectation values of the last shell | | " |
| `store/<N>/data/<I>/{min,max,kept,total}` | Range of the discarded states, and the numbers of kept and of all multiplets | | `h5all` |
| `fdm/{E,F,S,C,Z}` | [FDM thermodynamics](output-formats.md#fdm-tables), in `raw-dm.h5` | `E`, `F`: energy; `S`, `C`: $k_B$; `Z`: none | `fdm=true` |
| `fdm/expv/<name>` | FDM expectation values, in `raw-dm.h5` | that of the operator | `fdm=true` and `fdmexpv=true` |

`raw-dm.h5` contains `params`, `fdm`, the seed, `structure` and the operator matrices, but no eigenvalues and eigenvectors of the
iterations, `U`, `hamiltonian`, `stats` or `store`. The matrices of operators that `nrg` calculates only in the backward sweep, e.g. those of a doublet for
`fdm` spectra, are stored only there.

The operator types in `<type>` are

| Group | Operators |
| --- | --- |
| `s`, `sp`, `sg` | Singlets: ordinary, odd under parity, global |
| `d`, `t`, `quint`, `q`, `ot` | Doublets, triplets, quintuplets, quadruplets, orbital triplets |
| `tensor` | General symplectic tensors: `tensor/<name>/<copy>/<I1>/<I2>/matrix`, and `tensor/<name>/labels` with the spin, the parity and the symplectic weight |

A reduced matrix element uses the [operator conventions](operator-conventions.md) of the symmetry type.
Row and column indices count the states of the bra sector `<I1>` and of the ket sector `<I2>` in the order of `eigen`.

Example in Python, for the lowest levels of iteration 4 in a `QS` calculation with `h5all=true`:

```python
import h5py, numpy as np

with h5py.File("raw.h5") as f:
    scale = f["stats/4/scale"][0]
    levels = [(e, name) for name, g in f["4/eigen"].items() for e in g["value_zero"][()]]
    for e, name in sorted(levels)[:5]:
        print(f"{name:>6}  {e:.6f} omega_N = {e * scale:.6f}")
    print("ground-state energy", f["total_energy"][0])
```

Parameters and other single values are arrays with one element. For a complex matrix the
path in the table contains the real part, and the path with the suffix `-imag` the imaginary part.

For `tri=cpp` with Lanczos, `params/preccpp` records the effective precision
in bits. With automatic precision, the startup parameter list shows the
4096-bit minimum. The tridiagonalization log reports the chosen precision
after reading the chain length from `data`.

`h5U=true` stores only the blocks of preceding sectors with at least one kept state. The numbers `k` in `|nr=<k>` can therefore have gaps.
With the symplectic symmetry types, the group `structure/<I>` also contains the arrays `local_multiplets`
and `fusion_copies`, with zero-based numbers for each element of `ancestors`.

## Partial Spectral Functions: `psf.h5`

Written by a run with [`mpnrg=psf`](mpnrg.md#partial-spectral-functions), under the name given by `mpnrg_output`. The file appears only when it is
complete. `c++/mpnrg/psf_file.hpp` contains functions to read it in C++, also one entry at a time. Energies are in the
unit of energy of the model. Single values are arrays with one element.

| Dataset | Content |
| --- | --- |
| `meta/schema_version` | 1 |
| `meta/generator`, `meta/symtype`, `meta/interaction` | Program and version, `QSZ` (the quantum numbers of the operators in this file, also after a run with `symtype=QS`), and the interaction that defines the operators `q`, `H_int = U n_up n_down` |
| `meta/scalar` | `real` or `complex` |
| `meta/representation` | `binned` or `poles` |
| `meta/T`, `meta/U`, `meta/Lambda`, `meta/z` | Parameters. `U` is determined from `data`. |
| `meta/numbers/sum_rule_residual` | Largest deviation of a total weight from its [exact value](mpnrg.md#checks-of-the-result) |
| `meta/numbers/adjoint_pairs`, `adjoint_weight_residual`, `adjoint_distribution_residual` | Number of PSFs whose adjoint is also in the file or that are their own adjoint; largest difference of the weights; largest relative difference of the distributions (not for poles) |
| `meta/numbers/car_residual`, `interaction_residual` | Deviations of the operators in `data` from the anticommutation relations, and of the eigenvalues from the interaction |
| `meta/numbers/zero_tol` | Energies up to this value are those of degenerate states. For poles it is not applied to the energies in the file. |
| `meta/numbers/max_transition`, `GS_energy` | Bound for the energies of all peaks; ground-state energy of the chain |
| `meta/strings/solver_symtype` | `symtype` of the run, `QSZ` or `QS` |
| `meta/strings/snapshot`, `data_fingerprint` | Labels that are equal for files from snapshots with the same model and truncation parameters, `data` and `chain_file`, and for files with the same `data` |
| `grid/n_dec`, `grid/M`, `grid/eps_min`, `grid/eps_max`, `grid/zero_tol` | [Grid](mpnrg.md#frequency-grid); only for `binned` |
| `grid/points` | The $2M+1$ points in increasing order. Bin $b=-M,\ldots,M$ is at position $b+M$. |
| `operators/count`, `operators/names` | Operators that occur in the file |
| `operators/charge`, `operators/spin`, `operators/odd` | Change of $Q$ and of $2S_z$ by each operator, and 1 for fermionic operators |
| `psf/count` | Number of entries |
| `psf/<k>/operators` | Names $O_1,\ldots,O_\ell$ of entry $k=0,1,\ldots$, in the order of the request |
| `psf/<k>/peaks` | Number of peaks; 1 for an expectation value. With 0 the datasets below `total_weight` are absent. |
| `psf/<k>/connected` | 0: disconnected parts are included. 1: the entry is the PSF of the operators without their averages. `nrg` writes this for three operators of which one has an average, see [PSFs](mpnrg.md#partial-spectral-functions). |
| `psf/<k>/absolute_weight` | Sum of the absolute values of the weights |
| `psf/<k>/total_weight` | Real and imaginary part of the sum of all weights, calculated before binning; for `connected` entries the average of the product of the operators without their averages |
| `psf/<k>/weights` | Integrated weights of the peaks, not a density. For `complex` the imaginary parts are in `weights-imag`. For three and four operators, peaks with weights up to $10^{-18}$ of `absolute_weight` are left out. |
| `psf/<k>/bins` | For `binned`: table of the bins $b$, one row per peak and one column per frequency. The rows are sorted by the bins of $\varepsilon_1$, then $\varepsilon_2$, $\varepsilon_3$ |
| `psf/<k>/energies` | For `poles`: the same table with energies |
| `psf/<k>/clamped_weight` | For each frequency, the weight from beyond the grid contained in the outermost bins, with `clamped_weight-imag` for `complex` |

A name without a path is in the group of the first name in the row.

```python
import h5py, numpy as np

with h5py.File("psf.h5") as f:
    points, M = f["grid/points"][()], f["grid/M"][0]
    for k in range(f["psf/count"][0]):
        entry = f[f"psf/{k}"]
        if entry["peaks"][0] and "bins" in entry:
            names = " ".join(name.decode() for name in entry["operators"][()])
            print(names, "mean energy", np.sum(points[entry["bins"][:, 0] + M] * entry["weights"][()]))
```

## `mpvertex.h5`

[`nrg-mpvertex`](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md) writes this file. The guide of the program
defines the quantities. `<f>` is `matsubara` or `keldysh`, `<s>` is `up` or `down`, `<r>` is `t`, `p` or `a`, and
`<spins>` the spins of the four legs, e.g. `up,up,down,down`. Energies have the unit of the parameters of the model.

| Dataset | Content |
| --- | --- |
| `meta/schema_version` | Version of this layout, 2. Version 1 always contained the dense vertex, and not its terms. |
| `meta/{T,U,Lambda,interaction}` | Parameters from the input files |
| `meta/z` | Values of $z$ |
| `meta/representation` | `binned` or `poles` |
| `meta/inputs`, `meta/settings/<name>` | Input files and options, as text |
| `diagnostics/sum_rule_residual` | Largest violation of the anticommutators of $d$ and $q$ |
| `diagnostics/detailed_balance_residual` | Largest violation of detailed balance, relative to the weight; includes the effect of the bins |
| `diagnostics/clamped_weight` | Largest fraction of a PSF beyond the grid |
| `diagnostics/negative_static_weight` | Negative connected weight at zero energy, relative to the disconnected part; 0 if there is none |
| `diagnostics/fluctuation_dissipation_residual` | Relative violation of the fluctuation-dissipation relation by $\Sigma_S$; only with `keldysh` |
| `hartree/<s>` | $H$ |
| `<f>/fermionic`, `<f>/bosonic` | Frequencies $\omega$ (for `matsubara` without the factor $i$) |
| `<f>/<s>/{G,F_L,F_R,I}` | Correlators, one row per fermionic frequency |
| `<f>/<s>/{Sigma_S,Sigma_L,Sigma_R}` | Self-energies including $H$, one row per fermionic frequency |
| `<f>/<s>/{condition_G,condition_Sigma_S}` | Condition numbers, one per fermionic frequency |
| `<f>/K1/<r>/<spins>` | $K_1^r(\omega_r)$, one row per bosonic frequency. Missing if it vanishes for these spins, or if they were not selected with `--spins`. |
| `<f>/vertex/channel` | Parametrization `t`, `p` or `a` |
| `diagnostics/vertex_condition_G`, `diagnostics/keldysh_vertex_condition_G` | Largest condition number of $G$ at the frequencies of the legs, for `matsubara` and for `keldysh`; only with $K_2$ |
| `<f>/vertex/classes`, `<f>/vertex/spins` | Names of the classes that the vertex contains, from `bare`, `K1`, `K2`, `K2_prime` and `core`, and of its spin components. They are the same for all components in the file. |
| `<f>/vertex/nu`, `<f>/vertex/omega` | Frequencies $\nu$ and transfer frequencies $\omega$ |
| `<f>/vertex/nu_prime/<r>` | For the channel `<r>` of the parametrization, the frequencies $\nu'$. For the others, only with $K_2'$, the values of $\nu'_r$ that occur for the frequencies $\nu,\nu',\omega$, in increasing order |
| `<f>/vertex/unit` | All frequencies in `vertex` are integer multiples of this energy: $\pi T$, or the spacing |
| `<f>/vertex/bare/<spins>` | $\Gamma_{\rm bare}$ without the Keldysh factor $1/2$ |
| `<f>/vertex/transfer/<r>` | The values of $\omega_r$ that occur for the frequencies $\nu,\nu',\omega$, in increasing order |
| `<f>/vertex/K1/<r>/<spins>` | $K_1^r(\omega_r)$, one row per element of `transfer/<r>`. Missing if it vanishes for these spins. |
| `matsubara/vertex/K2/<r>/<spins>` | $K_2^r(\nu_r,\omega_r)$; rows `nu`, columns `transfer/<r>`. Missing if it vanishes for these spins. |
| `matsubara/vertex/K2_prime/<r>/<spins>` | $K_2'^r(\nu'_r,\omega_r)$; rows `nu_prime/<r>`, columns `transfer/<r>`. Missing if it vanishes for these spins. |
| `matsubara/vertex/core/<n>/<spins>` | The core for the element `<n>` (from 0) of `omega`; rows $\nu$, columns $\nu'$ |
| `keldysh/vertex/K2/<r>/<spins>/<k>`, `keldysh/vertex/K2_prime/<r>/<spins>/<k>` | $K_2^r$ and $K_2'^r$, with the rows and columns given above, for the Keldysh indices `<k>`, `111` to `222`, of the contact and of the two legs that are not in it, in the order of the leg numbers; without the factor $1/\sqrt{2}$ |
| `keldysh/vertex/core/<n>/<spins>/<k>` | The core for the Keldysh component `<k>`, `1111` to `2222` |
| `<f>/vertex/condition/<n>/<spins>` | Condition number of $\Gamma$ for the same points; only with the core. With `keldysh` one number for all components |
| `matsubara/vertex/<n>/<spins>` | Only with `--dense-vertex`: $\Gamma$, the sum of the classes in `classes`, for the element `<n>` (from 0) of `omega`; rows $\nu$, columns $\nu'$ |
| `keldysh/vertex/<n>/<spins>/<k>` | The same for the Keldysh component `<k>`, `1111` to `2222` |

Except for the frequencies, `hartree`, `bare`, `diagnostics`, `meta` and the condition numbers all values are complex. They are stored
like in `raw.h5`, with the imaginary part in a dataset with the suffix `-imag`.
On Matsubara frequencies the tables of the correlators, the self-energies and $K_1$ have one column, in the Keldysh formalism four
columns with the components 11, 12, 21 and 22. The retarded component is 21 for the correlators and 12 for the
self-energies. The two indices of $K_1$ belong to the two composite operators, the first of which has the frequency
$-\omega_r$; as functions of $\omega_r$, 12 is therefore retarded and 21 advanced.

The group `vertex` contains the terms of the vertex, each at its own arguments. This example adds them for one of the transfer
frequencies, with the frequencies of the legs from the table in the
[guide](https://github.com/rokzitko/nrgljubljana/blob/master/tools/nrg-mpvertex/README.md#vertex) for `--channel t`:

```python
import h5py, numpy as np

def vertex(file, spins, n):  # Matsubara frequencies; rows nu, columns nu'
    g = file["matsubara/vertex"]
    integers = lambda name: np.rint(g[name][()] / g["unit"][0]).astype(int)
    omega = integers("omega")[n]
    nu, nu_prime = integers("nu")[:, None], integers("nu_prime/t")[None, :]
    legs = np.broadcast_arrays(nu, -nu - omega, nu_prime + omega, -nu_prime)
    result = np.full(legs[0].shape, g[f"bare/{spins}"][0], dtype=complex)
    table = lambda name: g[name][()] + 1j * g[name + "-imag"][()]
    for r, second in dict(t=1, p=2, a=3).items():  # omega_r = -(omega_1 + omega_second)
        column = np.searchsorted(integers(f"transfer/{r}"), -(legs[0] + legs[second]))
        if f"K1/{r}/{spins}" in g:
            result += table(f"K1/{r}/{spins}")[column, 0]
        if f"K2/{r}/{spins}" in g:
            row = np.searchsorted(integers(f"nu_prime/{r}"), -legs[3 if r == "t" else 1])
            result += table(f"K2/{r}/{spins}")[np.arange(len(nu))[:, None], column]
            result += table(f"K2_prime/{r}/{spins}")[row, column]
    if "core" in g:
        result += table(f"core/{n}/{spins}")
    return result

with h5py.File("mpvertex.h5") as f:
    print(vertex(f, "up,up,down,down", 0))
```

In the Keldysh formalism `bare` is multiplied by $1/2$ for an odd sum $k_1+k_2+k_3+k_4$ and by 0 for an even sum, and `K1` by $1/2$. Its column is that
of the indices $k_{ij}k_{kl}$, defined in the guide, for the pairs of legs (12)(34), (13)(24) and (14)(23) in the channels `t`, `p` and `a`. `K2` contains the first of
these pairs as legs and the second as the contact, and `K2_prime` the reverse. For `t`, for example, the component $k_1k_2k_3k_4$ of $\Gamma$ contains `K2/t/<spins>/<k>` with
`<k>` $=k_{34}k_1k_2$ and `K2_prime/t/<spins>/<k>` with `<k>` $=k_{12}k_3k_4$, both multiplied by $1/\sqrt{2}$, and `core/<n>/<spins>/<k>` with `<k>` $=k_1k_2k_3k_4$.

## Shell Indices

The iterations are numbered in two ways: with the number $N$ of the log
(`Iteration N/Nmax`), which runs from `Ninit+1` to `Nmax`, or with the zero-based index
$N-1$ of the added Wilson site. The scale $\omega_N$ in the
[definition of the shell scale](parameter-reference.md#energy-units) uses the zero-based index.

| File or parameter | Label of iteration $N$ | Label of the seed |
| --- | --- | --- |
| Log, `flow.jsonl` (`N`), `td_truncation.dat` (`N`), `discarded_weight.dat` (`N`), `dhdz-states.dat`, `impurity_entanglement.dat`, HDF5 groups | $N$ | `Ninit` |
| `absolute_energies.dat` | $N$ | absent |
| `energies.nrg`, `states.nrg`, `report.nrg` | $N-1$ | `Ninit-1`, but `0` for `Ninit=0` |
| `subspaces.dat`, `tdnrg_shells.dat`, `ndx` in all files, `unitaryN`, `rhoN`, `rhofdmN`, `rhoddN`, `mpnrg_manifest` | $N-1$ | absent |
| Parameters `fdmexpvn`, `keepall` | $N-1$ | |
| `td`, `custom`, `annotated.dat` | none; one row or block for each iteration | first row or block, with `calc0=true` |

With interleaved channels (`substeps=true`) each substep counts as an iteration.
Some messages in the log also use the label $N-1$: `Loading checkpoint for iteration ...`, `Resuming through iteration ...`, `[FDM] ...`, `[DM] ...`,
the shell weights `w[...]`, `Skipping custom at N=...` and the Floquet warning `... were discarded at N=...`.

Example for `Ninit=0`, `Nmax=4`, `Lambda=2`, `discretization=Z`, `bandrescale=2`:

| Log | $\omega$ | `flow.jsonl` `N`, `ndx` | `energies.nrg` | `absolute_energies.dat` | HDF5 |
| --- | --- | --- | --- | --- | --- |
| Before NRG iteration | 2.0403 | 0, 0 | 0 | | `0` |
| 1/4 | 1.4427 | 1, 0 | 0 | 1 | `1` |
| 2/4 | 1.0201 | 2, 1 | 1 | 2 | `2` |
| 3/4 | 0.7213 | 3, 2 | 2 | 3 | `3` |
| 4/4 | 0.5101 | 4, 3 | 3 | 4 | `4` |

Match the shells of different files by $\omega$ or $T$, which most files contain.
