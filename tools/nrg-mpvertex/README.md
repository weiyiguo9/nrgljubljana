# `nrg-mpvertex`

`nrg-mpvertex` calculates the self-energy and the four-point vertex of the
single-impurity Anderson model from partial spectral functions (PSFs), which
`nrg` writes with `mpnrg=psf`. It works on Matsubara frequencies and in the
real-frequency Keldysh formalism, at $T>0$, for real and complex matrices, in a magnetic
field and away from particle-hole symmetry.

The present version uses PSFs with one and two operators. It provides

- the correlators $G$, $F_L$, $F_R$, $I$ and the Hartree term $H$ for each spin;
- the symmetric and the two asymmetric estimators of the self-energy;
- the class $K_1$ of the vertex in all three channels;
- the vertex up to the order $U^2$, as the bare vertex and $K_1$ at all frequencies that a mesh of $(\nu,\nu',\omega)$ needs, or
  as their sum (`--dense-vertex`). The other terms of the vertex need PSFs with three and four operators.

## Example

```sh
nrg-mpvertex --request psf.request
# run nrg for each z with this list of PSFs, then
nrg-mpvertex -j 4 1/psf.h5 2/psf.h5 3/psf.h5 4/psf.h5
```

The first command writes the list of the required PSFs, the last one `mpvertex.h5`. The
datasets are listed in [HDF5 output](../../docs/docs/hdf5-output.md#mpvertexh5).

## Usage

```text
nrg-mpvertex [options] FILE...
nrg-mpvertex --request FILE
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--request FILE` | | Write the list of the required PSFs and exit |
| `--spins L` | `all` | [Spin components](#spin-components-and-frequencies) of the vertex, for example `uudd,uddu` |
| `-o`, `--output FILE` | `mpvertex.h5` | Output file |
| `--formalism NAME` | `both` | `matsubara`, `keldysh` or `both` |
| `--merge NAME` | `averaged` | [Order of the average](#average-over-z) over $z$: `averaged` or `per-z` |
| `--matsubara N` | 64 | Number of positive fermionic frequencies |
| `--matsubara-vertex N` | 16 | Number of positive frequencies $\nu$ and $\nu'$ of the vertex; 0 omits it |
| `--matsubara-nu L` | | Only the frequencies $\nu,\nu'=(2n+1)\pi T$ with the integers $n$ in the comma-separated list, instead of `--matsubara-vertex` |
| `--matsubara-nu-prime L` | | The same for $\nu'$ alone |
| `--matsubara-transfer L` | 0 | Comma-separated list of $m$ in $\omega=2m\pi T$ for the vertex |
| `--omega-min E`, `--omega-max E` | $T/10$, 2 | Limits of the logarithmic mesh of real frequencies, which also contains 0 |
| `--points-per-decade N` | 20 | Its density |
| `--mesh FILE` | | Take the real frequencies from the first column of `FILE`; `#` starts a comment |
| `--broadening NAME` | `log-gaussian` | [Kernel](#broadening): `log-gaussian` or `lorentzian` |
| `--sigma S` | 0.3 | Width relative to the energy of the peak |
| `--gamma G` | 0.5 | Additional width $\gamma=GT$ |
| `--keldysh-vertex N` | 20 | Number of positive frequencies $\nu$ and $\nu'$ of the vertex; 0 omits it |
| `--keldysh-spacing E` | $T/2$ | Spacing of $\nu$ and $\nu'$ |
| `--keldysh-transfer L` | 0 | Comma-separated list of $\omega$ for the vertex, in units of the spacing |
| `--channel NAME` | `t` | Parametrization of the vertex by $(\nu,\nu',\omega)$: `t`, `p` or `a` |
| `--dense-vertex` | | Write also the [sum of the terms](#size-of-the-vertex) of the vertex |
| `--sum-rule-tolerance X` | `1e-6` | Largest accepted violation of the [sum rules](#checks-of-the-input) |
| `-j N`, `--jobs N` | `OMP_NUM_THREADS`, or 1 | Number of threads. The results do not depend on it |

`-v`, `-V` and `-h` are [common options](../README.md#options). Energies have the unit of the
parameters of the model, the half-bandwidth.

## Input

Each file belongs to one $z$. There can be several files for the same $z$ with different PSFs, in any
order. The calculations with different $z$ have equal weights; the program prints a warning if the $z$ are not equally
spaced. The files can contain binned or exact energies, but not a mixture.

The time of the Keldysh evaluation is proportional to the number of peaks times the number of frequencies. With binned energies it
takes a fraction of a second. Files with exact energies (`mpnrg_poles=true`) have thousands of peaks per PSF already for short chains and take
about 20 seconds or more; `--formalism matsubara` avoids this. A mesh from a file (`--mesh`) needs up to twice the time if it does not contain
$-\omega$ for each $\omega$, because the responses to opposite frequencies and energies are calculated together.

The request file has one PSF per line: the operators in the order of the trace, separated by white space. `#`
starts a comment. A single operator requests its expectation value.

### Spin components and frequencies

`--spins` selects components of the vertex by the spins of the four legs, `u` or `d`: `uudd`, `uddu`, `dduu`, `duud`, `uuuu` and `dddd`. The request
then contains only the PSFs that these components need. Use the same option for the request and for the evaluation; the program stops if a PSF is missing. The other components
are not in the output, and the program prints the components and the classes that it has written. The self-energies are always calculated for both spins.

The components are related by crossing symmetry, $\Gamma_{\sigma\sigma'\sigma'\sigma}$ to $\Gamma_{\sigma\sigma\sigma'\sigma'}$ with exchanged frequencies, and
without a magnetic field $\Gamma_{\sigma\sigma\sigma\sigma}=\Gamma_{\sigma\sigma\sigma'\sigma'}+\Gamma_{\sigma\sigma'\sigma'\sigma}$. The program does not use these relations.

`--matsubara-nu 0,5` and `--matsubara-nu-prime 0` select $\nu=\pi T$ and $11\pi T$, and $\nu'=\pi T$. Negative integers select negative frequencies; write
`--matsubara-nu=-1,0` with an equals sign.

### Checks of the input

The program stops if

- $T$, $U$, `Lambda`, the symmetry type, the definition of the interaction or the quantum numbers of an operator
  differ between the files;
- the grids of two files have different numbers of points per decade or different points where they overlap. The grids may
  end at different energies, as they do with the default `mpnrg_emax`;
- the interaction is not $H_{\rm int}=Un_\uparrow n_\downarrow$. The form $U(n_\uparrow-1/2)(n_\downarrow-1/2)$ defines different
  operators $q$;
- a PSF is missing for some $z$, or present twice;
- two files with the same $z$ have different values of the label `snapshot`;
- the weights of a PSF do not add up to its total weight;
- the sum rules $\lbrace d,d^\dagger\rbrace=1$, $\langle\lbrace q,d^\dagger\rbrace\rangle=\langle\lbrace d,q^\dagger\rbrace\rangle^*=H$ or
  $\langle\lbrace q,q^\dagger\rbrace\rangle=UH$ are violated by more than the tolerance, in units of 1, $U$ and $U^2$.

It prints a warning if more than 0.001 of a PSF lies beyond the grid, or if a weight at zero energy becomes negative when the
disconnected part is subtracted.

## Definitions

The equation numbers refer to [Lihm et al.](https://arxiv.org/abs/2310.12098), unless noted otherwise. The PSF

$$
S[O_1,O_2](\varepsilon)=\sum_{ij}\rho_i\thinspace\langle i|O_1|j\rangle\langle j|O_2|i\rangle\thinspace\delta(\varepsilon-E_j+E_i)
$$

contains neither a time ordering nor a commutator. With $\zeta=-1$ for two fermionic operators and $\zeta=1$ otherwise,

$$
G[O_1,O_2](z)=\int d\varepsilon\thinspace\frac{S[O_1,O_2](\varepsilon)-\zeta S[O_2,O_1](-\varepsilon)}{z-\varepsilon},
$$

where $z=i\omega$ for the time-ordered correlator $-\langle\mathcal{T}O_1(\tau)O_2\rangle$ on Matsubara frequencies. The frequency $\omega$ is that of $O_1$. In
the Keldysh formalism the correlator is a matrix in the indices $k=1,2$ (Eq. 68):

$$
G^{21}=G(\omega+i0),\qquad G^{12}=G(\omega-i0),\qquad G^{11}=0,
$$

$$
G^{22}=-2\pi i\left(S[O_1,O_2](\omega)+\zeta S[O_2,O_1](-\omega)\right).
$$

These are the kernels of [Lee, Kugler and von Delft](https://arxiv.org/abs/2101.00708), Eqs. (7)–(10), for two operators.

### Self-energy

With $q_\sigma=[d_\sigma,H_{\rm int}]$ and the correlators $G=G[d,d^\dagger]$, $F_L=G[q,d^\dagger]$, $F_R=G[d,q^\dagger]$, $I=G[q,q^\dagger]$ and
$H=\langle\lbrace q,d^\dagger\rbrace\rangle=U\langle n_{-\sigma}\rangle$ (Eqs. 98 and 99), the estimators are (Eqs. 105 and 108)

$$
\Sigma_L=XF_LG^{-1},\qquad\Sigma_R=G^{-1}F_RX,
$$

$$
\Sigma_S=XIX+HX-XF_LG^{-1}F_RX.
$$

$X$ is the Pauli matrix, and 1 on Matsubara frequencies. In the Keldysh formalism $\Sigma^{12}=\Sigma^R$,
$\Sigma^{21}=\Sigma^A$, $\Sigma^{11}=\Sigma^K$ and $\Sigma^{22}=0$, different from the positions in $G$. The estimators are the same as FG, right FG and
IFG in [Choosing a self-energy estimator](../../docs/docs/siam-self-energy.md), which compares them.

### Vertex

The vertex $\Gamma(\omega_1,\omega_2,\omega_3,\omega_4)$ belongs to $G[d_1,d^\dagger_2,d_3,d^\dagger_4]$; its legs have the spins
$\sigma_1,\ldots,\sigma_4$. The output contains the six combinations that conserve $S_z$, or those selected with `--spins`. With PSFs of two operators (Eq. 133)

$$
\Gamma=\Gamma_{\rm bare}+K_1^t(\omega_t)+K_1^p(\omega_p)+K_1^a(\omega_a)+O(U^3),
$$

$$
K_1^t=G[q_{12},q_{34}],\qquad K_1^p=G[q_{13},q_{24}],\qquad K_1^a=-G[q_{14},q_{23}],
$$

where $q_{ij}$ is the anticommutator of the operator $q$ of leg $i$ with the operator $d$ of leg $j$ (Eq. 97), and the first operator has the frequency
$-\omega_r$. $\Gamma_{\rm bare}$ is $U$ for the spins $\sigma\sigma\sigma'\sigma'$ and $-U$ for $\sigma\sigma'\sigma'\sigma$ with $\sigma'\neq\sigma$. The channels are
defined by (Eq. 138)

| `--channel` | $\omega_1$ | $\omega_2$ | $\omega_3$ | $\omega_4$ |
| --- | --- | --- | --- | --- |
| `t` | $\nu$ | $-\nu-\omega$ | $\nu'+\omega$ | $-\nu'$ |
| `p` | $\nu$ | $-\nu'$ | $-\nu-\omega$ | $\nu'+\omega$ |
| `a` | $\nu$ | $-\nu'$ | $\nu'+\omega$ | $-\nu-\omega$ |

In the Keldysh formalism each of the 16 components is

$$
\Gamma^{k_1k_2k_3k_4}=\Gamma_{\rm bare}^{k_1k_2k_3k_4}+\frac{1}{2}\sum_r K_1^{r,k_{ij}k_{kl}},
$$

with $k_{ij}=1$ if $k_i+k_j$ is even and $k_{ij}=2$ if it is odd (Eq. 72). $\Gamma_{\rm bare}$ has the additional factor $1/2$ for an odd sum
$k_1+k_2+k_3+k_4$ and vanishes for an even sum.

### Size of the vertex

Each term of the sum depends on one of the frequencies $\omega_t,\omega_p,\omega_a$ only. The program writes the terms:
$K_1^r$ at each value of $\omega_r$ that occurs for the requested $\nu,\nu'$ and $\omega$. [HDF5 output](../../docs/docs/hdf5-output.md#mpvertexh5)
shows how to add them. For 256 positive $\nu$ and 33 transfer frequencies this is 1.6 MB for both formalisms.

`--dense-vertex` also writes $\Gamma$ itself, for all Keldysh components. With all six spin components the size of the file is 96 bytes per point $(\nu,\nu',\omega)$ on
Matsubara frequencies and 1.5 kB in the Keldysh formalism, 14 GB in this example. The program calculates and writes one matrix in
$\nu$ and $\nu'$ at a time, so the memory does not depend on the number of transfer frequencies.

### Disconnected part and zero frequency

$K_1$ contains the connected correlators. Unless the solver has done it, the program subtracts $\langle O_1\rangle\langle O_2\rangle$ from the PSFs at
$\varepsilon=0$, before broadening and separately for each $z$. For the total Matsubara correlator this means
$G_{\rm con}=G_{\rm tot}+\beta\delta_{\omega,0}\langle O_1\rangle\langle O_2\rangle$: the sign follows from the definition of $G$ above.

At zero bosonic Matsubara frequency, transitions without change of energy contribute the anomalous term $-\beta S$. The program uses the
equivalent form

$$
G(0)=-\int d\varepsilon\left(S[O_1,O_2](\varepsilon)+S[O_2,O_1](-\varepsilon)\right)\frac{\tanh(\varepsilon/2T)}{\varepsilon}
$$

for $\lvert\varepsilon\rvert\leq T$. It contains this term as the limit $\varepsilon\to0$, so no energy has to be classified as zero and there is no
imaginary shift. $G(0)$ is the isothermal susceptibility.

In the Keldysh formalism, transitions without change of energy contribute to $G^{22}$ only, as a peak with the width $\gamma$ at $\omega=0$. The
retarded function at $\omega=0$ therefore differs from $G(0)$ if such transitions have weight.

## Broadening

The Matsubara functions are not broadened. For real frequencies each peak of a PSF is broadened before the correlators are formed:

- `log-gaussian` (Eq. E4): a log-Gaussian of the relative width $\sigma$, symmetric for fermionic and centered for bosonic correlators, convolved with the
  derivative of the Fermi function of width $\gamma$. Peaks at zero energy have the width $\gamma$ only.
- `lorentzian` (Eq. E5): a Lorentzian of half-width $\sigma\lvert\varepsilon\rvert+\gamma$. Its tails overbroaden the low-energy
  features; it is intended for comparisons.

The defaults $\sigma=0.3$ and $\gamma=0.5T$ are the values that Lihm et al. used for $\Lambda=4$ and four values of $z$. The real part does not need a
Kramers–Kronig transformation on a mesh: the convolution of the peak with $1/(\omega-\varepsilon+i0)$ is integrated directly. The mesh can thus be
arbitrary and needs no symmetry.

Broadening after the thermal factors violates the relation $\Sigma^K=\tanh(\omega/2T)(\Sigma^R-\Sigma^A)$. The largest relative violation is written to
`/diagnostics/fluctuation_dissipation_residual`.

## Average over $z$

- `averaged` averages the correlators and $H$, then calculates the self-energy.
- `per-z` calculates the self-energies for each $z$, then averages them.

The names are those of [Choosing a self-energy estimator](../../docs/docs/siam-self-energy.md#four-independent-choices). $K_1$ is linear in the PSFs and
does not depend on the order.

## Conditioning

At a frequency where $G$ is nearly zero, $\Sigma$ is large or not determined by the data. The program does not modify such values. It writes two
condition numbers for each frequency, which are the factors that amplify relative errors of the input:

- `condition_G`: $\sum\lvert\text{terms}\rvert/\lvert G\rvert$ for the sum over the peaks;
- `condition_Sigma_S`: $(\lvert H\rvert+\lvert I\rvert+\lvert F_LF_R/G\rvert)/\lvert\Sigma_S\rvert$.

In the Keldysh formalism both refer to the retarded functions, with `per-z` to the largest value over $z$. A warning is printed if one of them exceeds 1000.

## Tests

`mpvertex_estimators` and `mpvertex_keldysh` (in `test/unit/mpvertex/`) compare the results with exact diagonalization of small Anderson models, among them
the vertex with its Lehmann sum over four operators, and with the kernels of the papers. `mpvertex_multipoint` does it for the
Matsubara correlators of three and four operators. `mpvertex_cli` runs the program and adds up the terms of the vertex in its output.

`mpnrg_three_stages` (`test/mpnrg/check_three_stages.py`) runs `nrg` for two $z$ with the request of the program and evaluates the two files.
With `TEST_SCIENTIFIC=ON`, `scientific_mpnrg_vertex_*` compare $G$ on Matsubara frequencies with the FDM function of `nrg`, and test
the symmetric estimator in the Kondo regime: the Friedel sum rule and $\mathrm{Im}\thinspace\Sigma^R\le0$.
