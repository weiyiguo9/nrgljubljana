# `nrg-mpvertex`

`nrg-mpvertex` calculates the self-energy and the four-point vertex of the
single-impurity Anderson model from partial spectral functions (PSFs), which
`nrg` writes with `mpnrg=psf`. It works on Matsubara frequencies and in the
real-frequency Keldysh formalism, at $T>0$, for real and complex matrices, in a magnetic
field and away from particle-hole symmetry.

It provides

- the correlators $G$, $F_L$, $F_R$, $I$ and the Hartree term $H$ for each spin;
- the symmetric and the two asymmetric estimators of the self-energy;
- the vertex as a sum of [classes](#vertex) at all frequencies that a mesh of $(\nu,\nu',\omega)$ needs, or as their sum (`--dense-vertex`).

The classes depend on the number of operators in the PSFs:

| `--operators` | Classes | Vertex | Formalism |
| --- | --- | --- | --- |
| 2 | $\Gamma_{\rm bare}$, $K_1$ | up to the order $U^2$ | Matsubara and Keldysh |
| 3 | also $K_2$, $K_2'$ | up to the order $U^3$ | Matsubara and Keldysh |
| 4 | also the core | complete | Matsubara and Keldysh |

The PSFs are the same for both formalisms.

## Example

```sh
nrg-mpvertex --request psf.request
# run nrg for each z with this list of PSFs, then
nrg-mpvertex -j 4 1/psf.h5 2/psf.h5 3/psf.h5 4/psf.h5
```

The first command writes the list of the required PSFs, the last one `mpvertex.h5`. For the complete vertex, one spin component and few frequencies:

```sh
nrg-mpvertex --request psf.request --operators 4 --spins uudd
# run nrg for each z, then
nrg-mpvertex -j 4 --formalism matsubara --spins uudd --matsubara-nu=-1,0 --matsubara-transfer 0,1 */psf.h5
nrg-mpvertex -j 4 --formalism keldysh --spins uudd --keldysh-vertex 20 --keldysh-transfer 0 -o keldysh.h5 */psf.h5
```

The
datasets are listed in [HDF5 output](../../docs/docs/hdf5-output.md#mpvertexh5).

## Usage

```text
nrg-mpvertex [options] FILE...
nrg-mpvertex --request FILE
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--request FILE` | | Write the list of the required PSFs and exit |
| `--operators N` | | Use PSFs of up to `N` = 2, 3 or 4 operators. The default is 2 with `--request`, and otherwise the largest number in the files |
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
takes a fraction of a second for two operators; see [below](#time-and-accuracy-of-the-classes-with-three-and-four-operators) for larger PSFs. Files with exact energies (`mpnrg_poles=true`) have thousands of peaks per PSF already for short chains and take
about 20 seconds or more; `--formalism matsubara` avoids this. A mesh from a file (`--mesh`) needs up to twice the time if it does not contain
$-\omega$ for each $\omega$, because the responses to opposite frequencies and energies are calculated together.

The PSFs of three and four operators are evaluated one after the other, and only one of them is in memory at a time. The PSFs of one $z$ can be in several files.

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

### Number of PSFs

The request contains each required order of the operators. It omits a PSF only if charge or $S_z$ is not conserved or if it occurs twice.
PSFs that follow from others by the adjoint or by a cyclic permutation are listed, because binned PSFs fulfil these relations only approximately.
Several contacts $\lbrace q,d^\dagger\rbrace$, $\lbrace q,d\rbrace$ are multiples of the same operator ($n_\sigma$, $d^\dagger_\sigma d_{-\sigma}$, $d_\downarrow d_\uparrow$ and its adjoint). The
last column is the number of PSFs that are different if such operators are identified.

| `--spins` | 1 operator | 2 operators | 3 operators | 4 operators | Different (1, 2, 3, 4) |
| --- | --- | --- | --- | --- | --- |
| `all` | 4 | 42 | 384 | 576 | 2, 24, 192, 576 |
| `uudd,uddu,dduu,duud` | 4 | 36 | 288 | 384 | 2, 22, 144, 384 |
| `uudd` | 2 | 22 | 144 | 384 | 2, 22, 144, 384 |
| `uddu` | 3 | 22 | 144 | 384 | 2, 22, 144, 384 |
| `uuuu` | 3 | 19 | 48 | 96 | 2, 17, 24, 96 |

The four components with opposite spins need the same 384 PSFs of four operators. For the core, one of them is as expensive as all four.

### Checks of the input

The program stops if

- $T$, $U$, `Lambda`, the symmetry type, the definition of the interaction or the quantum numbers of an operator
  differ between the files;
- the grids of two files have different numbers of points per decade or different points where they overlap. The grids may
  end at different energies, as they do with the default `mpnrg_emax`;
- the interaction is not $H_{\rm int}=Un_\uparrow n_\downarrow$. The form $U(n_\uparrow-1/2)(n_\downarrow-1/2)$ defines different
  operators $q$;
- a PSF is missing for some $z$, or present twice. Use a smaller `--operators` to evaluate incomplete sets;
- a PSF of four operators is marked as connected, or only some of the PSFs of three operators that belong to one correlator;
- two files with the same $z$ have different values of the label `snapshot`;
- the weights of a PSF do not add up to its total weight;
- the sum rules $\lbrace d,d^\dagger\rbrace=1$, $\langle\lbrace q,d^\dagger\rbrace\rangle=\langle\lbrace d,q^\dagger\rbrace\rangle^*=H$ or
  $\langle\lbrace q,q^\dagger\rbrace\rangle=UH$ are violated by more than the tolerance, in units of 1, $U$ and $U^2$, or if the total weights of
  $S[d,d^\dagger,R]$ and $S[d^\dagger,d,R]$ do not add up to that of $S[R]$, where $R$ is one or two further operators, or to zero if they
  are marked as connected.

It prints a warning if more than 0.001 of a PSF lies beyond the grid, or if a weight at zero energy becomes negative when the
disconnected part is subtracted.

## Definitions

The equation numbers refer to [Lihm et al.](https://arxiv.org/abs/2310.12098), unless noted otherwise. The PSF

$$
S\lbrack O_1,O_2\rbrack(\varepsilon)=\sum_{ij}\rho_i\thinspace\langle i|O_1|j\rangle\langle j|O_2|i\rangle\thinspace\delta(\varepsilon-E_j+E_i)
$$

contains neither a time ordering nor a commutator. With $\zeta=-1$ for two fermionic operators and $\zeta=1$ otherwise,

$$
G\lbrack O_1,O_2\rbrack(z)=\int d\varepsilon\thinspace\frac{S\lbrack O_1,O_2\rbrack(\varepsilon)-\zeta S\lbrack O_2,O_1\rbrack(-\varepsilon)}{z-\varepsilon},
$$

where $z=i\omega$ for the time-ordered correlator $-\langle\mathcal{T}O_1(\tau)O_2\rangle$ on Matsubara frequencies. The frequency $\omega$ is that of $O_1$. In
the Keldysh formalism the correlator is a matrix in the indices $k=1,2$ (Eq. 68):

$$
G^{21}=G(\omega+i0),\qquad G^{12}=G(\omega-i0),\qquad G^{11}=0,
$$

$$
G^{22}=-2\pi i\left(S\lbrack O_1,O_2\rbrack(\omega)+\zeta S\lbrack O_2,O_1\rbrack(-\omega)\right).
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
$\sigma_1,\ldots,\sigma_4$. The output contains the six combinations that conserve $S_z$, or those selected with `--spins`. It is the sum (Eq. 140)

$$
\Gamma=\Gamma_{\rm bare}+\sum_{r=t,p,a}\left[K_1^r(\omega_r)+K_2^r(\nu_r,\omega_r)+K_2'^r(\nu'_r,\omega_r)\right]+\Gamma_{\rm core}.
$$

The classes $K_1$, $K_2$ and $K_2'$, and the core begin with the orders $U^2$, $U^3$ and $U^4$. The first class is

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

The other classes are connected correlators whose external legs are amputated. For a leg $i$ with the operator $x_i$ this is the linear combination
(Eq. 118)

$$
G[\ldots,\bar{x}_i,\ldots]=G[\ldots,q_i,\ldots]-\Sigma(\omega_i)\thinspace G[\ldots,d_i,\ldots]
$$

with $q_i$ and $d_i$ replaced by their adjoints for the legs 2 and 4. $\Sigma$ is $\Sigma_L(i\omega_i)$ for the legs 1 and 3, and
$\Sigma_R(-i\omega_i)$ for 2 and 4, as proposed after Eq. 141. Then (Eqs. 131, 132 and 139)

$$
K_2^t=G[\bar{x}_1,\bar{x}_2,q_{34}],\qquad K_2'^t=G[q_{12},\bar{x}_3,\bar{x}_4],
$$

$$
K_2^p=-G[\bar{x}_1,\bar{x}_3,q_{24}],\qquad K_2'^p=G[q_{13},\bar{x}_2,\bar{x}_4],
$$

$$
K_2^a=-G[\bar{x}_1,\bar{x}_4,q_{23}],\qquad K_2'^a=G[q_{14},\bar{x}_2,\bar{x}_3],
$$

$$
\Gamma_{\rm core}=G[\bar{x}_1,\bar{x}_2,\bar{x}_3,\bar{x}_4].
$$

The arguments follow from the frequencies of the legs: $\nu_r=\omega_1$ in each channel, $\nu'_t=-\omega_4$ and $\nu'_p=\nu'_a=-\omega_2$.

In the Keldysh formalism each of the 16 components is

$$
\Gamma^{k_1k_2k_3k_4}=\Gamma_{\rm bare}^{k_1k_2k_3k_4}+\sum_r\left[\frac{1}{2}K_1^{r,k_{ij}k_{kl}}
+\frac{1}{\sqrt{2}}\left(K_2^{r,k_{kl}k_ik_j}+K_2'^{r,k_{ij}k_kk_l}\right)\right]+\Gamma_{\rm core}^{k_1k_2k_3k_4},
$$

where $(ij)$ and $(kl)$ are the pairs of legs of $K_1^r$ in the order given above, with $k_{ij}=1$ if $k_i+k_j$ is even and $k_{ij}=2$ if it is odd (Eq. 72). $\Gamma_{\rm bare}$ has the additional factor $1/2$ for an odd sum
$k_1+k_2+k_3+k_4$ and vanishes for an even sum. $\Gamma^{2222}=0$. The amputation multiplies the Keldysh index of a leg by matrices (Eq. 102):

$$
G[\ldots,\bar{x}_i,\ldots]=X G[\ldots,q_i,\ldots]-\Sigma_L(\omega_i)\thinspace G[\ldots,d_i,\ldots]\quad(i=1,3),
$$

$$
G[\ldots,\bar{x}_i,\ldots]=G[\ldots,q^\dagger_i,\ldots]X-G[\ldots,d^\dagger_i,\ldots]\thinspace\Sigma_R(-\omega_i)\quad(i=2,4).
$$

A fully retarded component has a single index 1, for example $2\Gamma^{1222}$, which is the analytic continuation of the Matsubara vertex.

### Size of the vertex

Only the core depends on three frequencies. The program writes the classes: $K_1^r$, $K_2^r$ and $K_2'^r$ at each value of their arguments that occurs for
the requested $\nu,\nu'$ and $\omega$, and the core for each $\omega$ as a matrix in $\nu$ and $\nu'$. [HDF5 output](../../docs/docs/hdf5-output.md#mpvertexh5)
shows how to add them. For 256 positive $\nu$ and 33 transfer frequencies $K_1$ has 1.6 MB for both formalisms.

`--dense-vertex` also writes the sum of the classes that are present, for all Keldysh components. With all six spin components the size of the file is 96 bytes per point $(\nu,\nu',\omega)$ on
Matsubara frequencies and 1.5 kB in the Keldysh formalism, 14 GB in this example. Without this option the core on real frequencies has 256 bytes per point and spin component. The program calculates and writes one matrix of the sum in
$\nu$ and $\nu'$ at a time, so the memory does not depend on the number of transfer frequencies.

### Correlators of three and four operators

With the partial sums $\Omega_j=i(\omega_{p_1}+\ldots+\omega_{p_j})$ and the sign $\mathrm{sgn}(p)$ of the exchange of fermionic operators, the correlator of $l$ operators is
([Kugler, Lee and von Delft](https://arxiv.org/abs/2101.00707), Eqs. 39 and 45)

$$
G=\sum_p\mathrm{sgn}(p)\int d\varepsilon_1\ldots d\varepsilon_{l-1}\thinspace S\lbrack O_{p_1},\ldots,O_{p_l}\rbrack(\varepsilon_1,\ldots,\varepsilon_{l-1})
\prod_{j=1}^{l-1}\frac{1}{\Omega_j-\varepsilon_j},
$$

where $\varepsilon_j$ is the energy of the state after $O_{p_j}$ minus that of the first state. If a bosonic partial sum $\Omega_j$ vanishes, the program combines the
term with that of the cyclic permutation that begins with $O_{p_{j+1}}$, which contains the same states. With $f=\prod_{i\neq j}(\Omega_i-\varepsilon_i)^{-1}$ and
$f'=\prod_{i\neq j}(\Omega_i-\varepsilon_i+\varepsilon_j)^{-1}$ the product is replaced by

$$
-\frac{1}{2}\left[\frac{f-f'}{\varepsilon_j}+(f+f')\frac{\tanh(\varepsilon_j/2T)}{\varepsilon_j}\right].
$$

It is a smooth function of $\varepsilon_j$. Its limit $\varepsilon_j\to0$ is the anomalous term (Eq. 46), so no energy has to be classified as zero.

The disconnected parts are subtracted for each $z$ from the correlators, not from the PSFs. For $\delta$ functions of the frequencies and $\beta=1/T$ they are

$$
-\beta\thinspace\delta_{\omega_1+\omega_2,0}\thinspace G_{12}G_{34}+\beta\thinspace\delta_{\omega_1+\omega_4,0}\thinspace G_{14}G_{32}
$$

in $G[d_1,d^\dagger_2,d_3,d^\dagger_4]$, and $-\beta\thinspace\delta_{\omega_C,0}\langle C\rangle G[d_a,d_c^\dagger]$ in $G[C,d_a,d_c^\dagger]$ with a contact $C$. The second one
is absent if the PSFs of three operators are marked as connected in the file: `nrg` then has calculated them with $C-\langle C\rangle$, see
[the solver](../../docs/docs/mpnrg.md#partial-spectral-functions).

### Correlators of three and four operators on real frequencies

With $\Omega_j=\omega_{p_1}+\ldots+\omega_{p_j}$, each order $p$ of $l$ operators has $l$ retarded kernels, $s=1,\ldots,l$ ([Kugler, Lee and von Delft](https://arxiv.org/abs/2101.00707), Eqs. 52, 63 and 67),

$$
K^{[s]}=\prod_{j=1}^{s-1}\frac{1}{\Omega_j-i0-\varepsilon_j}\prod_{j=s}^{l-1}\frac{1}{\Omega_j+i0-\varepsilon_j}.
$$

If $s_1<s_2<\ldots$ are the positions in the order $p$ of the operators with the Keldysh index 2, then

$$
G^{k_1\ldots k_l}=\frac{2}{2^{l/2}}\sum_p\mathrm{sgn}(p)\int d\varepsilon_1\ldots d\varepsilon_{l-1}\thinspace S[O_{p_1},\ldots,O_{p_l}]\left(K^{[s_1]}-K^{[s_2]}+K^{[s_3]}-\ldots\right).
$$

For two operators this is the matrix above. A peak is broadened in each $\varepsilon_j$ on its own, with the [kernel](#broadening) for fermionic correlators if the first $j$ operators
change the fermion parity, and with that for bosonic ones otherwise.

The disconnected part contains $\delta$ functions of the frequencies. It is subtracted for each $z$ from the PSFs before they are broadened ([Lee, Kugler and von Delft](https://arxiv.org/abs/2101.00708), Eq. 78):

$$
\begin{aligned}
S^{\rm dis}[O_1,O_2,O_3,O_4]={}&S_{12}(\varepsilon_1)S_{34}(\varepsilon_3)\delta(\varepsilon_2)-S_{13}(\varepsilon_1)S_{24}(\varepsilon_3)\delta(\varepsilon_2-\varepsilon_1-\varepsilon_3) \cr
&+\delta(\varepsilon_3-\varepsilon_1)\int d\varepsilon\thinspace S_{14}(\varepsilon_1)S_{23}(\varepsilon)\delta(\varepsilon_2-\varepsilon_1-\varepsilon),
\end{aligned}
$$

and $\langle C\rangle S[d_a,d^\dagger_c]$ for a contact $C$, at $(0,\varepsilon)$, $(\varepsilon,\varepsilon)$ or $(\varepsilon,0)$ if $C$ is the first, second or third operator. PSFs of
three operators that are marked as connected do not contain it, and nothing is subtracted from them. With bins, $\varepsilon_1+\varepsilon$ is divided between two grid points. The PSFs of the
solver for two and for four operators differ by the errors of the bins and of the truncation, so a small part remains; it is largest where a bosonic frequency $\omega_r$ vanishes. In the same
place, transitions without change of energy contribute a peak of the width $\gamma$, as in $K_1$.

### Disconnected part and zero frequency

This section refers to correlators of two operators. $K_1$ contains the connected correlators. Unless the solver has done it, the program subtracts $\langle O_1\rangle\langle O_2\rangle$ from the PSFs at
$\varepsilon=0$, before broadening and separately for each $z$. For the total Matsubara correlator this means
$G_{\rm con}=G_{\rm tot}+\beta\delta_{\omega,0}\langle O_1\rangle\langle O_2\rangle$: the sign follows from the definition of $G$ above.

At zero bosonic Matsubara frequency, transitions without change of energy contribute the anomalous term $-\beta S$. The program uses the
equivalent form

$$
G(0)=-\int d\varepsilon\left(S\lbrack O_1,O_2\rbrack(\varepsilon)+S\lbrack O_2,O_1\rbrack(-\varepsilon)\right)\frac{\tanh(\varepsilon/2T)}{\varepsilon}
$$

for $\lvert\varepsilon\rvert\leq T$. It contains this term as the limit $\varepsilon\to0$, so no energy has to be classified as zero and there is no
imaginary shift. $G(0)$ is the isothermal susceptibility.

In the Keldysh formalism, transitions without change of energy contribute to $G^{22}$ only, as a peak with the width $\gamma$ at $\omega=0$. The
retarded function at $\omega=0$ therefore differs from $G(0)$ if such transitions have weight.

## Time and accuracy of the classes with three and four operators

On Matsubara frequencies, the time for one PSF of four operators is proportional to

$$
N F_3+P_{12}(F_{23}+F_0)+P_1F,
$$

with the number of peaks $N$, the numbers $P_{12}$ and $P_1$ of different $(\varepsilon_1,\varepsilon_2)$ and $\varepsilon_1$, and the number of points $F$ of the core for one spin component.
$F_{23}$ and $F_3$ are the numbers of different $(\Omega_2,\Omega_3)$ and $\Omega_3$ among them, and $F_0$ is the number of points with $\Omega_2=0$. For three operators it is
$NF_2+P_1F$. The sums over all PSFs and all $z$ are needed. For a synthetic PSF on a grid with 363 points per axis, the averages over the 24 orders of the operators are, on an
Apple M4,

| Bins | $\nu\times\nu'\times\omega$ | 1 thread | 4 threads | 384 PSFs, 4 threads |
| --- | --- | --- | --- | --- |
| $10^6$ | $1\times1\times1$ | 0.006 s | 0.002 s | 1 s |
| $10^6$ | $4\times4\times1$ | 0.015 s | 0.005 s | 2 s |
| $10^6$ | $32\times32\times1$ | 0.23 s | 0.07 s | 28 s |
| $10^6$ | $32\times32\times5$ | 0.27 s | 0.09 s | 34 s |
| $10^7$ | $1\times1\times1$ | 0.04 s | 0.02 s | 7 s |
| $10^7$ | $4\times4\times1$ | 0.12 s | 0.05 s | 18 s |
| $10^7$ | $32\times32\times1$ | 1.2 s | 0.37 s | 143 s |

Reading the files can take longer. The 384 PSFs of `uudd` with 8 bins per decade, `keep=300` and $T=10^{-5}$ have 1.7 GB. With `-j 4` the evaluation takes 10 s for
$2\times2\times2$ and 12 s for $32\times32\times1$ frequencies, including the input, and needs 0.3 GB of memory. The [calculation of the PSFs](../../docs/docs/mpnrg.md#cost-of-three-and-four-operators)
takes much longer than that.

On real frequencies the time for one PSF of four operators is proportional to $NF_3+2P_{12}F_{23}+3P_1F$, where $F$ is the number of points of the core and $F_3$ and $F_{23}$ are defined
as above, for the real frequencies. Complex matrices are expected to take two to three times as long. The time is expected to increase linearly with the number of transfer frequencies, and with a power of `mpnrg_bins` between 2
(the second term, for many frequencies) and 3 (the first). The memory is that of one PSF, of the output and of the
tables of the responses, about 16 bytes times $F$ and the number of grid points for each energy axis of up to 256 points per thread. For 384 PSFs with $N\le65\thinspace000$ (`keep=100`, 4 bins per decade) and $41\times41\times1$ frequencies the
program took 7 s for both formalisms with `-j 3`, on an Apple M4 that was busy with other work, and needed 0.16 GB. Times for larger files are given below. Exact energies take much longer than
bins, because the number of different energies is larger; use few frequencies.

The self-energy on real frequencies was compared with an independent calculation, the case `02-qsz` of
[sigma-trick-reference](https://github.com/donrolih/sigma-trick-reference): FDM spectral functions of `nrg` for 64 values of $z$, broadened
with `broaden`, with the real parts from a Kramers–Kronig transformation on the mesh, for $U=0.5$, $\Gamma=0.03$, $\delta=0.1$, a magnetic field $B=0.01$, $\Lambda=2$, $T=10^{-10}$ and `keepenergy=10`. With
the same parameters, `mpnrg_bins=32`, the mesh of the reference and `--sigma 0.6` (its `broaden_alpha`), $U\langle n_\sigma\rangle$ agrees to six decimal places. $\Sigma^R_S$ differs from the
symmetric estimator of the reference by at most $4\cdot10^{-4}$ (spin up) and $7\cdot10^{-4}$ (spin down) of the largest $\lvert\Sigma_\sigma\rvert$ for $\lvert\omega\rvert<0.5$, and by
$1\cdot10^{-3}$ and $5\cdot10^{-3}$ between 0.5 and the end of the mesh at 2; $\Sigma_L$ differs from its $F/G$ by at most $6\cdot10^{-4}$ below 0.5 and $1\cdot10^{-2}$ above, and $G$ by $1.2\cdot10^{-3}$ of its largest absolute value. With
`--sigma 0.3` the self-energy changes by up to 0.2 of its largest value, so that the two calculations agree much better than either is converged in the width. The reference
counts the level energies as interaction: its self-energy is $\Sigma_\sigma+\delta-U/2\pm B/2$.

On real frequencies, $K_2$, $K_2'$ and the core are tested with exact energies, see [Tests](#tests). With broadening, the vertex was calculated for the two cases of
Lihm et al., Sec. V: the symmetric Anderson model in a flat band of half-width 1, with `symtype=QS`, $\Lambda=4$, $z=0.25$, 0.5, 0.75 and 1, and the default widths and frequencies
($41\times41$ values of $\nu$ and $\nu'$ up to $10\thinspace T$, $\omega=0$). For the strong interaction, $U=0.2$, $\Gamma=0.04$ and $T=10^{-4}$, with 18 shells:

| `keep` | `mpnrg_bins` | $z$ | Matsubara vertex at $\nu,\nu'=\pm\pi T$ | $2\Gamma^{1222}$ at zero frequencies | $Z$ | Asymmetry |
| --- | --- | --- | --- | --- | --- | --- |
| 300 | 8 | 4 | 1.559 | 1.628 | 0.350 | $6\cdot10^{-5}$ |
| 450 | 4 | 4 | 1.363 | 1.431 | 0.333 | $3\cdot10^{-4}$ |
| 450 | 8 | 4 | 1.564 | 1.633 | 0.350 | $7\cdot10^{-5}$ |
| 700 | 8 | 4 | 1.562 | 1.631 | 0.350 | $6\cdot10^{-5}$ |
| 450 | 16 | 1 | 1.603 | 1.671 | 0.355 | $4\cdot10^{-5}$ |
| 450 | 16 | 2 | 1.610 | 1.679 | 0.354 | $2\cdot10^{-5}$ |
| 450 | 16 | 4 | 1.608 | 1.677 | 0.354 | $2\cdot10^{-5}$ |

The vertices are $\Gamma_{\uparrow\uparrow\downarrow\downarrow}/U$, the Matsubara vertex is the average of the four points, and $Z$ is from $\Sigma_S$ at $\nu=\pi T$. With one and two values of $z$, the last ones
were used. At half filling and for real matrices, $\Gamma^{k}(\nu,\nu')=(-1)^{1+k_1+k_2+k_3+k_4}\thinspace\Gamma^{k}(-\nu,-\nu')^*$ at $\omega=0$. The last column is the largest violation of
this relation for $k=1222$ on these frequencies, divided by $U$; the component varies by $0.11\thinspace U$ to $0.14\thinspace U$ there.

- `keep=300` multiplets are enough: up to 700 the vertex changes by 0.3%.
- Eight bins per decade are not enough. From 8 to 16 bins the vertex increases by 3%, a fifth of the change from 4 to 8. Lihm et al. also used 16 bins per decade for this case.
- The asymmetry is that of the core, and decreases by a factor of about 4 for each doubling of the bins. $K_1$ obeys the relation up to rounding, and $K_2$ and $K_2'$ to
  $10^{-5}\thinspace U$, where they reach $3\thinspace U$. This requires that the PSFs of three operators come
  [without their disconnected parts](../../docs/docs/mpnrg.md#partial-spectral-functions) from the solver.
- The Keldysh vertex at zero frequencies is linear in $\sigma^2$: 1.638, 1.677 and 1.731 for `--sigma` 0.2, 0.3 and 0.4 with 16 bins. The limit of zero width, 1.607, agrees with the
  Matsubara vertex, 1.608; with 8 bins they are 1.562 and 1.564. Lihm et al. show the same dependence in their Fig. 23. With `--gamma` 0.25 and 1 the vertex is 1.679 and 1.676.
- The fluctuation-dissipation relations of the vertex at $\omega=0$ (Eqs. 147a–c) are violated by at most $0.005\thinspace U$, $0.021\thinspace U$ and $0.001\thinspace U$ with 16 bins, where their
  left-hand sides reach $0.85\thinspace U$, $0.19\thinspace U$ and $0.003\thinspace U$. The second violation depends on $\gamma$: it is $0.010\thinspace U$ for `--gamma 0.25` and $0.087\thinspace U$ for `--gamma 1`.
- For a band of infinite width and $T=0$, the susceptibilities of the Bethe ansatz (in the form of [Zlatić and Horvatić](https://doi.org/10.1103/PhysRevB.28.6904)) give
  $\Gamma_{\uparrow\downarrow}(0)=1.583\thinspace U$, $Z=0.364$ and $Z\thinspace\Gamma_{\uparrow\downarrow}/(\pi\Gamma)=0.918$ for $U/(\pi\Gamma)=1.59$. The calculation with 16 bins has $1.608\thinspace U$, 0.354 and 0.907.
  A part of the difference is the width of the band: for $U=0.02$, $\Gamma=0.004$ and $T=10^{-5}$ (21 shells, 8 bins) the Matsubara vertex is $1.530\thinspace U$ and $Z$ is 0.358, instead of
  $1.564\thinspace U$ and 0.350 with 8 bins above, and for $T=10^{-6}$ (24 shells) they are $1.524\thinspace U$ and 0.357. With the change from 8 to 16 bins of the table added, the wide band gives
  $1.57\thinspace U$ and 0.362. Lihm et al. give $1.6\thinspace U$ and $Z=0.36$ from the energy levels of NRG.

For the weak interaction, $U=0.05$, $\Gamma=0.1$ and $T=10^{-3}$, with 15 shells, `keep=450` and 8 bins, the Matsubara vertex is $1.0052\thinspace U$ and $2\Gamma^{1222}$ at zero frequencies is
$1.0057\thinspace U$, or $1.0051\thinspace U$ in the limit of zero width. The Bethe ansatz gives $1.0050\thinspace U$. $Z$ is 0.9855 (0.9867) and $Z\thinspace\Gamma_{\uparrow\downarrow}/(\pi\Gamma)$ is 0.1577 (0.1578). The three relations
are violated by $0.0008\thinspace U$, $0.0026\thinspace U$ and $0.0002\thinspace U$, where their left-hand sides reach $0.5\thinspace U$, $0.028\thinspace U$ and $0.00005\thinspace U$, and the asymmetry is
$4\cdot10^{-7}\thinspace U$.

The strong interaction was also evaluated on $129\times129$ real frequencies up to $U$ and on $101\times101$ up to the Kondo temperature, $5\cdot10^{-3}=50\thinspace T$, with 16 bins.
The components have the structures of Figs. 17 and 18 of Lihm et al., with $\lvert\Gamma^k-\Gamma^k_{\text{bare}}\rvert$ up to $25\thinspace U$. On the line $\nu'=\nu$, the Matsubara vertex and the imaginary parts
of the causal vertex and of $2\Gamma^{1222}$ follow the Fermi liquid, Eq. (146), with the parameters of the Bethe ansatz within $0.05\thinspace U$ up to the Kondo temperature. On the line $\nu'=-\nu$ they
leave it above a quarter of the Kondo temperature. The asymmetry grows with the frequencies: for $k=1222$ it is at most
$0.0008\thinspace U$ up to the Kondo temperature and $0.06\thinspace U$ up to $U$, where the component reaches $0.7\thinspace U$ and $7\thinspace U$, and for all components
$0.003\thinspace U$ and $0.16\thinspace U$. With 8 bins it is $0.003\thinspace U$ and $0.13\thinspace U$ for $k=1222$. It is the asymmetry of the core: the other classes together violate the
relation by at most $0.002\thinspace U$ up to $U$. On the line $\nu'=\nu$, the real part of $2\Gamma^{1222}$ at the Kondo temperature is $1.85\thinspace U$ below and above zero with
16 bins, and $1.82\thinspace U$ and $1.81\thinspace U$ with 8. These evaluations took 30 min and 15 min with `-j 64`. For the weak interaction on $129\times129$ frequencies up to
$4\Gamma$ (Fig. 14), with 8 bins, the asymmetry is at most $5\cdot10^{-5}\thinspace U$ for $k=1222$, where the component reaches $0.13\thinspace U$, and $2\cdot10^{-4}\thinspace U$ for all
components; this took 5 min with `-j 42`.

The PSFs of the strong interaction took, for one $z$ with 4 MPI ranks of 8 threads on a node with two AMD EPYC 7742 (128 cores; the four $z$ ran side by side), 110 s, 500 s and 2600 s for
4, 8 and 16 bins per decade with `keep=450`, and 160 s and 1700 s for `keep=300` and 700 with 8 bins. The files have 0.4 GB, 1.0 GB and 6 GB for each $z$. For the four files and the default
frequencies, `nrg-mpvertex -j 32` took 25 s, 127 s and 689 s and needed up to 0.4 GB.

The error from the bins decreases with the square of the distance of the grid points if each energy is distributed on its own. If $\varepsilon_2$ is instead the sum of the grid points of
$\varepsilon_1$ and $\varepsilon_2-\varepsilon_1$, distributed between grid points once more, it is displaced by the distance of the grid points at $\varepsilon_1$. The order is the same only if
this distance is smaller than $T$. For a small Anderson model at the energies 0.1 to 1, the largest relative error of the core is

| $T$ | Bins | 16 per decade | 32 | 64 | 128 |
| --- | --- | --- | --- | --- | --- |
| 0.05 | independent | 0.0008 | 0.0003 | 0.0001 | 0.00003 |
| 0.05 | sum | 0.008 | 0.002 | 0.0008 | 0.0001 |
| $10^{-3}$ | independent | 0.006 | 0.001 | 0.0003 | 0.0001 |
| $10^{-3}$ | sum | 2.5 | 0.06 | 0.02 | 0.005 |
| $10^{-5}$ | independent | 0.005 | 0.0009 | 0.0002 | 0.0001 |
| $10^{-5}$ | sum | 244 | 0.06 | 0.02 | 0.006 |

If the two grid points nearly cancel, the error is proportional to $1/T$. A finer grid does not exclude this.

Truncation is a further source of errors. At low temperatures the vertex is a small difference of large terms, and the program reports large condition numbers. An example is the
symmetric Anderson model with $U=0.2$, $\Gamma=0.02$, $\Lambda=2$ and $T=10^{-5}$, far below the Kondo temperature. In the Kondo regime
$Z\thinspace\Gamma_{\uparrow\uparrow\downarrow\downarrow}/(\pi\Gamma)$ at the lowest frequencies should be close to 1 (the Wilson ratio minus 1), with $Z$ from $\Sigma_S$ at $\nu=\pi T$:

| `keep` | `mpnrg_bins` | $z$ | $\Gamma_{\uparrow\uparrow\downarrow\downarrow}$ at $\nu=\nu'=\pi T$, $\omega=0$ | $Z$ | $Z\Gamma_{\uparrow\uparrow\downarrow\downarrow}/(\pi\Gamma)$ |
| --- | --- | --- | --- | --- | --- |
| 100 | 4 | 0.5 | 3.50 | 0.056 | 3.13 |
| 100 | 4 | 1 | 2.58 | 0.056 | 2.28 |
| 300 | 4 | 0.5 | 1.42 | 0.061 | 1.39 |
| 300 | 4 | 1 | 1.12 | 0.061 | 1.09 |
| 300 | 4 | 0.5 and 1 | 1.27 | 0.061 | 1.24 |
| 300 | 8 | 0.5 | 1.62 | 0.066 | 1.71 |
| 1000 | 4 | 0.5 | 0.98 | 0.059 | 0.92 |

The results for the two values of $z$ differ by about 30%. The core alone is about 13, and it changes by only about 15% between the calculations with 300 and 1000 states. Check the convergence in
`keep`, `mpnrg_bins` and the number of $z$ for the vertex itself, not for its classes.

## Broadening

The Matsubara functions are not broadened. For real frequencies each peak of a PSF is broadened before the correlators are formed, for more than two operators in each energy:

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
does not depend on the order. The amputation of $K_2$, $K_2'$ and the core contains the self-energies: `averaged` uses those of the averaged correlators for all $z$, and
`per-z` averages the classes that were calculated with the self-energies of each $z$. The disconnected parts are those of each $z$ in both cases.

## Conditioning

At a frequency where $G$ is nearly zero, $\Sigma$ is large or not determined by the data. The program does not modify such values. It writes two
condition numbers for each frequency, which are the factors that amplify relative errors of the input:

- `condition_G`: $\sum\lvert\text{terms}\rvert/\lvert G\rvert$ for the sum over the peaks;
- `condition_Sigma_S`: $(\lvert H\rvert+\lvert I\rvert+\lvert F_LF_R/G\rvert)/\lvert\Sigma_S\rvert$.

In the Keldysh formalism both refer to the retarded functions, with `per-z` to the largest value over $z$.

With PSFs of three or four operators there are two more:

- `vertex_condition_G`, and `keldysh_vertex_condition_G` for real frequencies: the largest `condition_G` at the frequencies of the legs, where the amputation divides by $G$;
- `condition` in the group `vertex`, with the core: the sum of the absolute values of all contributions to $\Gamma$ divided by $\lvert\Gamma\rvert$, for each point. A
  contribution is $\Gamma_{\rm bare}$, $K_1^r$, a disconnected part, or the term of one PSF with the factors of its amputation. It approaches 1 at large
  frequencies and is largest at small ones: about 65 at low temperatures for a small Anderson model with a finite $G(i\omega\to0)$. If $G$ vanishes there, as in a
  particle-hole symmetric model with a gap, it is proportional to $1/T$. In the Keldysh formalism the absolute value is the norm of the vector of the 16 components, and the disconnected
  part is contained in the PSF.

A warning is printed if one of these numbers exceeds 1000.

## Tests

`mpvertex_estimators` and `mpvertex_keldysh` (in `test/unit/mpvertex/`) compare the results with exact diagonalization of small Anderson models, among them
the vertex with its Lehmann sum over four operators, and with the kernels of the papers. `mpvertex_multipoint` does it for the
Matsubara correlators of three and four operators. `mpvertex_four_point` compares the complete vertex for all spin
components with the amputated connected correlator of exact diagonalization, $K_2$ and $K_2'$ with Eq. (120), and the Hubbard atom at half filling with the formulas of
[Thunström et al.](https://doi.org/10.1103/PhysRevB.98.235107), Eqs. (2), (3), (6a), (10)–(12) and Table I. It also tests the orders in $U$, crossing symmetry, the limit of large
$\nu'$ and the convergence with the density of the grid. `mpvertex_keldysh_vertex` compares the
Keldysh correlators of up to four operators, for all components, with the evolution in time of exact eigenstates, and the connected PSFs with Wick's theorem. The vertex is compared with the connected correlator divided by
the Green functions, in the limit of a small width, and with the matrices of Eq. (102) written out. Crossing symmetry, complex conjugation and causality hold at any width.
`mpvertex_cli` runs the program and adds up the terms of the vertex in its output.

`mpnrg_three_stages` (`test/mpnrg/check_three_stages.py`) runs `nrg` for two $z$ with the request of the program and evaluates the two files.
With `TEST_SCIENTIFIC=ON`, `scientific_mpnrg_vertex_*` compare $G$ on Matsubara frequencies with the FDM function of `nrg`, and test
the symmetric estimator in the Kondo regime: the Friedel sum rule and $\mathrm{Im}\thinspace\Sigma^R\le0$.
