"""Shell-diagonal expansion of 2-, 3- and 4-point PSFs, Eqs. (56)-(71) of the paper.

S[O1..Ol](eps_1..eps_(l-1)): eps_j is the energy of state j+1 relative to state 1. The
expansions are written as in the paper: O^eps ("resolve", sign +1) attaches
eps = E_column - E_row to every matrix element, O^(-eps) (sign -1) eps = E_row - E_column.

The reduced density matrix of the K sector is not diagonal, so the equivalent forms of a
trace, Eqs. (61) and (67), differ once restricted to a shell. The form used for each
sector is that of the final formulas:
  - direct traces, Eqs. (57), (63), (69): the product rho A is formed first, and all
    energies are relative to the row index of rho;
  - sliced K(D) composites, Eqs. (65), (70b), (70c), (71c): A is sliced without rho, with
    energies relative to its own row index. rho enters in the later shells.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np

from .binning import Axis, ExactPoles, Histogram, LogGrid, histogram
from .density import reduced_density_matrices
from .shells import ShellStructure

# Eq. (71b) slices this combination; it is converted to eps2 when contributions are summed.
DIFFERENCE = "eps2-eps1"


@dataclass(frozen=True)
class Sliced:
    """Matrices data[k, i, j]; slice k sits at the label labels[axis][k] of each resolved axis."""

    data: np.ndarray
    odd: bool
    labels: dict[str, np.ndarray]


@dataclass(frozen=True)
class Contribution:
    """Weights of one shell trace. path = ((n, sector), (n', sector), ...), n < n' < ..."""

    path: tuple[tuple[int, str], ...]
    labels: dict[str, np.ndarray]
    weights: np.ndarray


def multiply(*factors: Sliced) -> Sliced:
    """Matrix product; the slices of the factors are combined in all pairs."""
    a, *rest = factors
    for b in rest:
        data = a.data[:, None] @ b.data[None]
        used = np.nonzero(np.any(data != 0, axis=(2, 3)))
        labels = {axis: values[used[0]] for axis, values in a.labels.items()}
        labels |= {axis: values[used[1]] for axis, values in b.labels.items()}
        a = Sliced(data[used], a.odd != b.odd, labels)
    return a


class Expansion:
    """PSFs of one shell structure on one kind of frequency axis."""

    def __init__(self, structure: ShellStructure, axis: Axis) -> None:
        self.structure = structure
        self.axis = axis
        self.rho = reduced_density_matrices(structure)
        self.contributions: list[Contribution] = []

    def psf(self, operators: Sequence[str]) -> list[Contribution]:
        """All contributions to S[operators], for 2, 3 or 4 operator names."""
        self.contributions = []
        seeds = [self.structure.operators[name] for name in operators]
        sliced = [Sliced(op.matrix[None], op.odd, {}) for op in seeds]
        expand = {2: self.expand2, 3: self.expand3, 4: self.expand4}[len(operators)]
        expand(*sliced, tuple(f"eps{j}" for j in range(1, len(operators))), 0, ())
        return self.contributions

    # Building blocks

    def at_shell(self, op: Sliced, n: int) -> Sliced:
        """From the incoming basis of shell n to its eigenstates."""
        return Sliced(self.structure.propagate(op.data, op.odd, n), op.odd, op.labels)

    def block(self, op: Sliced, n: int, sectors: str) -> Sliced:
        rows, columns = (self.structure.shells[n].states(sector) for sector in sectors)
        return Sliced(op.data[:, rows][:, :, columns], op.odd, op.labels)

    def density(self, n: int, sector: str) -> Sliced:
        return self.block(Sliced(self.rho[n][None], False, {}), n, sector * 2)

    def resolve(self, op: Sliced, n: int, sectors: str, sign: int, axis: str) -> Sliced:
        """O^eps (sign = 1) or O^(-eps) (sign = -1) for a block O of shell n."""
        shell = self.structure.shells[n]
        E_row, E_column = (shell.energies[shell.states(sector)] for sector in sectors)
        k, i, j = np.nonzero(op.data)
        labels, shares = self.axis.split(sign * (E_column[j] - E_row[i]))
        elements, side = np.nonzero(shares)
        distinct, which = np.unique(labels[elements, side], return_inverse=True)
        k, i, j = k[elements], i[elements], j[elements]
        pairs, slot = np.unique(k * len(distinct) + which, return_inverse=True)
        data = np.zeros((len(pairs), *op.data.shape[1:]), dtype=complex)
        np.add.at(data, (slot, i, j), op.data[k, i, j] * shares[elements, side])
        count = max(len(distinct), 1)
        new = {name: values[pairs // count] for name, values in op.labels.items()}
        return Sliced(data, op.odd, new | {axis: distinct[pairs % count]})

    def trace(self, a: Sliced, b: Sliced, path: tuple[tuple[int, str], ...]) -> None:
        """Record tr[a b] for all pairs of slices."""
        size = a.data.shape[1] * a.data.shape[2]
        weights = a.data.reshape(len(a.data), size) @ b.data.transpose(0, 2, 1).reshape(len(b.data), size).T
        ka, kb = np.nonzero(weights)
        labels = {axis: values[ka] for axis, values in a.labels.items()}
        labels |= {axis: values[kb] for axis, values in b.labels.items()}
        self.contributions.append(Contribution(path, labels, weights[ka, kb]))

    # Expansions. `first` is the first shell of the sum and the operators are given in its
    # incoming basis. A refinement of the K..K sector of shell n therefore starts at n + 1.

    def expand2(self, A: Sliced, B: Sliced, axes: tuple[str, ...], first: int, path: tuple) -> None:
        """Eqs. (56)-(59); with first = n + 1, the refinements (66), (70)."""
        (eps1,) = axes
        for n in range(first, self.structure.last + 1):
            A, B = self.at_shell(A, n), self.at_shell(B, n)
            for x1, x2 in product("DK", repeat=2):
                if x1 + x2 == "KK":
                    continue
                rho_A = multiply(self.density(n, x1), self.block(A, n, x1 + x2))
                self.trace(self.resolve(rho_A, n, x1 + x2, 1, eps1), self.block(B, n, x2 + x1), (*path, (n, x1 + x2)))
            A, B = self.block(A, n, "KK"), self.block(B, n, "KK")

    def expand3(self, A: Sliced, B: Sliced, C: Sliced, axes: tuple[str, ...], first: int, path: tuple) -> None:
        """Eqs. (62)-(66); with first = n + 1, the refinements (71)."""
        eps1, eps2 = axes
        for n in range(first, self.structure.last + 1):
            A, B, C = (self.at_shell(op, n) for op in (A, B, C))
            for x1, x2, x3 in product("DK", repeat=3):
                sector = x1 + x2 + x3
                here = (*path, (n, sector))
                if sector in ("KKK", "KKD", "KDK"):
                    continue
                # Eq. (63): D** and KDD
                rho_A = multiply(self.density(n, x1), self.block(A, n, x1 + x2))
                left = multiply(self.resolve(rho_A, n, x1 + x2, 1, eps1), self.block(B, n, x2 + x3))
                self.trace(left, self.resolve(self.block(C, n, x3 + x1), n, x3 + x1, -1, eps2), here)
            A_KK, B_KK, C_KK = (self.block(op, n, "KK") for op in (A, B, C))
            if n < self.structure.last:
                # Eqs. (64b), (66a): S[A_KK, B_KD (C_DK)^(-eps2)](eps1)
                C_sliced = self.resolve(self.block(C, n, "DK"), n, "DK", -1, eps2)
                self.expand2(A_KK, multiply(self.block(B, n, "KD"), C_sliced), (eps1,), n + 1, (*path, (n, "KKD")))
                # Eqs. (65b), (66b): S[(A_KD)^eps1 B_DK, C_KK](eps2)
                A_sliced = self.resolve(self.block(A, n, "KD"), n, "KD", 1, eps1)
                self.expand2(multiply(A_sliced, self.block(B, n, "DK")), C_KK, (eps2,), n + 1, (*path, (n, "KDK")))
            A, B, C = A_KK, B_KK, C_KK

    def expand4(self, A: Sliced, B: Sliced, C: Sliced, D: Sliced, axes: tuple[str, ...], first: int, path: tuple) -> None:
        """Eqs. (68)-(71)."""
        eps1, eps2, eps3 = axes
        for n in range(first, self.structure.last + 1):
            A, B, C, D = (self.at_shell(op, n) for op in (A, B, C, D))
            for sectors in product("DK", repeat=4):
                x1, x2, x3, x4 = sectors
                sector = "".join(sectors)
                if x1 == "K" and sector != "KDDD":
                    continue
                # Eq. (69): D*** and KDDD
                rho_A = multiply(self.density(n, x1), self.block(A, n, x1 + x2))
                rho_AB = multiply(self.resolve(rho_A, n, x1 + x2, 1, eps1), self.block(B, n, x2 + x3))
                left = multiply(self.resolve(rho_AB, n, x1 + x3, 1, eps2), self.block(C, n, x3 + x4))
                self.trace(left, self.resolve(self.block(D, n, x4 + x1), n, x4 + x1, -1, eps3), (*path, (n, sector)))
            A_KK, B_KK, C_KK, D_KK = (self.block(op, n, "KK") for op in (A, B, C, D))
            if n < self.structure.last:
                A_sliced = self.resolve(self.block(A, n, "KD"), n, "KD", 1, eps1)
                D_sliced = self.resolve(self.block(D, n, "DK"), n, "DK", -1, eps3)
                AB = multiply(A_sliced, self.block(B, n, "DK"))  # (A_KD)^eps1 B_DK
                CD = multiply(self.block(C, n, "KD"), D_sliced)  # C_KD (D_DK)^(-eps3)

                # Eq. (70a): S[A_KK, B_KD (C_DD (D_DK)^(-eps3))^(-eps2)](eps1)
                tail = self.resolve(multiply(self.block(C, n, "DD"), D_sliced), n, "DK", -1, eps2)
                self.expand2(A_KK, multiply(self.block(B, n, "KD"), tail), (eps1,), n + 1, (*path, (n, "KKDD")))
                # Eq. (70b): S[(A_KD)^eps1 B_DK, C_KD (D_DK)^(-eps3)](eps2)
                self.expand2(AB, CD, (eps2,), n + 1, (*path, (n, "KDKD")))
                # Eq. (70c): S[((A_KD)^eps1 B_DD)^eps2 C_DK, D_KK](eps3)
                head = self.resolve(multiply(A_sliced, self.block(B, n, "DD")), n, "KD", 1, eps2)
                self.expand2(multiply(head, self.block(C, n, "DK")), D_KK, (eps3,), n + 1, (*path, (n, "KDDK")))

                # Eq. (71a): S[A_KK, B_KK, C_KD (D_DK)^(-eps3)](eps1, eps2)
                self.expand3(A_KK, B_KK, CD, (eps1, eps2), n + 1, (*path, (n, "KKKD")))
                # Eq. (71b): S[A_KK, (B_KD)^(eps2-eps1) C_DK, D_KK](eps1, eps3)
                B_sliced = self.resolve(self.block(B, n, "KD"), n, "KD", 1, DIFFERENCE)
                BC = multiply(B_sliced, self.block(C, n, "DK"))
                self.expand3(A_KK, BC, D_KK, (eps1, eps3), n + 1, (*path, (n, "KKDK")))
                # Eq. (71c): S[(A_KD)^eps1 B_DK, C_KK, D_KK](eps2, eps3)
                self.expand3(AB, C_KK, D_KK, (eps2, eps3), n + 1, (*path, (n, "KDKK")))
            A, B, C, D = A_KK, B_KK, C_KK, D_KK


def on_axes(axis: Axis, contribution: Contribution) -> tuple[np.ndarray, np.ndarray]:
    """Labels [p, k] on the axes eps1, eps2, ... and weights [p].

    For the contributions of Eq. (71b), eps2 is the sum of the grid points eps[b1] and
    eps[b21] on which eps1 and eps2-eps1 were binned, split over the grid like any other
    energy. The paper does not specify this step. It is exact for unbinned poles.
    """
    labels, weights = dict(contribution.labels), contribution.weights
    if DIFFERENCE in labels:
        difference = labels.pop(DIFFERENCE)
        new, share = axis.split(axis.value(labels["eps1"]) + axis.value(difference))
        pole, side = np.nonzero(share)
        labels = {name: values[pole] for name, values in labels.items()} | {"eps2": new[pole, side]}
        weights = weights[pole] * share[pole, side]
    return np.column_stack([labels[name] for name in sorted(labels)]), weights


def merge(axis: Axis, contributions: Sequence[Contribution]) -> tuple[np.ndarray, np.ndarray]:
    parts = [on_axes(axis, contribution) for contribution in contributions]
    return np.concatenate([labels for labels, _ in parts]), np.concatenate([weights for _, weights in parts])


def binned_psf(structure: ShellStructure, operators: Sequence[str], grid: LogGrid) -> Histogram:
    return histogram(grid, *merge(grid, Expansion(structure, grid).psf(operators)))


def binned_psf_by_sector(structure: ShellStructure, operators: Sequence[str], grid: LogGrid) -> dict[tuple[int, str], Histogram]:
    """Contribution of each outermost (shell, sector), including its refinement in later shells."""
    groups: dict[tuple[int, str], list[Contribution]] = {}
    for contribution in Expansion(structure, grid).psf(operators):
        groups.setdefault(contribution.path[0], []).append(contribution)
    return {key: histogram(grid, *merge(grid, group)) for key, group in groups.items()}


def exact_psf(structure: ShellStructure, operators: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Pole energies [p, k] and weights [p] of the expansion, without binning."""
    axis = ExactPoles()
    return merge(axis, Expansion(structure, axis).psf(operators))
