"""Shell structure of an iterative diagonalization, independent of the model."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SeedOperator:
    """Operator acting on the seed (impurity) only, as a matrix in the seed basis."""

    matrix: np.ndarray
    odd: bool  # changes the fermion parity


@dataclass(frozen=True)
class Shell:
    """Eigenstates s of one shell.

    isometry[i, a, s] = <i, a | s>, where i runs over the kept states of the previous
    shell in their order there (over the seed basis for the first shell, whose added
    "site" has the single state a = 0), and a over the states of the added site.

    site_sign[a] = +-1: a fermion-odd operator O of the earlier sites has the matrix
    elements <i a|O|j b> = O_ij delta_ab site_sign[a]. This is (-1)^(electrons in a) if
    the product states are built with the creation operators of the new site to the left
    of the earlier ones, and 1 if to the right.
    """

    energies: np.ndarray  # absolute, in the same units and with the same zero for all shells
    kept: np.ndarray  # boolean mask over the states
    isometry: np.ndarray
    site_sign: np.ndarray

    def states(self, sector: str) -> np.ndarray:
        return np.flatnonzero(self.kept if sector == "K" else ~self.kept)


@dataclass(frozen=True)
class ShellStructure:
    beta: float
    shells: tuple[Shell, ...]
    operators: dict[str, SeedOperator] = field(default_factory=dict)

    def __post_init__(self) -> None:
        incoming = self.shells[0].isometry.shape[0]
        for n, shell in enumerate(self.shells):
            rows, sites, states = shell.isometry.shape
            if rows != incoming or rows * sites != states:
                raise ValueError(f"shell {n}: isometry shape {shell.isometry.shape}, {incoming} incoming states")
            if shell.energies.shape != (states,) or shell.kept.shape != (states,) or shell.kept.dtype != bool:
                raise ValueError(f"shell {n}: energies or kept mask do not match {states} states")
            if shell.site_sign.shape != (sites,) or np.any(np.abs(shell.site_sign) != 1):
                raise ValueError(f"shell {n}: site_sign must hold {sites} signs")
            matrix = shell.isometry.reshape(states, states)
            if np.max(np.abs(matrix.conj().T @ matrix - np.eye(states))) > 1e-10:
                raise ValueError(f"shell {n}: isometry is not orthonormal")
            incoming = np.count_nonzero(shell.kept)
        if incoming != 0:
            raise ValueError("all states of the last shell must be discarded")
        if self.shells[0].isometry.shape[1] != 1:
            raise ValueError("the first shell adds no site")

    @property
    def last(self) -> int:
        return len(self.shells) - 1

    def environment(self, n: int) -> int:
        """Dimension of the sites added after shell n."""
        return int(np.prod([shell.isometry.shape[1] for shell in self.shells[n + 1:]], dtype=int))

    def propagate(self, matrix: np.ndarray, odd: bool, n: int) -> np.ndarray:
        """Matrix elements between the states of shell n of an operator of the earlier sites.

        matrix[..., i, j] is given in the incoming basis of shell n: the kept states of
        shell n-1, or the seed basis for n = 0.
        """
        isometry = self.shells[n].isometry
        rows, sites, states = isometry.shape
        sign = self.shells[n].site_sign if odd else np.ones(sites)
        right = (matrix @ isometry.reshape(rows, sites * states)).reshape(*matrix.shape[:-2], rows, sites, states)
        right = (right * sign[:, None]).reshape(*matrix.shape[:-2], rows * sites, states)
        return isometry.reshape(rows * sites, states).conj().T @ right

    def in_product_basis(self, name: str) -> np.ndarray:
        """Seed operator as a matrix in the product space of the seed and all added sites."""
        op = self.operators[name]
        result = op.matrix
        for shell in self.shells[1:]:
            result = np.kron(result, np.diag(shell.site_sign if op.odd else np.ones_like(shell.site_sign)))
        return result
