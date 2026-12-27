"""Second evaluation of the shell-diagonal expansion, for testing expansion.py.

Works in the full Hilbert space with the projectors P^n_X. There are no shell matrices,
slices or propagation between shells; in place of the PSF it computes its characteristic
function

    F(t1, t2, ...) = integral S(eps) exp(i sum_j t_j eps_j).

With G^n_X(t) = P^n_X exp(i t H^n), O^eps turns into G(-t) O G(t) and O^(-eps) into
G(t) O G(-t). Each sector is then an ordinary trace of a matrix product.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

import numpy as np

from .density import embeddings, full_density_matrix
from .shells import ShellStructure


class FullSpace:
    def __init__(self, structure: ShellStructure) -> None:
        self.structure = structure
        self.states = embeddings(structure)
        self.rho = full_density_matrix(structure)

    def G(self, n: int, sector: str, t: float = 0.0) -> np.ndarray:
        index = self.structure.shells[n].states(sector)
        states = self.states[n][:, index]
        phases = np.exp(1j * t * self.structure.shells[n].energies[index])
        return np.kron((states * phases) @ states.conj().T, np.eye(self.structure.environment(n)))

    def sectors(self, operators: Sequence[str], t: Sequence[float]) -> dict[tuple[int, str], complex]:
        """F(t) of each outermost (shell, sector), including its refinement."""
        matrices = [self.structure.in_product_basis(name) for name in operators]
        return {2: self._two, 3: self._three, 4: self._four}[len(operators)](*matrices, *t, 0)

    def _two(self, A: np.ndarray, B: np.ndarray, t1: float, first: int) -> dict[tuple[int, str], complex]:
        G, rho_A = self.G, self.rho @ A
        return {(n, x + y): np.sum((G(n, x, -t1) @ rho_A) * (G(n, y, t1) @ B).T)
                for n in range(first, self.structure.last + 1) for x, y in product("DK", repeat=2) if x + y != "KK"}

    def _three(self, A, B, C, t1: float, t2: float, first: int) -> dict[tuple[int, str], complex]:
        G, result = self.G, {}
        for n in range(first, self.structure.last + 1):
            for x, y, z in product("DK", repeat=3):
                if x == "D" or x + y + z == "KDD":
                    left = G(n, x, -t1 - t2) @ self.rho @ A @ G(n, y, t1)
                    result[n, x + y + z] = np.sum(left * (B @ G(n, z, t2) @ C).T)
            if n < self.structure.last:
                P = G(n, "K")
                BC = P @ B @ G(n, "D", t2) @ C @ G(n, "K", -t2)
                AB = G(n, "K", -t1) @ A @ G(n, "D", t1) @ B @ P
                result[n, "KKD"] = sum(self._two(P @ A @ P, BC, t1, n + 1).values())
                result[n, "KDK"] = sum(self._two(AB, P @ C @ P, t2, n + 1).values())
        return result

    def _four(self, A, B, C, D, t1: float, t2: float, t3: float, first: int) -> dict[tuple[int, str], complex]:
        G, result = self.G, {}
        for n in range(first, self.structure.last + 1):
            for x, y, z, w in product("DK", repeat=4):
                if x == "D" or x + y + z + w == "KDDD":
                    left = G(n, x, -t1 - t2 - t3) @ self.rho @ A @ G(n, y, t1) @ B
                    result[n, x + y + z + w] = np.sum(left * (G(n, z, t2) @ C @ G(n, w, t3) @ D).T)
            if n < self.structure.last:
                P = G(n, "K")
                A_KK, B_KK, C_KK, D_KK = (P @ op @ P for op in (A, B, C, D))
                AB = G(n, "K", -t1) @ A @ G(n, "D", t1) @ B @ P
                CD = P @ C @ G(n, "D", t3) @ D @ G(n, "K", -t3)
                BC = G(n, "K", -t2) @ B @ G(n, "D", t2) @ C @ P  # t2 is conjugate to eps2 = eps1 + (eps2-eps1)
                BCD = P @ B @ G(n, "D", t2) @ C @ G(n, "D", t3) @ D @ G(n, "K", -t2 - t3)
                ABC = G(n, "K", -t1 - t2) @ A @ G(n, "D", t1) @ B @ G(n, "D", t2) @ C @ P
                result[n, "KKDD"] = sum(self._two(A_KK, BCD, t1, n + 1).values())
                result[n, "KDKD"] = sum(self._two(AB, CD, t2, n + 1).values())
                result[n, "KDDK"] = sum(self._two(ABC, D_KK, t3, n + 1).values())
                result[n, "KKKD"] = sum(self._three(A_KK, B_KK, CD, t1, t2, n + 1).values())
                result[n, "KKDK"] = sum(self._three(A_KK, BC, D_KK, t1 + t2, t3, n + 1).values())
                result[n, "KDKK"] = sum(self._three(AB, C_KK, D_KK, t2, t3, n + 1).values())
        return result
