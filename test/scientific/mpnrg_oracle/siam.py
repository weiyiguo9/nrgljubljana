"""Anderson impurity on a short Wilson chain: iterative diagonalization and dense Hamiltonian.

    H = epsilon_d n_d + U n_up n_down + B/2 (n_up - n_down) + (b d_up^dagger d_down + h.c.)
      + sum_j zeta_j (n_j - 1) + sum_s (V d_s^dagger f_0s + h.c.)
      + sum_j,s (t_j f_js^dagger f_(j+1)s + h.c.)

b, V and t_j may be complex. The seed is the impurity; shell n >= 1 adds the site f_(n-1).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .shells import SeedOperator, Shell, ShellStructure


@dataclass(frozen=True)
class Siam:
    epsilon_d: float
    U: float
    V: complex
    zeta: tuple[float, ...]
    t: tuple[complex, ...]
    T: float
    B: float = 0.0
    b: complex = 0.0

    def __post_init__(self) -> None:
        if len(self.zeta) != len(self.t) + 1:
            raise ValueError("need one more zeta than t")
        if not self.T > 0:
            raise ValueError("T must be positive")


SPINS = ("up", "dn")

# One site, basis (n_up, n_dn) = 00, 01, 10, 11, with |11> = c_up^dagger c_dn^dagger |0>.
_LOWER = np.array([[0.0, 1.0], [0.0, 0.0]])
_Z = np.diag([1.0, -1.0])
SITE = (np.kron(_LOWER, np.eye(2)), np.kron(_Z, _LOWER))
SITE_PARITY = np.kron(_Z, _Z).diagonal()


def anticommutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b + b @ a


def impurity_operators(U: float) -> dict[str, SeedOperator]:
    """d, n, q = [d, H_int] = U n_(other spin) d, their adjoints, and the contacts {q, d}.

    H_int = U n_up n_dn. A contact is named "{q_up,ddag_dn}"; all sixteen combinations of
    q or qdag with d or ddag are present, including those that vanish.
    """
    result: dict[str, SeedOperator] = {}
    number = [c.T @ c for c in SITE]
    interaction = U * number[0] @ number[1]
    for spin, d in zip(SPINS, SITE):
        q = d @ interaction - interaction @ d
        result[f"d_{spin}"] = SeedOperator(d, True)
        result[f"ddag_{spin}"] = SeedOperator(d.conj().T, True)
        result[f"n_{spin}"] = SeedOperator(d.conj().T @ d, False)
        result[f"q_{spin}"] = SeedOperator(q, True)
        result[f"qdag_{spin}"] = SeedOperator(q.conj().T, True)
    for a in [f"{kind}_{spin}" for kind in ("q", "qdag") for spin in SPINS]:
        for b in [f"{kind}_{spin}" for kind in ("d", "ddag") for spin in SPINS]:
            result[f"{{{a},{b}}}"] = SeedOperator(anticommutator(result[a].matrix, result[b].matrix), False)
    return result


def _impurity_hamiltonian(model: Siam) -> np.ndarray:
    up, dn = (c.conj().T @ c for c in SITE)
    flip = model.b * SITE[0].conj().T @ SITE[1]
    return (model.epsilon_d * (up + dn) + model.U * up @ dn + model.B / 2 * (up - dn) + flip + flip.conj().T)


def _site_hamiltonian(zeta: float) -> np.ndarray:
    return zeta * (sum(c.conj().T @ c for c in SITE) - np.eye(4))


def diagonalize(H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues in ascending order, and eigenvectors that do not mix disconnected blocks of H.

    Keeping degenerate states of different blocks apart keeps the exact zeros in the
    operator matrices, which makes the Lehmann sums affordable. Nothing else relies on it.
    """
    linked = np.abs(H) > 1e-13 * max(1.0, np.max(np.abs(H)))
    energies, vectors = np.empty(len(H)), np.zeros_like(H)
    todo = np.ones(len(H), dtype=bool)
    while todo.any():
        block = np.zeros(len(H), dtype=bool)
        block[np.argmax(todo)] = True
        while (grown := block | linked[block].any(axis=0)).sum() > block.sum():
            block = grown
        index = np.flatnonzero(block)
        energies[index], vectors[np.ix_(index, index)] = np.linalg.eigh(H[np.ix_(index, index)])
        todo &= ~block
    order = np.argsort(energies, kind="stable")
    return energies[order], vectors[:, order]


def _kept_mask(energies: np.ndarray, keep: int | None, multiplet_tol: float) -> np.ndarray:
    """Lowest `keep` states, and further ones until the next gap larger than multiplet_tol."""
    count = len(energies) if keep is None else min(keep, len(energies))
    while 0 < count < len(energies) and energies[count] - energies[count - 1] <= multiplet_tol:
        count += 1
    return np.arange(len(energies)) < count


def iterative_diagonalization(model: Siam, keep: int | None | Sequence[int | None], *, new_site_left: bool = True,
                              multiplet_tol: float = 1e-8) -> ShellStructure:
    """Shell structure with at most `keep` states per shell, plus the rest of the last multiplet.

    keep: one number, or one per shell before the last; None keeps all states.
    new_site_left: order of the creation operators, see Shell.site_sign. The PSFs do not depend on it.
    """
    count = len(model.zeta) + 1
    limits = [keep] * (count - 1) if keep is None or isinstance(keep, int) else list(keep)
    if len(limits) != count - 1:
        raise ValueError(f"need {count - 1} values of keep")
    dtype = complex if any(np.imag(x) != 0 for x in (model.V, model.b, *model.t)) else float
    couplings = np.array((model.V, *model.t), dtype=dtype)
    shells: list[Shell] = []
    H = _impurity_hamiltonian(model).astype(dtype)
    shape = (4, 1, 4)
    sign = np.ones(1)
    # Operators of the outermost site and the parity of all sites, in the basis of H.
    edge = [c.astype(dtype) for c in SITE]
    parity = np.diag(SITE_PARITY).astype(dtype)
    for n in range(count):
        energies, vectors = diagonalize(H)
        kept = _kept_mask(energies, limits[n], multiplet_tol) if n < count - 1 else np.zeros(len(energies), dtype=bool)
        shells.append(Shell(energies, kept, vectors.reshape(shape), sign))
        if n == count - 1:
            break
        basis = vectors[:, kept]
        edge = [basis.conj().T @ c @ basis for c in edge]
        parity = basis.conj().T @ parity @ basis
        one = np.eye(basis.shape[1])
        sign = SITE_PARITY.copy() if new_site_left else np.ones(4)
        old = [np.kron(c, np.diag(sign)) for c in edge]
        new = [np.kron(one if new_site_left else parity, c) for c in SITE]
        hop = couplings[n] * sum(a.conj().T @ c for a, c in zip(old, new))
        H = np.kron(np.diag(energies[kept]), np.eye(4)) + np.kron(one, _site_hamiltonian(model.zeta[n])) + hop + hop.conj().T
        shape = (basis.shape[1], 4, len(H))
        edge, parity = new, np.kron(parity, np.diag(SITE_PARITY))
    return ShellStructure(1.0 / model.T, tuple(shells), impurity_operators(model.U))


def dense_chain(model: Siam, sites: int | None = None, *, new_site_left: bool = True) -> np.ndarray:
    """Hamiltonian of the impurity and the first `sites` bath sites in the product basis.

    The impurity is the slowest index. Built without the iterative diagonalization.
    """
    sites = len(model.zeta) if sites is None else sites
    total = sites + 1

    def product(factors: list[np.ndarray]) -> np.ndarray:
        result = np.eye(1)
        for factor in factors:
            result = np.kron(result, factor)
        return result

    def annihilate(site: int, c: np.ndarray) -> np.ndarray:
        string, one = np.diag(SITE_PARITY), np.eye(4)
        before, after = (one, string) if new_site_left else (string, one)
        return product([before] * site + [c] + [after] * (total - site - 1))

    H = product([_impurity_hamiltonian(model)] + [np.eye(4)] * sites)
    for j in range(sites):
        H = H + product([np.eye(4)] * (j + 1) + [_site_hamiltonian(model.zeta[j])] + [np.eye(4)] * (sites - j - 1))
        for c in SITE:
            hop = (model.V, *model.t)[j] * annihilate(j, c).conj().T @ annihilate(j + 1, c)
            H = H + hop + hop.conj().T
    return H
