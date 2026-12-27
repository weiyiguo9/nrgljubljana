"""Full density matrix in the Anders-Schiller basis, Sec. IV D of the paper."""

from __future__ import annotations

import numpy as np

from .shells import ShellStructure


def discarded_weights(structure: ShellStructure) -> list[np.ndarray]:
    """exp(-beta E) / Z for the discarded states of each shell, for one environment state."""
    discarded = [shell.energies[~shell.kept] for shell in structure.shells]
    ground = min(np.min(energies) for energies in discarded if len(energies))
    boltzmann = [np.exp(-structure.beta * (energies - ground)) for energies in discarded]
    Z = sum(structure.environment(n) * weights.sum() for n, weights in enumerate(boltzmann))
    return [weights / Z for weights in boltzmann]


def reduced_density_matrices(structure: ShellStructure) -> list[np.ndarray]:
    """Reduced density matrix of every shell in its eigenbasis, all sites after it traced out.

    DD is diagonal, w_s d^(N-n). KK comes from shell n+1 by tracing out its site; it is in
    general not diagonal. KD and DK vanish.
    """
    weights = discarded_weights(structure)
    result: list[np.ndarray] = []
    for n in range(structure.last, -1, -1):
        shell = structure.shells[n]
        rho = np.zeros((len(shell.energies),) * 2, dtype=complex)
        D, K = shell.states("D"), shell.states("K")
        rho[D, D] = weights[n] * structure.environment(n)
        if n < structure.last:
            isometry = structure.shells[n + 1].isometry
            rho[np.ix_(K, K)] = np.einsum("ias,st,jat->ij", isometry, result[-1], isometry.conj(), optimize=True)
        result.append(rho)
    return result[::-1]


def embeddings(structure: ShellStructure) -> list[np.ndarray]:
    """States of every shell as columns in the product space of the seed and the sites so far."""
    result = []
    kept = np.eye(structure.shells[0].isometry.shape[0])
    for shell in structure.shells:
        states = np.einsum("pi,ias->pas", kept, shell.isometry, optimize=True).reshape(-1, len(shell.energies))
        result.append(states)
        kept = states[:, shell.kept]
    return result


def full_density_matrix(structure: ShellStructure) -> np.ndarray:
    """Density matrix in the full Hilbert space: sum over n of rho^n_DD x 1_environment."""
    result = 0.0
    for n, (states, weights) in enumerate(zip(embeddings(structure), discarded_weights(structure))):
        discarded = states[:, ~structure.shells[n].kept]
        result = result + np.kron((discarded * weights) @ discarded.conj().T, np.eye(structure.environment(n)))
    return result


def reduced_from_full(structure: ShellStructure, rho: np.ndarray) -> list[np.ndarray]:
    """Project the full density matrix on each sector of each shell and trace out the later sites."""
    result = []
    for n, states in enumerate(embeddings(structure)):
        inside, outside = len(states), structure.environment(n)
        traced = np.einsum("peqe->pq", rho.reshape(inside, outside, inside, outside))
        result.append(states.conj().T @ traced @ states)
    return result
