"""Exact Lehmann sum over the eigenstates of a dense Hamiltonian."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from .binning import Histogram, LogGrid, bin_poles


def thermal_weights(energies: np.ndarray, beta: float) -> np.ndarray:
    weights = np.exp(-beta * (energies - np.min(energies)))
    return weights / weights.sum()


def poles(energies: np.ndarray, beta: float, operators: Sequence[np.ndarray]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Pole energies [p, k] and weights [p], one batch per initial state.

    operators: matrices in the eigenbasis. Follows every chain of nonzero matrix elements
    1 -> 2 -> ... -> l -> 1; nothing is dropped except exact zeros.
    """
    rho = thermal_weights(energies, beta)
    for first in range(len(energies)):
        states = np.array([first])
        weights = np.array([rho[first]], dtype=complex)
        positions = np.empty((1, 0))
        for matrix in operators[:-1]:
            step = matrix[states]
            path, following = np.nonzero(step)
            weights = weights[path] * step[path, following]
            positions = np.column_stack((positions[path], energies[following] - energies[first]))
            states = following
        weights = weights * operators[-1][states, first]
        yield positions[weights != 0], weights[weights != 0]


def binned_lehmann(energies: np.ndarray, beta: float, operators: Sequence[np.ndarray], grid: LogGrid) -> Histogram:
    values, clamped = 0.0, 0.0
    for batch in poles(energies, beta, operators):
        part = bin_poles(grid, *batch)
        values, clamped = values + part.values, clamped + part.clamped
    return Histogram(values, clamped)
