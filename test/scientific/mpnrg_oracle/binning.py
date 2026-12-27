"""Frequency axes: the logarithmic grid shared with the C++ code, and unbinned poles.

Both classes provide split(energies) -> (labels, weights), each of shape (len(energies), k):
a delta function at energies[i] is replaced by sum_k weights[i, k] delta(at labels[i, k]).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

M_ROUNDING_TOLERANCE = 1e-12


@dataclass(frozen=True)
class LogGrid:
    """eps[0] = 0, eps[+-m] = +-eps_min * 10^((m-1)/n_dec), m = 1..M, eps[M] >= eps_max.

    M is the smallest such integer, where eps[M] may fall short of eps_max by the relative
    amount M_ROUNDING_TOLERANCE, as in LogGrid of c++/mpnrg/grid.hpp. Without it, rounding
    would decide M whenever eps_max / eps_min is a power of 10^(1/n_dec).

    Labels are the bin indices b = -M..M. In addition, weight clamped from |E| >= eps[M]
    into b = +-M carries the label +-(M+1) until the bins are summed, so that it can be
    reported however deep in the recursion it was sliced.
    """

    n_dec: int
    eps_min: float
    eps_max: float
    zero_tol: float

    def __post_init__(self) -> None:
        if self.n_dec < 1 or not 0 < self.eps_min <= self.eps_max < np.inf or not self.zero_tol >= 0:
            raise ValueError("need n_dec >= 1, 0 < eps_min <= eps_max and zero_tol >= 0")
        points = [self.eps_min]
        while points[-1] < self.eps_max * (1.0 - M_ROUNDING_TOLERANCE):
            points.append(self.eps_min * 10.0 ** (len(points) / self.n_dec))
        object.__setattr__(self, "M", len(points))
        object.__setattr__(self, "positive", np.array(points))

    @property
    def points(self) -> np.ndarray:
        """eps[b] at array index b + M."""
        return np.concatenate((-self.positive[::-1], [0.0], self.positive))

    def split(self, energies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size, sign = np.abs(energies), np.where(energies < 0, -1, 1)
        labels = np.zeros((len(energies), 2), dtype=int)
        weights = np.zeros((len(energies), 2))
        weights[:, 0] = 1.0
        zero = size <= self.zero_tol
        low = ~zero & (size < self.eps_min)
        high = ~zero & (size >= self.positive[-1])
        inside = ~(zero | low | high)
        labels[low, 0] = sign[low]
        labels[high, 0] = sign[high] * (self.M + 1)
        m = np.searchsorted(self.positive, size[inside], side="right")  # eps[m] <= |E| < eps[m+1]
        lower, upper = np.log(self.positive[m - 1]), np.log(self.positive[m])
        fraction = (upper - np.log(size[inside])) / (upper - lower)
        labels[inside] = sign[inside, None] * np.stack((m, m + 1), axis=1)
        weights[inside] = np.stack((fraction, 1.0 - fraction), axis=1)
        return labels, weights

    def value(self, labels: np.ndarray) -> np.ndarray:
        return self.points[np.clip(labels, -self.M, self.M) + self.M]


class ExactPoles:
    """No binning; the label of a pole is its energy."""

    def split(self, energies: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return energies[:, None], np.ones((len(energies), 1))

    def value(self, labels: np.ndarray) -> np.ndarray:
        return labels


Axis = LogGrid | ExactPoles


@dataclass(frozen=True)
class Histogram:
    """values[b1 + M, b2 + M, ...]; clamped[k] is the signed (complex) weight clamped on axis k."""

    values: np.ndarray
    clamped: np.ndarray


def histogram(grid: LogGrid, labels: np.ndarray, weights: np.ndarray) -> Histogram:
    """Sum weights[p] at the bin labels[p, k], k = 0..rank-2."""
    axes = labels.shape[1]
    size = 2 * grid.M + 1
    clipped = np.clip(labels, -grid.M, grid.M) + grid.M
    flat = np.ravel_multi_index(tuple(clipped.T), (size,) * axes)
    values = np.bincount(flat, weights.real, size**axes) + 1j * np.bincount(flat, weights.imag, size**axes)
    clamped = np.array([weights[np.abs(labels[:, k]) > grid.M].sum() for k in range(axes)], dtype=complex)
    return Histogram(values.reshape((size,) * axes), clamped)


def split_poles(grid: LogGrid, energies: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels and weights of poles at energies[p, k], every axis split independently."""
    labels = np.empty((len(weights), 0), dtype=int)
    for k in range(energies.shape[1]):
        new, share = grid.split(energies[:, k])
        labels = np.concatenate([np.column_stack((labels, new[:, side])) for side in (0, 1)])
        weights = np.concatenate([weights * share[:, side] for side in (0, 1)])
        energies = np.concatenate((energies, energies))
        used = weights != 0
        labels, weights, energies = labels[used], weights[used], energies[used]
    return labels, weights


def bin_poles(grid: LogGrid, energies: np.ndarray, weights: np.ndarray) -> Histogram:
    return histogram(grid, *split_poles(grid, energies, weights))
