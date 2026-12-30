"""Self-tests of the dense multipoint NRG reference, test/scientific/mpnrg_oracle.

Run all of them, or one class:

    python3 -B test/scientific/check_mpnrg_oracle.py [Foundations|Untruncated|Truncated|DecoupledTail|Reference]

Truncated and DecoupledTail are the tests of the refinement in later shells. Neither the
comparison of an untruncated chain with ED nor the total weights would notice a wrong
energy or slice axis there: the former has no refined sector, the latter no energies.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import ed_siam
from mpnrg_oracle import lehmann
from mpnrg_oracle.binning import ExactPoles, LogGrid, bin_poles, histogram, split_poles
from mpnrg_oracle.density import discarded_weights, embeddings, full_density_matrix, reduced_density_matrices, reduced_from_full
from mpnrg_oracle.expansion import Expansion, binned_psf, exact_psf
from mpnrg_oracle.fullspace import FullSpace
from mpnrg_oracle.reference import read_reference, write_reference
from mpnrg_oracle.siam import SITE, SPINS, Siam, anticommutator, dense_chain, diagonalize, impurity_operators, iterative_diagonalization

REAL = Siam(epsilon_d=-0.3, U=0.8, V=0.25, zeta=(0.05, -0.02, 0.01), t=(0.35, 0.15), T=0.2, B=0.07)
COMPLEX = replace(REAL, V=0.25 * np.exp(0.7j), t=(0.35 * np.exp(-0.4j), 0.15j), b=0.06 * np.exp(1.1j))
SPIN_SYMMETRIC = replace(REAL, B=0.0)
MODELS = {"real": REAL, "complex": COMPLEX, "spin-symmetric": SPIN_SYMMETRIC}

GRID = LogGrid(n_dec=4, eps_min=2.5e-3, eps_max=5.0, zero_tol=1e-10)

PAIR, PAIR_DAG = "{q_up,d_dn}", "{qdag_up,ddag_dn}"
FLIP, FLIP_DAG = "{q_up,ddag_dn}", "{qdag_up,d_dn}"
TWO = [("d_up", "ddag_up"), ("ddag_up", "d_up"), ("q_up", "ddag_up"), ("q_dn", "qdag_dn"), ("n_up", "n_dn"),
       (PAIR, PAIR_DAG), (FLIP, FLIP_DAG), ("{q_up,ddag_up}", "n_up")]
THREE = [("d_up", "ddag_up", "n_dn"), ("n_dn", "q_up", "ddag_up"), ("d_up", FLIP_DAG, "ddag_dn"), (PAIR, "ddag_dn", "ddag_up")]
FOUR = [("d_up", "ddag_up", "d_dn", "ddag_dn"), ("ddag_up", "ddag_dn", "d_dn", "d_up"), ("q_up", "ddag_dn", "d_dn", "qdag_up")]


def shorten(model: Siam, sites: int) -> Siam:
    return replace(model, zeta=model.zeta[:sites], t=model.t[:sites - 1])


def exact_diagonalization(model: Siam):
    """Energies and a function giving seed operators in the eigenbasis of the dense Hamiltonian."""
    energies, vectors = diagonalize(dense_chain(model))
    structure = iterative_diagonalization(model, None)

    def rotated(name: str) -> np.ndarray:
        return vectors.conj().T @ structure.in_product_basis(name) @ vectors

    return energies, rotated


def largest(values) -> float:
    return float(np.max(np.abs(values), initial=0.0))


class Foundations(unittest.TestCase):
    def test_operators(self):
        """(d) Canonical anticommutators, q = U n d, and the contacts in closed form."""
        U = 0.8
        ops = {name: op.matrix for name, op in impurity_operators(U).items()}
        one = np.eye(4)
        for a in SPINS:
            other = SPINS[1 - SPINS.index(a)]
            np.testing.assert_allclose(ops[f"q_{a}"], U * ops[f"n_{other}"] @ ops[f"d_{a}"], atol=1e-15)
            np.testing.assert_allclose(ops[f"qdag_{a}"], ops[f"q_{a}"].conj().T, atol=0)
            for b in SPINS:
                same = a == b
                np.testing.assert_allclose(anticommutator(ops[f"d_{a}"], ops[f"ddag_{b}"]), one * same, atol=1e-15)
                np.testing.assert_allclose(anticommutator(ops[f"d_{a}"], ops[f"d_{b}"]), 0, atol=1e-15)
                density = U * ops[f"n_{other}"] if same else -U * ops[f"ddag_{b}"] @ ops[f"d_{a}"]
                pair = 0 * one if same else U * ops[f"d_{b}"] @ ops[f"d_{a}"]
                np.testing.assert_allclose(ops[f"{{q_{a},ddag_{b}}}"], density, atol=1e-15)
                np.testing.assert_allclose(ops[f"{{q_{a},d_{b}}}"], pair, atol=1e-15)
                np.testing.assert_allclose(ops[f"{{qdag_{a},d_{b}}}"], density.conj().T, atol=1e-15)
                np.testing.assert_allclose(ops[f"{{qdag_{a},ddag_{b}}}"], pair.conj().T, atol=1e-15)

    def test_operators_on_the_chain(self):
        """Anticommutators survive the change to the eigenbasis of an untruncated chain."""
        for left in (True, False):
            structure = iterative_diagonalization(shorten(COMPLEX, 2), None, new_site_left=left)
            matrices = {}
            for name in ("d_up", "d_dn", "ddag_up"):
                matrix = structure.operators[name].matrix
                for n in range(len(structure.shells)):
                    matrix = structure.propagate(matrix, True, n)
                matrices[name] = matrix
            np.testing.assert_allclose(anticommutator(matrices["d_up"], matrices["ddag_up"]), np.eye(64), atol=1e-13)
            np.testing.assert_allclose(anticommutator(matrices["d_up"], matrices["d_dn"]), 0, atol=1e-13)

    def test_grid(self):
        """The vectorized splitting against a literal transcription of the specification."""
        def literal(grid: LogGrid, E: float) -> dict[int, float]:
            eps = [0.0] + [grid.eps_min * 10 ** ((m - 1) / grid.n_dec) for m in range(1, grid.M + 1)]
            sign = -1 if E < 0 else 1
            if abs(E) <= grid.zero_tol:
                return {0: 1.0}
            if abs(E) < grid.eps_min:
                return {sign: 1.0}
            if abs(E) >= eps[grid.M]:
                return {sign * grid.M: 1.0}
            m = max(k for k in range(1, grid.M) if eps[k] <= abs(E))
            share = (math.log(eps[m + 1]) - math.log(abs(E))) / (math.log(eps[m + 1]) - math.log(eps[m]))
            return {sign * m: share, sign * (m + 1): 1 - share}

        rng = np.random.default_rng(1)
        for grid in (GRID, LogGrid(7, 1e-3, 1.0, 0.0), LogGrid(3, 0.5, 0.5, 0.1)):
            self.assertGreaterEqual(grid.positive[-1], grid.eps_max)
            self.assertTrue(grid.M == 1 or grid.positive[-2] < grid.eps_max)
            special = [0.0, grid.zero_tol, grid.eps_min, *grid.positive, 0.5 * grid.eps_min, 3 * grid.eps_max]
            energies = np.concatenate((special, np.negative(special), rng.choice([-1, 1], 300) * 10 ** rng.uniform(-5, 1.5, 300)))
            for E in energies:
                result = bin_poles(grid, np.array([[E]]), np.array([2.0]))
                expected = np.zeros(2 * grid.M + 1)
                for b, share in literal(grid, E).items():
                    expected[b + grid.M] += 2 * share
                np.testing.assert_allclose(result.values, expected, atol=1e-13)
                self.assertEqual(result.clamped[0], 2.0 if abs(E) >= grid.positive[-1] and abs(E) > grid.zero_tol else 0.0)
            for point, b in zip(grid.points, range(-grid.M, grid.M + 1)):
                if abs(point) > grid.zero_tol or point == 0:
                    self.assertEqual(bin_poles(grid, np.array([[point]]), np.array([1.0])).values[b + grid.M], 1.0)

    def test_generator(self):
        """Each shell diagonalizes the chain up to its site; the discarded states are complete."""
        for name, model in MODELS.items():
            for left in (True, False):
                structure = iterative_diagonalization(model, 10, new_site_left=left)
                complete = 0
                for n, (shell, states) in enumerate(zip(structure.shells, embeddings(structure))):
                    H = dense_chain(model, n, new_site_left=left)
                    np.testing.assert_allclose(states.conj().T @ H @ states, np.diag(shell.energies), atol=1e-12)
                    discarded = states[:, ~shell.kept]
                    complete = complete + np.kron(discarded @ discarded.conj().T, np.eye(structure.environment(n)))
                    if shell.kept.any() and not shell.kept.all():
                        gap = shell.energies[~shell.kept].min() - shell.energies[shell.kept].max()
                        self.assertGreater(gap, 1e-8, f"{name}: multiplet cut in shell {n}")
                np.testing.assert_allclose(complete, np.eye(256), atol=1e-12)
                self.assertGreater(sum(s.kept.any() and not s.kept.all() for s in structure.shells), 1)

    def test_density_matrix(self):
        """(c) Unit trace, weight of every shell, and recursion against the full-space partial trace."""
        for name, model in MODELS.items():
            structure = iterative_diagonalization(replace(model, zeta=(*model.zeta, 0.0), t=(*model.t, 0.07)), 10)
            recursive, full = reduced_density_matrices(structure), full_density_matrix(structure)
            self.assertAlmostEqual(np.trace(full).real, 1.0, delta=1e-13)
            difference = max(largest(a - b) for a, b in zip(recursive, reduced_from_full(structure, full)))
            self.assertLess(difference, 1e-14)
            weights = [structure.environment(n) * w.sum() for n, w in enumerate(discarded_weights(structure))]
            self.assertAlmostEqual(sum(weights), 1.0, delta=1e-13)
            offdiagonal = 0.0
            for n, (shell, rho) in enumerate(zip(structure.shells, recursive)):
                D, K = shell.states("D"), shell.states("K")
                self.assertAlmostEqual(np.trace(rho[np.ix_(D, D)]).real, weights[n], delta=1e-13)
                self.assertAlmostEqual(np.trace(rho[np.ix_(K, K)]).real, sum(weights[n + 1:]), delta=1e-13)
                self.assertEqual(largest(rho[np.ix_(K, D)]), 0.0)
                offdiagonal = max(offdiagonal, largest(rho - np.diag(rho.diagonal())))
            self.assertGreater(offdiagonal, 1e-6)  # otherwise the choice between the forms of a trace is untested
            print(f"(c) {name}: shell weights {np.array2string(np.array(weights), precision=4)}, recursion - full space "
                  f"{difference:.1e}, largest off-diagonal element of rho_KK {offdiagonal:.1e}")

    def test_against_ed_siam(self):
        """Hamiltonian, thermal averages and Green's function against the existing ED."""
        model = REAL
        solution = ed_siam.solve(ed_siam.AndersonModel(model.epsilon_d, model.U, model.V, model.zeta, model.t, model.B))
        energies, rotated = exact_diagonalization(model)
        np.testing.assert_allclose(energies, np.sort(np.concatenate(list(solution.sector_energies.values()))), atol=1e-12)
        z = 1j * np.pi * model.T * np.array([1, 3, 11])
        G = 0
        for spins in SPINS:
            for operators, sign in (((f"d_{spins}", f"ddag_{spins}"), 1), ((f"ddag_{spins}", f"d_{spins}"), -1)):
                for positions, weights in lehmann.poles(energies, 1 / model.T, [rotated(name) for name in operators]):
                    G = G + (weights[:, None] / (z - sign * positions)).sum(axis=0)
        np.testing.assert_allclose(G, solution.greens(model.T, z).sum(axis=0), atol=1e-10)


class Untruncated(unittest.TestCase):
    def test_equals_ed(self):
        """(a) Without truncation the last shell alone gives the exact Lehmann sum."""
        for name, model in (("real", REAL), ("complex", COMPLEX)):
            for tuples, sites in ((TWO, 3), (THREE, 3), (FOUR, 2)):
                chain = shorten(model, sites)
                structure = iterative_diagonalization(chain, None)
                energies, rotated = exact_diagonalization(chain)
                worst, scale = 0.0, 0.0
                for operators in tuples:
                    exact = lehmann.binned_lehmann(energies, structure.beta, [rotated(op) for op in operators], GRID)
                    result = binned_psf(structure, operators, GRID)
                    worst = max(worst, largest(result.values - exact.values), largest(result.clamped - exact.clamped))
                    scale = max(scale, largest(exact.values))
                print(f"(a) {name}, {len(tuples[0])}p, {len(energies)} states: max |oracle - ED| = {worst:.1e}, "
                      f"largest bin {scale:.2e}")
                self.assertLess(worst, 1e-10)


class Truncated(unittest.TestCase):
    KEEP = (None, 7, 7)

    def test_total_weight(self):
        """(b) The sum over all bins is the static average with the same density matrix."""
        for name, model in MODELS.items():
            structure = iterative_diagonalization(model, 10)
            rho = full_density_matrix(structure)
            for tuples in (TWO, THREE, FOUR):
                worst, smallest = 0.0, np.inf
                for operators in tuples:
                    static = rho
                    for op in operators:
                        static = static @ structure.in_product_basis(op)
                    static = np.trace(static)
                    worst = max(worst, abs(binned_psf(structure, operators, GRID).values.sum() - static))
                    smallest = min(smallest, abs(static))
                print(f"(b) {name}, {len(tuples[0])}p: max |sum of bins - Tr[rho O1...]| = {worst:.1e}, smallest |Tr| {smallest:.1e}")
                self.assertLess(worst, 1e-12)
                self.assertGreater(smallest, 1e-6)

    def test_sectors_in_full_space(self):
        """Energies of all sectors, refined ones included: characteristic function against projectors."""
        rng = np.random.default_rng(7)
        for name, model, ranks in (("real", REAL, (TWO, THREE)), ("complex", COMPLEX, (TWO, THREE, FOUR[2:]))):
            structure = iterative_diagonalization(model, self.KEEP)
            full, axis = FullSpace(structure), ExactPoles()
            for tuples in ranks:
                worst, seen, present = 0.0, set(), set()
                for operators in tuples:
                    t = rng.uniform(-3, 3, len(operators) - 1)
                    found: dict[tuple[int, str], complex] = {}
                    for part in Expansion(structure, axis).psf(operators):
                        labels = dict(part.labels)
                        if "eps2-eps1" in labels:
                            labels["eps2"] = labels["eps1"] + labels.pop("eps2-eps1")
                        phase = sum(t[j] * labels[f"eps{j + 1}"] for j in range(len(t)))
                        found[part.path[0]] = found.get(part.path[0], 0) + np.sum(part.weights * np.exp(1j * phase))
                    expected = full.sectors(operators, t)
                    self.assertEqual(set(found), set(expected))
                    worst = max(worst, max(abs(found[key] - expected[key]) for key in expected))
                    seen |= {key[1] for key, value in expected.items() if abs(value) > 1e-6}
                    present |= {key[1] for key in expected}
                self.assertEqual(seen, present)  # every sector contributes to some PSF
                self.assertEqual(len(seen), 2 ** len(tuples[0]) - 1)
                print(f"    {name}, {len(tuples[0])}p: {len(seen)} sectors, max |oracle - full space| = {worst:.1e}")
                self.assertLess(worst, 1e-12)

    def test_binning_inside_the_recursion(self):
        """Slicing on the grid equals binning the unbinned poles of the same contribution."""
        structure = iterative_diagonalization(COMPLEX, self.KEEP)
        worst = 0.0
        for operators in (TWO[2], THREE[1], FOUR[0], FOUR[2]):
            binned, unbinned = Expansion(structure, GRID).psf(operators), Expansion(structure, ExactPoles()).psf(operators)
            self.assertEqual([part.path for part in binned], [part.path for part in unbinned])
            for a, b in zip(binned, unbinned):
                axes = sorted(a.labels)
                self.assertEqual(axes, sorted(b.labels))
                left = histogram(GRID, np.column_stack([a.labels[x] for x in axes]), a.weights)
                right = histogram(GRID, *split_poles(GRID, np.column_stack([b.labels[x] for x in axes]), b.weights))
                worst = max(worst, largest(left.values - right.values), largest(left.clamped - right.clamped))
        print(f"    slicing - binning of poles: {worst:.1e}")
        self.assertLess(worst, 1e-13)

    def test_operator_order_of_the_sites(self):
        """The result does not depend on the sign convention for the added sites."""
        for operators in (TWO[2], THREE[1], FOUR[2]):
            a, b = (binned_psf(iterative_diagonalization(COMPLEX, self.KEEP, new_site_left=left), operators, GRID)
                    for left in (True, False))
            np.testing.assert_allclose(a.values, b.values, atol=1e-12)

    def test_distance_to_ed(self):
        """(e) Report only: size of the NRG approximation."""
        energies, rotated = exact_diagonalization(REAL)
        for operators in (TWO[0], TWO[3], THREE[0], FOUR[0]):
            exact = lehmann.binned_lehmann(energies, 1 / REAL.T, [rotated(op) for op in operators], GRID).values
            line = []
            for keep in (10, 20, 40) if len(operators) < 4 else (10, 20):
                result = binned_psf(iterative_diagonalization(REAL, keep), operators, GRID).values
                cumulative = result - exact
                for axis in range(exact.ndim):
                    cumulative = np.cumsum(cumulative, axis=axis)
                line.append(f"keep {keep}: {np.abs(result - exact).sum() / np.abs(exact).sum():.3f} / "
                            f"{largest(cumulative) / np.abs(exact).sum():.3f}")
            print(f"(e) {','.join(operators)}: sum|S-ED|/sum|ED| / max|cumulative| -- {'; '.join(line)}")


class DecoupledTail(unittest.TestCase):
    def test_equals_ed_with_truncation(self):
        """Sites added after the truncation starts are decoupled, so the NRG approximation is exact.

        All sectors and refinements contribute, and yet the sum must be the exact Lehmann sum.
        """
        for name, model in (("real", REAL), ("complex", COMPLEX)):
            chain = replace(model, zeta=(model.zeta[0], 0.0, 0.0), t=(0.0, 0.0))
            energies, rotated = exact_diagonalization(shorten(model, 1))
            structure = iterative_diagonalization(chain, (None, 6, 9))
            for tuples in (TWO, THREE, FOUR):
                worst = 0.0
                for operators in tuples:
                    exact = lehmann.binned_lehmann(energies, structure.beta, [rotated(op) for op in operators], GRID)
                    result = bin_poles(GRID, *exact_psf(structure, operators))
                    worst = max(worst, largest(result.values - exact.values))
                    if len(operators) < 4:
                        worst = max(worst, largest(binned_psf(structure, operators, GRID).values - exact.values))
                print(f"    decoupled tail, {name}, {len(tuples[0])}p: max |oracle - ED| = {worst:.1e}")
                self.assertLess(worst, 1e-10)


class Reference(unittest.TestCase):
    def test_round_trip(self):
        """A reference file holds all that is needed to recompute its PSFs."""
        structure = iterative_diagonalization(COMPLEX, 10)
        tuples = [TWO[2], THREE[1], FOUR[0]]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.npz"
            write_reference(path, structure, GRID, tuples, sectors=True)
            loaded, grid, psf = read_reference(path)
            self.assertEqual(grid, GRID)
            for p, operators in enumerate(tuples):
                # Not bitwise: the arrays read from the file can be laid out differently in memory, and the rounding of some BLAS
                # libraries depends on it (2e-18 with OpenBLAS on x86-64).
                np.testing.assert_allclose(binned_psf(loaded, operators, grid).values, psf[operators], rtol=0, atol=1e-14)
                with np.load(path) as data:
                    parts = [data[key] for key in data.files if key.startswith(f"sector{p}/")]
                np.testing.assert_allclose(sum(parts), psf[operators], atol=1e-14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
