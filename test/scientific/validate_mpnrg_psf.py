#!/usr/bin/env python3
"""Partial spectral functions of one and two operators (nrg with mpnrg=psf) on chains solved by nrg.

    validate_mpnrg_psf.py --nrg NRG --nrginit NRGINIT --work-root DIR [CASE ...]

For each case: mpnrg=snapshot run, which also calculates FDM spectra and averages and writes the shells to raw.h5, then
mpnrg=psf runs with the default grid, with the grid of the FDM spectra, and with exact poles.

1. All bins against the dense expansion in mpnrg_oracle. The oracle receives the eigenvectors, energies and numbers of kept
   states from raw.h5 and U from the parameters. It calculates its own density matrix, operators q and contacts, and
   fermionic signs. raw.h5 does not pass through the code for snapshots, so this also tests the snapshot.
2. FDM greater and lesser spectra of A_d and of n_d, bin by bin, Matsubara functions, and fdmexpv averages.
3. Metadata of psf.h5, and the relations between the functions.

Limit of the complex case: the eigenvectors and operators are complex, but the density matrices of the truncated shells are
real, because the phase of the hybridization of a single channel can be removed and LAPACK fixes the phases of the vectors.
test/unit/mpnrg/mpnrg_two_point.cpp uses vectors with random phases and thus complex density matrices.

Cases with qs=True: the functions are calculated with symtype=QS and compared with the oracle and the FDM spectra of the QSZ calculation of the
same model. The states are selected by their energy (keepenergy), so that both keep the same ones.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path
import shutil
import subprocess

import numpy as np

import h5text
from mpnrg_oracle.binning import LogGrid, bin_poles
from mpnrg_oracle.expansion import binned_psf
from mpnrg_oracle.density import discarded_weights, reduced_density_matrices
from mpnrg_oracle.shells import SeedOperator, Shell, ShellStructure

BINS, EMIN = 10, 1e-5  # common grid of the FDM spectra and of the PSFs
SPINS = ("up", "down")
# The hybridization has a complex phase, so that the eigenvectors are complex.
COMPLEX_MODEL = """def1ch[1];
Hc = gammaPolCh[1] Sum[(1 + I)/Sqrt[2] nc[f[CR, 0, s], d[AN, s]] + (1 - I)/Sqrt[2] nc[d[CR, s], f[AN, 0, s]], {s, {DO, UP}}];
H = eps number[d[]] + U hubbard[d[]] + B spinz[d[]] + Hc;
"""


@dataclass
class Case:
    param: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    complex: bool = False
    truncated: bool = True
    qs: bool = False


# Without magnetic field. The number of kept states is not limited by keep.
QS_PARAM = dict(variant="EPS", keep=1000)
QS_EXTRA = dict(B=0)


PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, Nmax=7, Lambda=3, z=0.8, band="flat", discretization="Z", tri="old",
             keepenergy=-1, keep=30, T=0.05, ops="n_d n_d_ud n_d_up n_d_down A_d")
EXTRA = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)
CASES = {
    "real": Case(),
    "complex": Case(dict(model="phase.m", variant="", options="COMPLEX"), complex=True),
    "low_temperature": Case(dict(Nmax=17, T=5e-4, keep=26), dict(eps=-0.35, U=0.8, B=0.002)),
    "high_temperature": Case(dict(Nmax=5, T=2.0)),
    "untruncated": Case(dict(Nmax=2, keep=1000), truncated=False),
    "ninit1_bandrescale": Case(dict(Ninit=1, Nmax=8, T=0.08, bandrescale=2.0, absolute="true", data_has_rescaled_energies="false")),
    "noninteracting": Case(extra=dict(U=0.0)),
    # A large fixeps separates the energies of the FDM from the corrected ones, which enter the next shell.
    "qs": Case(QS_PARAM | dict(keepenergy=1.9), QS_EXTRA, qs=True),
    "qs_complex": Case(QS_PARAM | dict(model="phase.m", variant="", options="COMPLEX", keepenergy=1.9), QS_EXTRA, complex=True, qs=True),
    "attractive": Case(dict(Nmax=8, T=0.03, fixeps=0.01), dict(U=-0.5, eps=0.2)),
}


def contact(a: str, b: str) -> str:
    return f"contact:{a},{b}"


def adjoint(name: str) -> str:
    if name.startswith("contact:"):
        return contact(*(adjoint(part) for part in name.removeprefix("contact:").split(",")))
    kind, spin = name.split("_")
    return name if kind == "n" else f"{kind.removesuffix('dag')}_{spin}" if kind.endswith("dag") else f"{kind}dag_{spin}"


def requests() -> list[tuple[str, ...]]:
    legs = [f"{kind}_{s}" for kind in ("", "dag") for s in SPINS]
    singles = [(name,) for name in ("n_up", "n_down", "d_up", *(contact("q" + a, "d" + b) for a in legs for b in legs))]
    pairs = []
    for s, t in (SPINS, SPINS[::-1]):
        pairs += [(a + s, b + s) for a, b in product(("d_", "q_"), ("ddag_", "qdag_"))]
        pairs += [(contact(f"q_{s}", f"d_{t}"), contact(f"qdag_{s}", f"ddag_{t}")),  # pair
                  (contact(f"q_{s}", f"ddag_{t}"), contact(f"qdag_{s}", f"d_{t}")),  # spin flip
                  (contact(f"q_{s}", f"ddag_{s}"), contact(f"q_{t}", f"ddag_{t}")), (contact(f"q_{s}", f"ddag_{s}"), f"n_{s}")]
    pairs += [("n_up", "n_down")]
    pairs += [pair[::-1] for pair in pairs]
    pairs += [("n_up", "n_up"), ("n_down", "n_down"), (contact("q_up", "ddag_up"),) * 2, ("d_up", "ddag_down"), ("d_up", "d_up")]
    return singles + list(dict.fromkeys(pairs))


# Runs


def write_param(directory: Path, param: dict, extra: dict) -> None:
    directory.mkdir(parents=True)
    sections = (f"[{name}]\n" + "".join(f"{k}={v}\n" for k, v in values.items()) for name, values in (("param", param), ("extra", extra)))
    (directory / "param").write_text("\n".join(sections))


def run(command: list, directory: Path) -> str:
    result = subprocess.run([str(c) for c in command], cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (directory / "log").write_text(result.stdout)
    assert result.returncode == 0, f"{directory}:\n{result.stdout[-3000:]}"
    return result.stdout


def initialize(directory: Path, param: dict, extra: dict, case: Case, nrginit: Path) -> None:
    write_param(directory, param, extra)
    if case.complex:
        (directory / "phase.m").write_text(COMPLEX_MODEL.replace("+ B spinz[d[]] ", "") if case.qs else COMPLEX_MODEL)
    run([nrginit], directory)


def calculate_qs_snapshot(root: Path, param: dict, extra: dict, case: Case, nrg: Path, nrginit: Path) -> dict:
    """Snapshot with symtype=QS, for the same model as the QSZ calculation in 'snapshot'. Returns the changes of param for the second stage."""
    settings = dict(symtype="QS", ops="A_d")
    param = param | settings
    initialize(root / "init_qs", param, extra, case, nrginit)
    write_param(root / "snapshot_qs", param | dict(mpnrg="snapshot", resume="true", h5raw="true", h5all="true"), extra)
    shutil.copy(root / "init_qs" / "data", root / "snapshot_qs")
    run([nrg, "--checkpoint-dir", "ckpt"], root / "snapshot_qs")
    # Both calculations must keep the same states, or a comparison is meaningless.
    counts = []
    for name in ("snapshot", "snapshot_qs"):
        raw = h5text.read(root / name / "raw.h5")
        kept = {}
        for path in raw:
            if path.endswith("/nrkept") and "/eigen/" in path:
                shell, _, subspace, _ = path.split("/")
                multiplicity = int(subspace.split("_")[1]) if name == "snapshot_qs" else 1
                kept[shell] = kept.get(shell, 0) + multiplicity * int(raw[path].item())
        counts.append(kept)
    assert counts[0] == counts[1] and any(n > 20 for n in counts[0].values()), counts
    print(f"kept states of the shells: {counts[0]}")
    return settings | dict(mpnrg_snapshot="../snapshot_qs/ckpt")


def calculate(root: Path, case: Case, nrg: Path, nrginit: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
    param, extra = PARAM | case.param, EXTRA | case.extra
    initialize(root / "init", param, extra, case, nrginit)
    spectra = dict(fdmgt="true", fdmls="true", fdmmats="true", fdmexpv="true", mats=20, specd="A_d-A_d-u A_d-A_d-d", specs="n_d-n_d", savebins="true",
                   broaden="false", reim="true", bins=BINS, emin=EMIN, discard_trim=0, discard_immediately=0, prec_xy=17, prec_custom=17, width_custom=25)
    raw = dict(h5raw="true", h5all="true", h5U="true")
    stage2 = dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="request")
    runs = dict(snapshot=dict(mpnrg="snapshot", resume="true") | spectra | raw, default=stage2,
                fdm_grid=stage2 | dict(mpnrg_bins=BINS, mpnrg_emin=EMIN), poles=stage2 | dict(mpnrg_poles="true", mpnrg_output="poles.h5"))
    for name, settings in runs.items():
        directory, data = root / name, root / "init" / "data"
        if case.qs and name != "snapshot":
            if name == "default":
                qs_settings = calculate_qs_snapshot(root, param, extra, case, nrg, nrginit)
            settings, data = settings | qs_settings, root / "init_qs" / "data"
        write_param(directory, param | settings, extra)
        shutil.copy(data, directory)
        (directory / "request").write_text("# all tests\n\n" + "".join(" ".join(names) + "  # comment\n" for names in requests()))
        run([nrg] + (["--checkpoint-dir", "ckpt"] if name == "snapshot" else []), directory)
        assert (directory / "DONE").exists()


# Input of the oracle


def matrix(raw: dict, name: str) -> np.ndarray:
    return raw[name] + 1j * raw[name + "-imag"] if name + "-imag" in raw else raw[name]


def layout(raw: dict, group: str) -> tuple[dict[str, slice], int]:
    """Position of the subspaces in a common numbering of the states of a shell."""
    position, total = {}, 0
    for path in raw:
        parts = path.split("/")
        if parts[0] == group and parts[1] == "eigen" and parts[-1] == "value_orig":
            position[parts[2]] = slice(total, total + len(raw[path]))
            total += len(raw[path])
    return position, total


def charge(subspace: str) -> int:
    return int(subspace.split("_")[0])


def seed_operators(raw: dict, group: str, U: float) -> dict[str, SeedOperator]:
    """All operators from the creation operator A_d of the seed and U. Independent of c++/mpnrg/registry.hpp."""
    position, total = layout(raw, group)
    creation = {s: np.zeros((total, total), dtype=complex) for s in SPINS}
    for path in raw:
        parts = path.split("/")
        if parts[:3] == [group, "d", "A_d"] and parts[-1] == "matrix":
            bra, ket = parts[3:5]
            spin = "up" if int(bra.split("_")[1]) > int(ket.split("_")[1]) else "down"
            creation[spin][position[bra], position[ket]] = matrix(raw, path)
    ops = {f"ddag_{s}": m for s, m in creation.items()} | {f"d_{s}": m.conj().T for s, m in creation.items()}
    ops |= {f"n_{s}": ops[f"ddag_{s}"] @ ops[f"d_{s}"] for s in SPINS}
    interaction = U * ops["n_up"] @ ops["n_down"]
    for s in SPINS:
        ops[f"q_{s}"] = ops[f"d_{s}"] @ interaction - interaction @ ops[f"d_{s}"]
        ops[f"qdag_{s}"] = ops[f"q_{s}"].conj().T
    odd = set(ops) - {"n_up", "n_down"}
    for a in [name for name in odd if name[0] == "q"]:
        for b in [name for name in odd if name[0] == "d"]:
            ops[contact(a, b)] = ops[a] @ ops[b] + ops[b] @ ops[a]
    return {name: SeedOperator(m, name in odd) for name, m in ops.items()}


def shell_structure(raw: dict, T: float, U: float) -> ShellStructure:
    groups = sorted({int(path.split("/")[0]) for path in raw if path.split("/")[0].isdigit()})
    seed, *iterations = map(str, groups)
    position, total = layout(raw, seed)
    kept_before = {I: s for I, s in position.items()}  # columns of the kept states of the preceding shell
    shells = [Shell(np.zeros(total), np.ones(total, dtype=bool), np.eye(total)[:, None, :], np.ones(1))]
    ground = {N: raw[f"stats/{N}/abs_Egs"][0] for N in iterations}
    count = total
    for n, N in enumerate(iterations):
        position, total = layout(raw, N)
        energies, kept = np.empty(total), np.zeros(total, dtype=bool)
        isometry = np.zeros((count, 4, total), dtype=complex)
        site_sign = np.zeros(4)
        later = sum(ground[M] for M in iterations[n + 1:])
        for I, states in position.items():
            energies[states] = raw[f"{N}/eigen/{I}/absenergy_zero"] - later
            if N != iterations[-1]:
                kept[states.start:states.start + int(raw[f"{N}/eigen/{I}/nrkept"].item())] = True
        for path in raw:
            parts = path.split("/")
            if parts[:2] != [N, "U"] or path.endswith("-imag"):
                continue
            I, (ancestor, k) = parts[2], parts[3].split("|nr=")
            electrons = charge(I) - charge(ancestor) + 1  # Q is counted from half filling
            site_sign[int(k)] = (-1) ** electrons  # creation operators of the added site to the left
            isometry[kept_before[ancestor], int(k), position[I]] = matrix(raw, path).conj().T
        shells.append(Shell(energies, kept, isometry, site_sign))
        order, count = np.cumsum(kept) - 1, np.count_nonzero(kept)
        kept_before = {I: order[s][kept[s]] for I, s in position.items()}
    return ShellStructure(1 / T, tuple(shells), seed_operators(raw, seed, U))


# Comparisons


class Report:
    def __init__(self, case: str) -> None:
        self.case, self.failed = case, False

    def compare(self, what: str, actual, expected, tolerance: float) -> None:
        difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected)), initial=0.0))
        ok = difference <= tolerance
        self.failed |= not ok
        print(f"{self.case}: {what:<66} {difference:.1e} (limit {tolerance:.0e}){'' if ok else '  FAILED'}")

    def require(self, what: str, condition: bool) -> None:
        self.failed |= not condition
        if not condition:
            print(f"{self.case}: {what}  FAILED")


class PsfFile:
    def __init__(self, path: Path) -> None:
        self.h5 = h5text.read(path)
        self.order = [tuple(self.h5[f"psf/{k}/operators"]) for k in range(int(self.h5["psf/count"][0]))]

    def get(self, names: tuple[str, ...], dataset: str) -> np.ndarray:
        return self.h5[f"psf/{self.order.index(names)}/{dataset}"]

    def number(self, path: str) -> float:
        return float(self.h5[path][0])

    def total(self, names: tuple[str, ...]) -> complex:
        return complex(*self.get(names, "total_weight"))

    def weights(self, names: tuple[str, ...]) -> np.ndarray:
        if self.get(names, "peaks")[0] == 0:
            return np.zeros(0, dtype=complex)
        group = f"psf/{self.order.index(names)}"
        return matrix(self.h5, f"{group}/weights") + 0j

    def grid(self) -> LogGrid:
        grid = LogGrid(int(self.number("grid/n_dec")), *(self.number(f"grid/{name}") for name in ("eps_min", "eps_max", "zero_tol")))
        assert grid.M == int(self.number("grid/M"))
        np.testing.assert_allclose(self.h5["grid/points"], grid.points, rtol=1e-14)
        return grid

    def histogram(self, names: tuple[str, ...]) -> np.ndarray:
        """Weights at index b + M."""
        M = int(self.number("grid/M"))
        values = np.zeros(2 * M + 1, dtype=complex)
        if len(weights := self.weights(names)):
            values[self.get(names, "bins")[:, 0].astype(int) + M] = weights
        return values

    def poles(self, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        weights = self.weights(names)
        return self.get(names, "energies") if len(weights) else np.zeros((0, 1)), weights


def check_oracle(report: Report, root: Path, structure: ShellStructure, case: Case) -> None:
    files = {"default grid": PsfFile(root / "default/psf.h5"), "FDM grid": PsfFile(root / "fdm_grid/psf.h5")}
    poles = PsfFile(root / "poles/poles.h5")
    kinds = {"fermionic": [], "bosonic": []}
    for names in requests():
        if len(names) == 2:
            kinds["fermionic" if structure.operators[names[0]].odd else "bosonic"].append(names)
    largest = 0.0
    for label, file in files.items():
        grid = file.grid()
        for kind, tuples in kinds.items():
            expected = [binned_psf(structure, names, grid) for names in tuples]
            report.compare(f"{label}, {len(tuples)} {kind} pairs, bins - oracle", [file.histogram(names) for names in tuples],
                           [e.values for e in expected], 1e-10)
            report.compare(f"{label}, {kind} exact poles, binned here - oracle", [bin_poles(grid, *poles.poles(names)).values for names in tuples],
                           [e.values for e in expected], 1e-10)
            report.compare(f"{label}, {kind}, clamped weight", [e.clamped for e in expected], 0, 0)
            largest = max(largest, *(np.abs(e.values).max() for e in expected))
    report.require("the functions vanish", largest > 0.05)

    # Expectation values: sum over the discarded states of all shells
    rho = reduced_density_matrices(structure)
    for names in (r for r in requests() if len(r) == 1):
        op, average = structure.operators[names[0]], 0.0
        block = op.matrix
        for n, shell in enumerate(structure.shells):
            block, D, K = structure.propagate(block, op.odd, n), shell.states("D"), shell.states("K")
            average += np.sum(rho[n][D, D] * block[D, D])
            block = block[np.ix_(K, K)]
        for file in (*files.values(), poles):
            deviation = max(abs(file.total(names) - average), abs(file.weights(names)[0] - average))
            report.require(f"<{names[0]}> differs from the oracle by {deviation}", deviation < 1e-11)

    # The case must test what it is meant to test.
    weights = [structure.environment(n) * w.sum() for n, w in enumerate(discarded_weights(structure))]
    print(f"{report.case}: weights of the shells", " ".join(f"{w:.3f}" for w in weights))
    offdiagonal = max(np.max(np.abs(r - np.diag(r.diagonal()))) for r in rho)
    if case.truncated:
        report.require("the discarded weight is concentrated in one shell", sum(w > 1e-3 for w in weights) >= 3)
        report.require("the density matrix of the kept states is diagonal", offdiagonal > 1e-6)
    else:
        report.require("the chain is truncated", abs(weights[-1] - 1) < 1e-12)
    report.require("the matrix elements are real", case.complex == any(np.abs(s.isometry.imag).max() > 0.1 for s in structure.shells[1:]))


def fdm_bins(path: Path, M: int) -> np.ndarray:
    """Weights of a .bin file at index b + M; the lowest bins of both signs, which contain the energies below EMIN, together at b = 0."""
    values = np.zeros(2 * M + 1, dtype=complex)
    omega, real, imaginary = np.fromfile(path).reshape(-1, 3).T
    b = np.rint(BINS * np.log10(np.abs(omega) / EMIN)).astype(int) + 1
    inside = b <= M
    assert np.all(real[~inside] == 0) and np.all(imaginary[~inside] == 0)
    b[b == 1] = 0
    np.add.at(values, M + (np.sign(omega).astype(int) * b)[inside], (real + 1j * imaginary)[inside])
    return values


def join_lowest(values: np.ndarray) -> np.ndarray:
    values, M = values.copy(), len(values) // 2
    values[M] = values[M - 1:M + 2].sum()
    values[M - 1] = values[M + 1] = 0
    return values


def check_fdm(report: Report, root: Path, structure: ShellStructure, U: float) -> None:
    file, poles, snapshot = PsfFile(root / "fdm_grid/psf.h5"), PsfFile(root / "poles/poles.h5"), root / "snapshot"
    M = int(file.number("grid/M"))
    pairs = [("spec", f"A_d-A_d-{s[0]}", [(f"d_{s}", f"ddag_{s}")], [(f"ddag_{s}", f"d_{s}")], 1) for s in SPINS]
    n = [f"n_{s}" for s in SPINS]
    pairs += [("corr", "n_d-n_d", list(product(n, n)), list(product(n, n)), -1)]
    for prefix, name, greater, lesser, sign in pairs:
        # <A(t)B> with peaks at eps, and <B A(t)> with peaks at -eps
        gt, ls = (join_lowest(sum(file.histogram(names) for names in tuples)) for tuples in (greater, lesser))
        report.compare(f"FDMgt {name}, bins", gt, fdm_bins(snapshot / f"{prefix}_FDMgt_dens_{name}.bin", M), 1e-10)
        report.compare(f"FDMls {name}, bins", sign * ls[::-1], fdm_bins(snapshot / f"{prefix}_FDMls_dens_{name}.bin", M), 1e-10)
        frequency, real, imaginary = np.loadtxt(snapshot / f"{prefix}_FDMmats_dens_{name}.dat").T
        G = 0
        for tuples, direction, factor in ((greater, 1, 1), (lesser, -1, sign)):
            for names in tuples:
                energies, weights = poles.poles(names)
                G = G + factor * (weights / (1j * frequency[1:, None] - direction * energies[:, 0])).sum(axis=1)
        report.compare(f"FDMmats {name}, exact poles", G, (real + 1j * imaginary)[1:], 1e-10 * max(1, 1 / frequency[1]))
    header, values = (snapshot / "customfdm").read_text().splitlines()[-2:]
    average = dict(zip(header.lstrip("#").split(), map(float, values.split()), strict=True))
    up, down = (file.total((f"n_{s}",)) for s in SPINS)
    contacts = [file.total((contact(f"q_{s}", f"ddag_{s}"),)) for s in SPINS]
    report.compare("fdmexpv, occupancies, U <n>, double occupancy", [up, down, up + down, *contacts, file.total(("n_up", "n_down"))],
                   [average["n_d_up"], average["n_d_down"], average["n_d"], U * average["n_d_down"], U * average["n_d_up"], average["n_d_ud"]], 1e-11)


def check_file(report: Report, root: Path, param: dict, U: float, complex_scalar: bool) -> None:
    labels = set()
    for path in ("default/psf.h5", "fdm_grid/psf.h5", "poles/poles.h5"):
        file = PsfFile(root / path)
        report.require("entries differ from the request", file.order == requests())
        report.require("scalar type", file.h5["meta/scalar"] == ["complex" if complex_scalar else "real"])
        report.require("U is not that of the model", file.number("meta/U") == U)
        report.require("T, Lambda, z", all(file.number(f"meta/{name}") == param[name] for name in ("T", "Lambda", "z")))
        report.require("interaction", file.h5["meta/interaction"] == ["H_int = U n_up n_down"])
        for name in ("sum_rule_residual", "adjoint_weight_residual", "car_residual", "interaction_residual"):
            report.require(f"{path}: {name}", file.number(f"meta/numbers/{name}") < 1e-10)
        labels.add(tuple(file.h5["meta/strings/snapshot"]))
        sums = [abs(file.weights(names).sum() - file.total(names)) for names in file.order]
        report.require(f"{path}: total weight differs from the sum by {max(sums)}", max(sums) < 1e-11)
        for s in SPINS:
            report.require("{d,d^dag} = 1", abs(file.total((f"d_{s}", f"ddag_{s}")) + file.total((f"ddag_{s}", f"d_{s}")) - 1) < 1e-11)
            H = file.total((contact(f"q_{s}", f"ddag_{s}"),))
            for a, expected in ((f"d_{s}", H), (f"q_{s}", U * H)):
                report.require("sum rules of q", abs(file.total((a, f"qdag_{s}")) + file.total((f"qdag_{s}", a)) - expected) < 1e-11)
        report.require("vanishing functions", file.total(("d_up",)) == 0 and len(file.weights(("d_up", "d_up"))) == 0)
    report.require("label of the snapshot", len(labels) == 1)
    grid = PsfFile(root / "default/psf.h5").grid()
    report.require("default grid", grid.n_dec == 16 and abs(grid.eps_min - param["T"] / 20) < 1e-15)
    file = PsfFile(root / "default/psf.h5")
    deviation = 0.0
    for names in requests():
        partner = tuple(adjoint(name) for name in reversed(names))
        if len(names) == 2 and partner in file.order:
            S, S_adjoint = file.histogram(names), file.histogram(partner).conj()
            if (norm := max(np.abs(S).sum(), np.abs(S_adjoint).sum())) > 0:
                deviation = max(deviation, np.abs(S - S_adjoint).sum() / norm)
    print(f"{report.case}: relative difference of adjoint distributions {deviation:.2e}")
    report.require("adjoint_distribution_residual", abs(deviation - file.number("meta/numbers/adjoint_distribution_residual")) < 1e-9)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nrg", type=Path, required=True)
    parser.add_argument("--nrginit", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    args = parser.parse_args()
    failed = []
    for name in args.cases or CASES:
        case, report = CASES[name], Report(name)
        root = args.work_root.resolve() / name
        param, U = PARAM | case.param, (EXTRA | case.extra)["U"]
        calculate(root, case, args.nrg.resolve(), args.nrginit.resolve())
        structure = shell_structure(h5text.read(root / "snapshot/raw.h5"), param["T"], U)
        check_oracle(report, root, structure, case)
        check_fdm(report, root, structure, U)
        check_file(report, root, param, U, case.complex)
        if report.failed:
            failed.append(name)
    if failed:
        raise SystemExit("FAILED: " + ", ".join(failed))


if __name__ == "__main__":
    main()
