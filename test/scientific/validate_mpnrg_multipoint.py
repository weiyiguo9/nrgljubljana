#!/usr/bin/env python3
"""Partial spectral functions of three and four operators (nrg with mpnrg=psf) on chains solved by nrg.

    validate_mpnrg_multipoint.py --nrg NRG --nrginit NRGINIT --work-root DIR [CASE ...]

For each case: mpnrg=snapshot run, which also writes the shells to raw.h5, then mpnrg=psf runs with several grids.

1. All bins, the total weights and the weights beyond the grid against the dense expansion in mpnrg_oracle, which follows the formulas
   sector by sector and shares no code with nrg. Its input is that of validate_mpnrg_psf.py. nrg writes the functions of three operators
   without their disconnected parts: the expansion then has the operators minus their averages, from its own density matrix.
2. The same results if the memory limit divides the calculation into several passes.
3. Without truncation, the exact energies (mpnrg_poles) against the dense expansion, and an error message with truncation.

The cases qs... calculate the functions with symtype=QS, see validate_mpnrg_psf.py.

The dense expansion stores composite operators with two energies, so the chains are short and the grids coarse. Complex density matrices:
see the remark in validate_mpnrg_psf.py, and test/unit/mpnrg/mpnrg_multi_point.cpp.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

import h5text
from mpnrg_oracle.binning import bin_poles
from mpnrg_oracle.density import discarded_weights, reduced_density_matrices
from mpnrg_oracle.expansion import binned_psf
from validate_mpnrg_psf import QS_EXTRA, QS_PARAM, Case, PsfFile, Report, calculate_qs_snapshot, initialize, matrix, run, shell_structure, write_param

PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, Nmax=4, Lambda=3, z=0.8, band="flat", discretization="Z", tri="old",
             keepenergy=-1, keep=20, T=0.3, ops="A_d")
EXTRA = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)
CASES = {
    "real": Case(),
    "complex": Case(dict(model="phase.m", variant="", options="COMPLEX", keep=16), complex=True),
    "more_shells": Case(dict(Nmax=6, keep=12, T=0.1), dict(U=-0.5, eps=0.2)),
    "untruncated": Case(dict(Nmax=2, keep=1000), truncated=False),
    "qs": Case(QS_PARAM | dict(keepenergy=1.9), QS_EXTRA, qs=True),
    "qs_complex": Case(QS_PARAM | dict(model="phase.m", variant="", options="COMPLEX", keepenergy=1.5), QS_EXTRA, complex=True, qs=True),
    "qs_untruncated": Case(QS_PARAM | dict(Nmax=1), QS_EXTRA, truncated=False, qs=True),
}
# Grids: the default range is that of the transitions. The other ones cut off some weight.
GRIDS = {"default": dict(mpnrg_bins=2, mpnrg_emin=1e-2), "coarse": dict(mpnrg_bins=1), "clamped": dict(mpnrg_bins=3, mpnrg_emin=0.02, mpnrg_emax=0.5)}
FINE = dict(mpnrg_bins=10)  # with one pass and with several passes

PAIR, PAIR_DAG = "contact:q_up,d_down", "contact:qdag_up,ddag_down"
FLIP, FLIP_DAG = "contact:q_up,ddag_down", "contact:qdag_up,d_down"
REQUESTS = [tuple(line.split()) for line in f"""
d_up ddag_up n_down
n_up n_down n_up
d_up n_down ddag_up
q_down contact:q_up,ddag_up ddag_down
{PAIR} ddag_down ddag_up
ddag_up {PAIR} qdag_down
{FLIP} ddag_up d_down
contact:qdag_down,d_down n_up contact:q_up,ddag_up
q_up n_up ddag_up
qdag_up n_up d_up
d_up ddag_up d_down
d_up ddag_up d_down ddag_down
ddag_down q_up qdag_up d_down
ddag_up ddag_down d_down d_up
d_up d_down qdag_up ddag_down
n_up ddag_down n_up q_down
{PAIR} n_up {PAIR_DAG} n_down
{FLIP} d_up ddag_up {FLIP_DAG}
d_up {PAIR_DAG} ddag_up {PAIR}
n_up n_down n_down n_up
q_up n_up n_down ddag_up
qdag_down n_up n_down d_down
d_up d_up ddag_up ddag_up
d_up d_up ddag_up ddag_down
""".strip().splitlines()]


def calculate(root: Path, case: Case, nrg: Path, nrginit: Path) -> None:
    shutil.rmtree(root, ignore_errors=True)
    param, extra = PARAM | case.param, EXTRA | case.extra
    initialize(root / "init", param, extra, case, nrginit)
    stage2 = dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="request")
    runs = dict(snapshot=dict(mpnrg="snapshot", resume="true", h5raw="true", h5all="true", h5U="true"))
    runs |= {name: stage2 | settings for name, settings in GRIDS.items()}
    runs |= dict(fine=stage2 | FINE, passes=stage2 | FINE, poles=stage2 | dict(mpnrg_poles="true"))
    for name, settings in runs.items():
        directory, data = root / name, root / "init" / "data"
        if case.qs and name != "snapshot":
            if name == next(iter(GRIDS)):
                qs_settings = calculate_qs_snapshot(root, param, extra, case, nrg, nrginit)
            settings, data = settings | qs_settings, root / "init_qs" / "data"
        if name == "passes":
            memory = float(re.search(r"in 1 pass: about (\S+) GB", (root / "fine" / "log").read_text())[1])
            settings = settings | dict(mpnrg_memory=0.6 * memory)
        write_param(directory, param | settings, extra)
        shutil.copy(data, directory)
        (directory / "request").write_text("".join(" ".join(names) + "\n" for names in REQUESTS))
        if name == "poles" and case.truncated:
            result = subprocess.run([str(nrg)], cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            assert result.returncode != 0 and "exact energies only for chains without truncation" in result.stdout, result.stdout[-2000:]
            assert not (directory / "psf.h5").exists()
            continue
        log = run([nrg] + (["--checkpoint-dir", "ckpt"] if name == "snapshot" else []), directory)
        assert (directory / "DONE").exists()
        if name == "passes":
            assert int(re.search(r"in (\d+) passes", log)[1]) >= 2, log


def without_averages(structure):
    """The same shells with O - <O> for all operators O. S[A - <A>, B - <B>, C - <C>] is the connected function of three operators."""
    rho = reduced_density_matrices(structure)[0]
    operators = {}
    for name, op in structure.operators.items():
        average = 0 if op.odd else np.trace(rho @ structure.propagate(op.matrix, False, 0))
        operators[name] = replace(op, matrix=op.matrix - average * np.eye(len(op.matrix)))
    return replace(structure, operators=operators)


def has_average(name: str) -> bool:
    return name in ("n_up", "n_down") or name in [f"contact:{q}_{s},{d}_{s}" for s in ("up", "down") for q, d in (("q", "ddag"), ("qdag", "d"))]


def histogram(file: PsfFile, names: tuple[str, ...]) -> np.ndarray:
    M, axes = int(file.number("grid/M")), len(names) - 1
    values = np.zeros((2 * M + 1,) * axes, dtype=complex)
    if len(weights := file.weights(names)):
        bins = file.get(names, "bins").astype(int)
        order = np.lexsort(bins.T[::-1])
        assert np.array_equal(order, np.arange(len(weights))), "the bins are sorted by eps1, eps2, eps3"
        assert len(np.unique(bins, axis=0)) == len(bins), "each bin occurs once"
        values[tuple(bins.T + M)] = weights
    return values


def check(report: Report, root: Path, structure, case: Case) -> None:
    clamped = 0.0
    structures = {3: without_averages(structure), 4: structure}
    for label in GRIDS:
        file = PsfFile(root / label / "psf.h5")
        report.require("entries differ from the request", file.order == REQUESTS)
        marked = [names for names in REQUESTS if file.get(names, "connected")[0] != 0]
        subtracted = [names for names in REQUESTS if len(names) == 3 and any(map(has_average, names)) and len(file.weights(names))]
        report.require("the functions of three operators with an average are marked as connected, and no other", marked == subtracted and len(marked) >= 7)
        grid = file.grid()
        for length in (3, 4):
            tuples = [names for names in REQUESTS if len(names) == length]
            expected = [binned_psf(structures[length], names, grid) for names in tuples]
            report.compare(f"{label} grid, {len(tuples)} functions of {length} operators, bins - oracle", [histogram(file, names) for names in tuples],
                           [e.values for e in expected], 1e-12)
            report.compare(f"{label} grid, {length} operators, total weight - oracle", [file.total(names) for names in tuples],
                           [e.values.sum() for e in expected], 1e-12)
            actual = [matrix(file.h5, f"psf/{file.order.index(names)}/clamped_weight") if len(file.weights(names)) else np.zeros(length - 1) for names in tuples]
            report.compare(f"{label} grid, {length} operators, weight beyond the grid - oracle", actual, [e.clamped for e in expected], 1e-12)
            clamped = max(clamped, *(np.abs(e.clamped).max() for e in expected)) if label == "clamped" else clamped
            if label == "default":
                report.require("no weight lies beyond the default grid", all(np.all(e.clamped == 0) for e in expected))
                magnitudes = [np.abs(e.values).max() for e in expected]
                report.require("the functions vanish", sum(m > 1e-3 for m in magnitudes) >= len(tuples) // 2)
    report.require("a test with weight beyond the grid", clamped > 1e-3)
    one, several = (PsfFile(root / name / "psf.h5") for name in ("fine", "passes"))
    report.compare("several passes - one pass", [np.abs(histogram(several, names) - histogram(one, names)).max() for names in REQUESTS], 0, 1e-13)
    if not case.truncated:
        poles, file = PsfFile(root / "poles/psf.h5"), PsfFile(root / "default/psf.h5")
        grid = file.grid()
        difference = [np.abs(bin_poles(grid, *poles.poles(names)).values - binned_psf(structures[len(names)], names, grid).values).max()
                      for names in REQUESTS if len(poles.weights(names))]
        report.require("poles of all functions that do not vanish", len(difference) == len(REQUESTS) - 2)
        report.compare("exact energies, binned here - oracle", difference, 0, 1e-12)

    weights = [structure.environment(n) * w.sum() for n, w in enumerate(discarded_weights(structure))]
    print(f"{report.case}: weights of the shells", " ".join(f"{w:.3f}" for w in weights))
    if case.truncated:
        report.require("the discarded weight is concentrated in one shell", sum(w > 1e-3 for w in weights) >= 3)
        offdiagonal = max(np.max(np.abs(r - np.diag(r.diagonal()))) for r in reduced_density_matrices(structure))
        report.require("the density matrix of the kept states is diagonal", offdiagonal > 1e-6)
    else:
        report.require("the chain is truncated", abs(weights[-1] - 1) < 1e-12)
    report.require("the matrix elements are real", case.complex == any(np.abs(s.isometry.imag).max() > 0.1 for s in structure.shells[1:]))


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
        calculate(root, case, args.nrg.resolve(), args.nrginit.resolve())
        structure = shell_structure(h5text.read(root / "snapshot/raw.h5"), (PARAM | case.param)["T"], (EXTRA | case.extra)["U"])
        check(report, root, structure, case)
        if report.failed:
            failed.append(name)
    if failed:
        raise SystemExit("FAILED: " + ", ".join(failed))


if __name__ == "__main__":
    main()
