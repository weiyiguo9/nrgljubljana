#!/usr/bin/env python3
"""Self-energy estimators and vertex of nrg-mpvertex from partial spectral functions that nrg calculates (mpnrg=psf).

    validate_mpnrg_vertex.py --nrg NRG --nrginit NRGINIT --mpvertex NRG_MPVERTEX --exact-vertex EXACT_VERTEX --work-root DIR [CASE ...]

All three stages run for several z: mpnrg=snapshot, which also writes the FDM Matsubara function of A_d, mpnrg=psf with the
list of nrg-mpvertex --request, and nrg-mpvertex.

poles   Short chain with exact energies. G on Matsubara frequencies is the z-average of the FDM functions, to rounding.
kondo   Symmetric Anderson model below the Kondo temperature, default grid. G agrees with FDM up to the error of the bins.
        The Hartree term is U/2. The symmetric estimator has Re Sigma^R(0) = U/2 and Im Sigma^R <= 0 at all frequencies,
        and fulfils the Friedel sum rule pi Gamma A(0) = 1 with the hybridization of the flat band.
four_point            Complete vertex (--operators 4) of a chain of three sites with exact energies, all spins, against exact
                      diagonalization (exact_vertex.cc), to rounding.
four_point_qs         The same without magnetic field, from PSFs calculated with symtype=QS.
four_point_truncated  Complete vertex of a chain of four sites on the grid, with and without truncation, against exact diagonalization.
                      The deviations are reported. Without truncation only the bins cause them, and they decrease with finer bins.
"""

from __future__ import annotations

import argparse
from functools import cache
from itertools import product
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

import h5text
from validate_mpnrg_psf import run, write_param

PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, band="flat", discretization="Z", tri="old", keepenergy=-1, ops="A_d")
SPINS = ("up", "down")
FREQUENCIES = 64  # positive Matsubara frequencies, the default of nrg-mpvertex


def calculate(root: Path, param: dict, extra: dict, twists: tuple, psf: dict, options: list, programs: argparse.Namespace,
              request: tuple = ()) -> dict:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    run([programs.mpvertex, "--request", "psf.request", *request], root)
    files = []
    for z in twists:
        base, param_z = root / f"z{z}", PARAM | param | dict(z=z)
        write_param(base / "init", param_z, extra)
        run([programs.nrginit], base / "init")
        fdm = dict(fdmmats="true", mats=FREQUENCIES, specd="A_d-A_d-u A_d-A_d-d", prec_xy=17) if param_z["symtype"] == "QSZ" else {}
        stages = dict(snapshot=dict(mpnrg="snapshot", resume="true") | fdm,
                      psf=dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="../../psf.request") | psf)
        for name, settings in stages.items():
            write_param(base / name, param_z | settings, extra)
            shutil.copy(base / "init" / "data", base / name)
            run([programs.nrg] + (["--checkpoint-dir", "ckpt"] if name == "snapshot" else []), base / name)
            assert (base / name / "DONE").exists()
        files.append(base / "psf" / "psf.h5")
    log = run([programs.mpvertex, *options, *files], root)
    assert "warning" not in log, log
    return h5text.read(root / "mpvertex.h5")


def table(out: dict, name: str) -> np.ndarray:
    return out[name] + 1j * out[name + "-imag"]


def number(out: dict, name: str) -> float:
    return float(np.ravel(out[name])[0])


def check(label: str, value: float, limit: float) -> None:
    print(f"{label:<75} {value:9.2e} (limit {limit:.0e})")
    assert value <= limit, label


def check_matsubara(root: Path, twists: tuple, out: dict, limit: float) -> None:
    """G of nrg-mpvertex against the average over z of the FDM Matsubara functions of nrg."""
    nu = out["matsubara/fermionic"]
    positive = nu > 0
    for spin in SPINS:
        tables = [np.loadtxt(root / f"z{z}" / "snapshot" / f"spec_FDMmats_dens_A_d-A_d-{spin[0]}.dat") for z in twists]
        frequency, fdm = tables[0][:, 0], np.mean([t[:, 1] + 1j * t[:, 2] for t in tables], axis=0)
        rows = [int(np.argmin(np.abs(frequency - w))) for w in nu[positive]]
        assert np.allclose(frequency[rows], nu[positive], rtol=1e-10, atol=0), "Matsubara frequencies"
        G = table(out, f"matsubara/{spin}/G").ravel()
        check(f"G_{spin}(i nu) - FDMmats, relative, {positive.sum()} frequencies", np.max(np.abs(G[positive] / fdm[rows] - 1)), limit)
    check("sum rules of d and q", number(out, "diagnostics/sum_rule_residual"), 1e-10)


def poles(root: Path, programs: argparse.Namespace) -> None:
    twists = (0.5, 1.0)
    out = calculate(root, dict(Nmax=7, Lambda=3, keep=30, T=0.05), dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1), twists, dict(mpnrg_poles="true"),
                    ["--formalism", "matsubara"], programs)
    check_matsubara(root, twists, out, 1e-10)


def kondo(root: Path, programs: argparse.Namespace) -> None:
    twists, U, Gamma, T = (0.25, 0.5, 0.75, 1.0), 0.2, 0.02, 1e-5  # the Kondo temperature is about 1e-3
    out = calculate(root, dict(Nmax=42, Lambda=2, keep=300, T=T), dict(eps=-U / 2, U=U, Gamma=Gamma, B=0), twists, {}, [], programs)
    points = [int(number(h5text.read(root / f"z{z}" / "psf" / "psf.h5"), "grid/M")) for z in twists]
    assert len(set(points)) > 1, f"the grids of the z are expected to end at different points: {points}"
    check_matsubara(root, twists, out, 5e-3)
    check("clamped weight", number(out, "diagnostics/clamped_weight"), 0)
    check("fluctuation-dissipation relation of Sigma_S", number(out, "diagnostics/fluctuation_dissipation_residual"), 1e-4)
    omega = out["keldysh/fermionic"]
    zero = int(np.argmin(np.abs(omega)))
    assert omega[zero] == 0
    hybridization = -1j * Gamma + Gamma / np.pi * np.log(np.abs((omega + 1) / (omega - 1)))
    for spin in SPINS:
        check(f"{spin}: Hartree term - U/2", abs(number(out, f"hartree/{spin}") - U / 2), 1e-9)
        retarded = {name: table(out, f"keldysh/{spin}/{name}")[:, 1] for name in ("Sigma_S", "Sigma_L", "Sigma_R")}
        friedel = {name: -Gamma * np.imag(1 / (U / 2 - hybridization[zero] - sigma[zero])) for name, sigma in retarded.items()}
        sigma = retarded["Sigma_S"]
        check(f"{spin}: Sigma_S, Re Sigma^R(0) - U/2, in units of U", abs(sigma[zero].real - U / 2) / U, 1e-5)
        check(f"{spin}: Sigma_S, largest Im Sigma^R, in units of Gamma", sigma.imag.max() / Gamma, 0)
        check(f"{spin}: Sigma_S, -Im Sigma^R(0), in units of Gamma", -sigma[zero].imag / Gamma, 2e-3)
        check(f"{spin}: Sigma_S, pi Gamma A(0) - 1", abs(friedel["Sigma_S"] - 1), 3e-3)
        # The asymmetric estimators are not causal at low frequencies. This is reported, not required.
        for name in ("Sigma_L", "Sigma_R"):
            print(f"{spin}: {name}, largest Im Sigma^R in units of Gamma {retarded[name].imag.max() / Gamma:.2e}, pi Gamma A(0) - 1 = {friedel[name] - 1:.2e}")
    assert all(np.all(np.isfinite(value)) for value in out.values() if isinstance(value, np.ndarray)), "all numbers are finite"


@cache
def exact_vertex(program: Path, model: tuple[str, ...], lines: str) -> str:
    return subprocess.run([str(program), *model], input=lines, stdout=subprocess.PIPE, text=True, check=True).stdout


def vertex_deviation(root: Path, out: dict, param: dict, extra: dict, z: float, programs: argparse.Namespace) -> float:
    """Largest difference of the vertex from exact diagonalization, relative to the largest element of the same spin component."""
    log = (root / f"z{z}" / "init" / "log").read_text()
    hopping = re.findall(r"^\s*xi\(\d+\)=.*-->\s*(\S+)$", log, flags=re.M)[:param["Nmax"]]
    model = [param["T"], *(extra[name] for name in ("U", "eps", "B")), np.sqrt(2 * extra["Gamma"] / np.pi), *hopping]
    nu, nu_prime, omega = (np.rint(out[f"matsubara/vertex/{name}"] / out["matsubara/vertex/unit"]).astype(int).ravel() for name in ("nu", "nu_prime/t", "omega"))
    points = [(a, -a - w, b + w, -b) for w in omega for a, b in product(nu, nu_prime)]
    components = out["matsubara/vertex/spins"]
    lines = "".join(f"{' '.join(map(str, n))} {''.join(spin[0] for spin in c.split(','))}\n" for c in components for n in points)
    exact = np.loadtxt(exact_vertex(programs.exact_vertex, tuple(map(str, model)), lines).splitlines()).reshape(len(components), len(omega), len(nu), len(nu_prime), 2) @ [1, 1j]
    deviation = 0.0
    for c, expected in zip(components, exact, strict=True):
        actual = np.array([table(out, f"matsubara/vertex/{w}/{c}") for w in range(len(omega))])
        assert np.abs(expected).max() > 0.2 * extra["U"], expected
        deviation = max(deviation, np.abs(actual - expected).max() / np.abs(expected).max())
    return deviation


# The vertex for equal spins vanishes for |nu - nu'| = |omega|, so these points are avoided.
VERTEX_OPTIONS = ["--formalism", "matsubara", "--dense-vertex", "--matsubara-transfer=0,1"]
CHAIN = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)


def four_point(root: Path, programs: argparse.Namespace, settings: dict | None = None, chain: dict | None = None) -> None:
    param = dict(Nmax=1, Lambda=3, keep=1000, T=0.1) | (settings or {})
    chain = chain or CHAIN
    out = calculate(root, param, chain, (0.8,), dict(mpnrg_poles="true"),
                    [*VERTEX_OPTIONS, "--matsubara-nu=-2,0", "--matsubara-nu-prime=-4,2,3"], programs, ("--operators", "4"))
    assert len(out["matsubara/vertex/spins"]) == 6 and out["matsubara/vertex/classes"] == ["bare", "K1", "K2", "K2_prime", "core"]
    check("vertex of 3 sites, exact energies - exact diagonalization, relative", vertex_deviation(root, out, param, chain, 0.8, programs), 1e-9)
    check("sum rules of d and q", number(out, "diagnostics/sum_rule_residual"), 1e-10)


def four_point_qs(root: Path, programs: argparse.Namespace) -> None:
    four_point(root, programs, dict(symtype="QS", variant="EPS"), CHAIN | dict(B=0))


def four_point_truncated(root: Path, programs: argparse.Namespace) -> None:
    deviations = {}
    for keep, bins in ((1000, 4), (1000, 8), (60, 8), (30, 8)):
        param = dict(Nmax=2, Lambda=3, keep=keep, T=0.1)
        directory = root / f"keep{keep}_bins{bins}"
        out = calculate(directory, param, CHAIN, (0.8,), dict(mpnrg_bins=bins),
                        [*VERTEX_OPTIONS, "--matsubara-nu=0", "--matsubara-nu-prime=-2", "--spins", "uudd,uuuu"], programs,
                        ("--operators", "4", "--spins", "uudd,uuuu"))
        deviations[keep, bins] = vertex_deviation(directory, out, param, CHAIN, 0.8, programs)
        print(f"4 sites, keep={keep}, {bins} bins per decade: largest deviation of the vertex from exact diagonalization {deviations[keep, bins]:.1e}")
        check("sum rules of d and q", number(out, "diagnostics/sum_rule_residual"), 1e-10)
    assert deviations[1000, 8] < 0.5 * deviations[1000, 4], "the error of the bins must decrease"


CASES = dict(poles=poles, kondo=kondo, four_point=four_point, four_point_qs=four_point_qs, four_point_truncated=four_point_truncated)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("nrg", "nrginit", "mpvertex", "exact-vertex"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    args = parser.parse_args()
    programs = argparse.Namespace(nrg=args.nrg.resolve(), nrginit=args.nrginit.resolve(), mpvertex=args.mpvertex.resolve(),
                                  exact_vertex=args.exact_vertex.resolve())
    for name in args.cases or CASES:
        CASES[name](args.work_root.resolve() / name, programs)
    print("mpnrg vertex: OK")


if __name__ == "__main__":
    main()
