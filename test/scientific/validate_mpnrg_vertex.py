#!/usr/bin/env python3
"""Self-energy estimators of nrg-mpvertex from partial spectral functions that nrg calculates (mpnrg=psf).

    validate_mpnrg_vertex.py --nrg NRG --nrginit NRGINIT --mpvertex NRG_MPVERTEX --work-root DIR [CASE ...]

All three stages run for several z: mpnrg=snapshot, which also writes the FDM Matsubara function of A_d, mpnrg=psf with the
list of nrg-mpvertex --request, and nrg-mpvertex.

poles   Short chain with exact energies. G on Matsubara frequencies is the z-average of the FDM functions, to rounding.
kondo   Symmetric Anderson model below the Kondo temperature, default grid. G agrees with FDM up to the error of the bins.
        The Hartree term is U/2. The symmetric estimator has Re Sigma^R(0) = U/2 and Im Sigma^R <= 0 at all frequencies,
        and fulfils the Friedel sum rule pi Gamma A(0) = 1 with the hybridization of the flat band.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np

import h5text
from validate_mpnrg_psf import run, write_param

PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, band="flat", discretization="Z", tri="old", keepenergy=-1, ops="A_d")
SPINS = ("up", "down")
FREQUENCIES = 64  # positive Matsubara frequencies, the default of nrg-mpvertex


def calculate(root: Path, param: dict, extra: dict, twists: tuple, psf: dict, options: list, programs: argparse.Namespace) -> dict:
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    run([programs.mpvertex, "--request", "psf.request"], root)
    files = []
    for z in twists:
        base, param_z = root / f"z{z}", PARAM | param | dict(z=z)
        write_param(base / "init", param_z, extra)
        run([programs.nrginit], base / "init")
        stages = dict(snapshot=dict(mpnrg="snapshot", resume="true", fdmmats="true", mats=FREQUENCIES, specd="A_d-A_d-u A_d-A_d-d", prec_xy=17),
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


CASES = dict(poles=poles, kondo=kondo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("nrg", "nrginit", "mpvertex"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("cases", nargs="*", metavar="CASE", help=", ".join(CASES))
    args = parser.parse_args()
    programs = argparse.Namespace(nrg=args.nrg.resolve(), nrginit=args.nrginit.resolve(), mpvertex=args.mpvertex.resolve())
    for name in args.cases or CASES:
        CASES[name](args.work_root.resolve() / name, programs)
    print("mpnrg vertex: OK")


if __name__ == "__main__":
    main()
