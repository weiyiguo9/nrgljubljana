#!/usr/bin/env python3
"""Two-stage runs for multipoint NRG (docs/docs/mpnrg.md): mpnrg=snapshot, then mpnrg=psf.

Usage: check_snapshot.py NRG NRGINIT WORKDIR

A truncated QSZ SIAM in a magnetic field, with real and with complex matrix elements.

1. The snapshot run needs no FDM setting. It writes the same thermodynamics (tdfdm) as an ordinary FDM run,
   and it leaves the files of all shells in the checkpoint directory, also if spectra are calculated.
2. The mpnrg=psf run performs no sweep, passes the consistency checks of the solver, and writes psf.h5 and DONE. The solver
   itself stops if a sum rule is violated; test/scientific/validate_mpnrg_psf.py checks the numbers.
3. The mpnrg=psf run stops if data, a physical parameter, the scalar type or any file does not belong to the
   snapshot, if the snapshot is not complete, or if the request or the operators in data are not valid.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

NMAX = 7
PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, Nmax=NMAX, Lambda=3, z=0.8, band="flat",
             discretization="Z", tri="old", keepenergy=4, keepmin=20, keep=60, T=0.05, ops="n_d A_d")
EXTRA = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)
STAGE1 = dict(mpnrg="snapshot", resume="true")
STAGE2 = dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="request")
REQUEST = """# name of one PSF per line
d_up ddag_up
ddag_up d_up   # the other order
contact:q_up,ddag_down contact:qdag_up,d_down
contact:q_up,d_down contact:qdag_up,ddag_down
n_up n_up
n_up
"""
LARGE_REQUEST = """d_up ddag_up n_down
d_up ddag_up d_down ddag_down
"""
# The hybridization has a complex phase, so that the eigenvectors are complex.
COMPLEX_MODEL = """def1ch[1];
Hc = gammaPolCh[1] Sum[(1 + I)/Sqrt[2] nc[f[CR, 0, s], d[AN, s]] + (1 - I)/Sqrt[2] nc[d[CR, s], f[AN, 0, s]], {s, {DO, UP}}];
H = eps number[d[]] + U hubbard[d[]] + B spinz[d[]] + Hc;
"""


def write_param(directory, param, extra):
    directory.mkdir(parents=True)
    text = "[param]\n" + "".join(f"{k}={v}\n" for k, v in param.items())
    (directory / "param").write_text(text + "\n[extra]\n" + "".join(f"{k}={v}\n" for k, v in extra.items()))


def run(command, directory, error=None):
    result = subprocess.run([str(c) for c in command], cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (directory / "log").write_text(result.stdout)
    done = (directory / "DONE").exists()
    if error is None:
        assert result.returncode == 0, f"{directory}:\n{result.stdout[-3000:]}"
    else:
        assert result.returncode != 0 and not done and error in result.stdout, f"{directory}: expected [{error}]\n{result.stdout[-3000:]}"
    return result.stdout


def values(path):
    rows = [[float(x) for x in line.split()] for line in path.read_text().splitlines() if not line.startswith("#")]
    assert rows, path
    return rows


def main():
    nrg, nrginit, work = (Path(s).resolve() for s in sys.argv[1:4])
    shutil.rmtree(work, ignore_errors=True)

    def initialize(directory, param, extra):
        write_param(directory, param, extra)
        if param.get("model") == "phase.m":
            (directory / "phase.m").write_text(COMPLEX_MODEL)
        run([nrginit], directory)
        return directory / "data"

    def solve(directory, param, data, checkpoint=None, error=None, request=REQUEST + LARGE_REQUEST):
        write_param(directory, param, EXTRA)
        if param.get("mpnrg") == "psf" and request:
            (directory / "request").write_text(request)
        shutil.copy(data, directory / "data")
        log = run([nrg] + (["--checkpoint-dir", checkpoint] if checkpoint else []), directory, error)
        assert error or (directory / "DONE").exists()
        return log

    expected_files = {".nrg.lock", "mpnrg_manifest"} | {f"{name}{n}" for name in ("unitary", "rhofdm") for n in range(NMAX)}

    cases = dict(real=PARAM, complex=dict(PARAM, model="phase.m", variant="", options="COMPLEX"))
    for name, param in cases.items():
        root = work / name
        data = initialize(root / "init", param, EXTRA)
        assert ("# COMPLEX" in data.read_text()) == (name == "complex")

        solve(root / "fdm", dict(param, fdm="true", specd="A_d-A_d-u A_d-A_d-d"), data)
        log = solve(root / "snapshot", dict(param, **STAGE1), data, "ckpt")
        snapshot = root / "snapshot" / "ckpt"
        assert {p.name for p in snapshot.iterdir()} == expected_files, sorted(p.name for p in snapshot.iterdir())
        assert "[DM] Iteration" not in log, "nothing requests the second sweep"
        for a, b in zip(values(root / "fdm" / "tdfdm")[0], values(root / "snapshot" / "tdfdm")[0]):
            assert abs(a - b) <= 1e-12 * abs(a), "tdfdm differs from that of an FDM run"
        manifest = (snapshot / "mpnrg_manifest").read_text()
        shells = [[float(x) for x in line.split()[1:]] for line in manifest.splitlines() if line.startswith("shell ")]
        weights = [s[3] for s in shells]
        assert len(shells) == NMAX and abs(sum(weights) - 1) < 1e-12
        assert sum(w > 1e-3 for w in weights[:-1]) >= 2, f"the case must have weights in discarded states of several shells: {weights}"
        print(f"{name}: weights of the shells", " ".join(f"{w:.4f}" for w in weights))

        # The second sweep runs if a spectrum is requested, gives the usual spectrum, and removes no file.
        log = solve(root / "spectra", dict(param, **STAGE1, fdm="true", specd="A_d-A_d-u A_d-A_d-d", removefiles="true"), data, "ckpt")
        assert "[DM] Iteration" in log
        assert {p.name for p in (root / "spectra" / "ckpt").iterdir()} == expected_files
        for spin in "ud":
            fn = f"spec_FDM_dens_A_d-A_d-{spin}.dat"
            assert values(root / "fdm" / fn) == values(root / "spectra" / fn), fn

        log = solve(root / "psf", dict(param, **STAGE2), data)
        assert f"is consistent, shells 0 to {NMAX - 1}" in log and "Iteration" not in log
        outputs = {p.name for p in (root / "psf").iterdir()} - {"param", "data", "request", "log", "DONE"}
        assert outputs == {"psf.h5"}, f"unexpected files {outputs}"
        assert "with U=0.7 (determined from data)" in log
        weights = [complex(w.replace("i", "j")) for w in re.findall(r"^  \S.*: weight (\S+), ", log, flags=re.M)]
        assert len(weights) == 8 and abs(weights[0] + weights[1] - 1) < 1e-10 and abs(weights[1] - weights[5]) < 1e-10, weights
        assert "2 functions of three and four operators in 1 pass: about" in log, "the estimate of memory and work"
        assert "WARNING: weight" not in log
        log = solve(root / "psf_verify", dict(param, **STAGE2, mpnrg_verify="true"), data)
        assert "mpnrg: snapshot verified" in log
        log = solve(root / "psf_grid", dict(param, **STAGE2, mpnrg_emax=0.3, mpnrg_bins=4, mpnrg_emin=0.01, mpnrg_output="low.h5"), data)
        assert "WARNING: weight" in log and "beyond mpnrg_emax=0.3" in log and (root / "psf_grid" / "low.h5").exists()
        solve(root / "psf_poles", dict(param, **STAGE2, mpnrg_poles="true"), data, request=REQUEST)
        assert {p.name for p in snapshot.iterdir()} == expected_files, "the snapshot must not change"

    root, param = work / "real", PARAM
    data, snapshot = root / "init" / "data", root / "snapshot" / "ckpt"

    # Repeating the snapshot run reuses the checkpoints and writes the manifest again.
    old = (snapshot / "mpnrg_manifest").read_text()
    (root / "snapshot" / "DONE").unlink()
    log = run([nrg, "--checkpoint-dir", "ckpt"], root / "snapshot")
    assert "Loading checkpoint for iteration 0" in log
    new = (snapshot / "mpnrg_manifest").read_text()
    for a, b in zip(old.split(), new.split(), strict=True):
        assert a == b or abs(float(a) - float(b)) <= 1e-12 * abs(float(a)), (a, b)

    # Snapshot run without the required directory
    solve(root / "no_directory", dict(param, mpnrg="snapshot"), data, error="mpnrg=snapshot requires a persistent checkpoint directory")

    def rejected(label, error, settings=None, file=data, directory="../../snapshot/ckpt", request=REQUEST):
        stage2 = {**param, **STAGE2, "mpnrg_snapshot": directory, **(settings or {})}
        solve(root / "rejected" / label, stage2, file, error=error, request=request)

    other = initialize(root / "init_other", param, dict(EXTRA, U=0.71))
    rejected("data", "different data file", file=other)
    complex_data = work / "complex" / "init" / "data"
    rejected("complex", "different data file", file=complex_data)
    for key, value in dict(T=0.051, z=0.9, Lambda=3.1, keep=61, keepenergy=4.5, bandrescale=2, safeguard=1e-4, discretization="Y").items():
        rejected(key, f"{key} is [", {key: value})
    rejected("missing", "is not a complete snapshot", directory="../../nothing")
    rejected("no_manifest", "is not a complete snapshot", directory="../../../complex")

    rejected("no_request", "Can't open request", request=None)
    rejected("operator", "request, line 2: unknown operator d_dn", request="n_up\nd_dn ddag_dn\n")
    rejected("five", "at most four", request="n_up n_up n_up n_up n_up\n")
    rejected("poles", "exact energies only for chains without truncation", {"mpnrg_poles": "true"}, request=LARGE_REQUEST)
    rejected("memory", "Reduce mpnrg_bins, or increase mpnrg_memory", {"mpnrg_memory": 1e-5}, request=LARGE_REQUEST)
    assert not list((root / "rejected" / "memory").glob("psf.h5*")), "an unfinished file must not remain"
    rejected("output", "The directory of mpnrg_output=nowhere/psf.h5 does not exist", {"mpnrg_output": "nowhere/psf.h5"})
    rejected("no_A_d", "the doublet A_d is missing", file=initialize(root / "init_no_A_d", dict(param, ops="n_d"), EXTRA))
    rejected("steps", "mpnrg_snapshot requires mpnrg=psf", {"mpnrg": "snapshot"})

    def damaged(label, error, change):
        copy = root / f"damaged_{label}"
        shutil.copytree(snapshot, copy)
        change(copy)
        rejected(f"damaged_{label}", error, directory=f"../../damaged_{label}")

    # Files of another calculation, which differs only in T, and exchanged or missing files
    warm = dict(param, T=0.06)
    solve(root / "warm", dict(warm, **STAGE1), data, "ckpt")
    damaged("mixed", "belongs to a different calculation", lambda d: shutil.copy(root / "warm" / "ckpt" / "rhofdm2", d))
    damaged("mixed_unitary", "belongs to a different calculation", lambda d: shutil.copy(root / "warm" / "ckpt" / "unitary2", d))
    damaged("exchanged", "is incompatible with the current calculation", lambda d: shutil.copy(d / "rhofdm2", d / "rhofdm3"))
    damaged("exchanged_unitary", "contains iteration 2, expected 3", lambda d: shutil.copy(d / "unitary2", d / "unitary3"))
    damaged("no_rhofdm", "Can't open file", lambda d: (d / "rhofdm1").unlink())
    damaged("no_unitary", "Can't open file", lambda d: (d / "unitary5").unlink())

    # Files with a valid header whose numbers differ slightly from those of the snapshot, like those of a repeated calculation
    def change_number(name):
        def change(d):
            content = bytearray((d / name).read_bytes())
            content[len(content) // 2] ^= 1
            (d / name).write_bytes(content)
        return change
    damaged("other_unitary", "Inconsistent snapshot, shell 4: ", change_number("unitary4"))
    damaged("other_rhofdm", "Inconsistent snapshot, shell 4: ", change_number("rhofdm4"))

    def old_version(d):
        path = d / "mpnrg_manifest"
        path.write_text(path.read_text().replace("version 2", "version 1"))
    damaged("version", "Unsupported snapshot version 1", old_version)

    def change_weight(d):
        path = d / "mpnrg_manifest"
        path.write_text(re.sub(r"^(shell 3 \S+ \S+ \S+ )(\S+)", lambda m: m[1] + repr(1.01 * float(m[2])), path.read_text(), flags=re.M))
    damaged("wnfactor", "Inconsistent snapshot, shell 3: weight", change_weight)
    print("mismatched, damaged and incomplete snapshots are rejected")


if __name__ == "__main__":
    main()
