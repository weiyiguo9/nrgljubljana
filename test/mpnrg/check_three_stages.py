#!/usr/bin/env python3
"""Regression test of the three stages of multipoint NRG: nrg with mpnrg=snapshot, nrg with mpnrg=psf, and nrg-mpvertex.

    check_three_stages.py NRG NRGINIT NRG_MPVERTEX WORK_DIRECTORY

A truncated QSZ SIAM in a magnetic field for two values of z. nrg calculates the list of PSFs that nrg-mpvertex --request
writes, and nrg-mpvertex merges the two files. It accepts them only if the list is complete and the PSFs satisfy the sum
rules of d and q. The default frequency grids of the two z must end at different points, as they do in production runs.
Then the same with PSFs of up to four operators on a coarse grid, divided between two files, for one component of the vertex,
and once more for a weak interaction: q is proportional to U, and the small weights of the PSFs of several q must be stored too.

test/scientific/validate_mpnrg_vertex.py checks the numbers in mpvertex.h5.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, Nmax=7, Lambda=3, band="flat", discretization="Z", tri="old",
             keepenergy=-1, keep=30, T=0.05, ops="A_d")
EXTRA = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)
TWISTS = (0.5, 1.0)


def write_param(directory, param, extra=EXTRA):
    directory.mkdir(parents=True)
    text = "[param]\n" + "".join(f"{k}={v}\n" for k, v in param.items())
    (directory / "param").write_text(text + "\n[extra]\n" + "".join(f"{k}={v}\n" for k, v in extra.items()))


def run(command, directory):
    result = subprocess.run([str(c) for c in command], cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (directory / "log").write_text(result.stdout)
    assert result.returncode == 0, f"{directory}:\n{result.stdout[-3000:]}"
    return result.stdout


def main():
    nrg, nrginit, mpvertex, work = (Path(s).resolve() for s in sys.argv[1:5])
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    run([mpvertex, "--request", "psf.request"], work)
    requests = [line for line in (work / "psf.request").read_text().splitlines() if line.split("#")[0].strip()]

    grid_points = []
    for z in TWISTS:
        root, param = work / f"z{z}", dict(PARAM, z=z)
        write_param(root / "init", param)
        run([nrginit], root / "init")
        stages = dict(snapshot=dict(mpnrg="snapshot", resume="true"),
                      psf=dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="../../psf.request"))
        logs = {}
        for name, settings in stages.items():
            write_param(root / name, dict(param, **settings))
            shutil.copy(root / "init" / "data", root / name)
            logs[name] = run([nrg] + (["--checkpoint-dir", "ckpt"] if name == "snapshot" else []), root / name)
            assert (root / name / "DONE").exists()
        assert len(re.findall(r"^  \S.*: weight \S+, ", logs["psf"], flags=re.M)) == len(requests), "one PSF for each line of the request"
        grid = re.search(r"^mpnrg: grid with 16 bins per decade from \S+ to \S+, (\d+) points$", logs["psf"], flags=re.M)
        assert grid, logs["psf"]
        grid_points.append(int(grid[1]))
    assert grid_points[0] != grid_points[1], f"the grids of the two z must differ in length for this test: {grid_points}"

    files = [work / f"z{z}" / "psf" / "psf.h5" for z in TWISTS]
    for merge in ("averaged", "per-z"):
        directory = work / merge
        directory.mkdir()
        log = run([mpvertex, "--merge", merge, *files], directory)
        summary = re.search(r"^nrg-mpvertex: 2 values of z, sum rules fulfilled to (\S+), output in mpvertex.h5$", log, flags=re.M)
        assert summary and float(summary[1]) < 1e-10, log
        assert "warning" not in log, log
        assert (directory / "mpvertex.h5").stat().st_size > 0
    # Complete vertex, for one z
    root, param = work / f"z{TWISTS[0]}", dict(PARAM, z=TWISTS[0], mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="request", mpnrg_bins=2)
    run([mpvertex, "--request", "large.request", "--operators", "4", "--spins", "uudd"], work)
    requests = [line.split() for line in (work / "large.request").read_text().splitlines() if line.split("#")[0].strip()]
    assert [sum(len(names) == n for names in requests) for n in (1, 2, 3, 4)] == [2, 22, 144, 384]
    files = []
    for part in range(2):
        write_param(root / f"part{part}", param)
        (root / f"part{part}" / "request").write_text("".join(" ".join(names) + "\n" for names in requests[part::2]))
        shutil.copy(root / "init" / "data", root / f"part{part}")
        run([nrg], root / f"part{part}")
        files.append(root / f"part{part}" / "psf.h5")
    log = run([mpvertex, "--formalism", "matsubara", "--spins", "uudd", "--matsubara-nu=-1,0", "--matsubara-transfer", "0,1", *files], work)
    summary = re.search(r"^nrg-mpvertex: 1 value of z, sum rules fulfilled to (\S+), output in mpvertex.h5$", log, flags=re.M)
    assert summary and float(summary[1]) < 1e-10, log
    assert "vertex: bare + K1 + K2 + K2_prime + core for the spins up,up,down,down" in log, log
    # The same for an interaction that is smaller by the factor 1000: nrg-mpvertex compares the sum of the stored weights with the total weight
    weak, extra = work / "weak", dict(eps=-0.00017, U=0.0007, Gamma=0.08, B=0.1)
    param = dict(PARAM, z=TWISTS[0])
    write_param(weak / "init", param, extra)
    run([nrginit], weak / "init")
    for name, settings in dict(snapshot=dict(mpnrg="snapshot", resume="true"),
                               psf=dict(mpnrg="psf", mpnrg_snapshot="../snapshot/ckpt", mpnrg_request="../../large.request", mpnrg_bins=2)).items():
        write_param(weak / name, dict(param, **settings), extra)
        shutil.copy(weak / "init" / "data", weak / name)
        run([nrg] + (["--checkpoint-dir", "ckpt"] if name == "snapshot" else []), weak / name)
    log = run([mpvertex, "--formalism", "matsubara", "--spins", "uudd", "--matsubara-nu=-1,0", weak / "psf" / "psf.h5"], weak)
    assert "vertex: bare + K1 + K2 + K2_prime + core for the spins up,up,down,down" in log, log
    print("mpnrg three stages: OK")


if __name__ == "__main__":
    main()
