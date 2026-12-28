#!/usr/bin/env python3
"""MPI ranks and mpnrg_cache in mpnrg=psf runs (docs/docs/mpnrg.md, docs/docs/parallelism.md).

    check_ranks_cache.py NRG NRGINIT NRG_MPVERTEX WORK_DIRECTORY H5DIFF MPIEXEC [ARGUMENTS ...] NUMPROC_FLAG

A short truncated SIAM chain with PSFs of up to four operators, mostly with symtype=QSZ.

1. psf.h5 of runs with 2 and 3 ranks, with a tight memory limit and with a cache has the same numbers, bit for bit, as that of a serial run
   without a cache. The same holds for a snapshot written with 2 ranks.
2. The cache is used by later runs. Entries that are damaged, or that are under the name of another function, are reported and calculated
   again. Entries of another snapshot or grid are not used.
3. A failure ends a run with several ranks with the message, and without psf.h5.
4. The same as 1 for symtype=QS, where requested functions are sums of several calculated ones. Entries written with one symmetry type
   are not used with the other.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

PARAM = dict(symtype="QSZ", model="SIAM", variant="MAGFIELDEPS", Ninit=0, Nmax=7, Lambda=3, band="flat", discretization="Z", tri="old",
             keepenergy=-1, keep=30, T=0.05, ops="A_d")
EXTRA = dict(eps=-0.17, U=0.7, Gamma=0.08, B=0.1)


def write_param(directory, param):
    directory.mkdir(parents=True)
    text = "[param]\n" + "".join(f"{k}={v}\n" for k, v in param.items())
    extra = {k: v for k, v in EXTRA.items() if k != "B"} if param["symtype"] == "QS" else EXTRA # QS has no magnetic field
    (directory / "param").write_text(text + "\n[extra]\n" + "".join(f"{k}={v}\n" for k, v in extra.items()))


def run(command, directory, error=None):
    result = subprocess.run([str(c) for c in command], cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            timeout=200)
    (directory / "log").write_text(result.stdout)
    if error is None:
        assert result.returncode == 0, f"{directory}:\n{result.stdout[-3000:]}"
    else:
        assert result.returncode != 0 and error in result.stdout, f"{directory}: expected [{error}]\n{result.stdout[-3000:]}"
        assert not (directory / "DONE").exists() and not (directory / "psf.h5").exists(), directory
    return result.stdout


def main():
    nrg, nrginit, mpvertex, work = (Path(s).resolve() for s in sys.argv[1:5])
    h5diff, mpiexec = sys.argv[5], sys.argv[6:]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    write_param(work / "init", PARAM)
    run([nrginit], work / "init")
    data = work / "init" / "data"
    run([mpvertex, "--request", "request", "--operators", "4", "--spins", "uudd"], work)
    requests = [line for line in (work / "request").read_text().splitlines() if line.split("#")[0].strip()]
    large = sum(len(line.split("#")[0].split()) > 2 for line in requests)

    def snapshot(name, ranks, data=data, **settings):
        directory = work / name
        write_param(directory, dict(PARAM, mpnrg="snapshot", resume="true", **settings))
        shutil.copy(data, directory)
        run(([*mpiexec, ranks] if ranks else []) + [nrg, "--checkpoint-dir", "ckpt"], directory)

    def psf(name, ranks=0, source="snapshot", error=None, **settings):
        directory = work / name
        param = dict(PARAM, mpnrg="psf", mpnrg_snapshot=f"../{source}/ckpt", mpnrg_request="../request", mpnrg_bins=1) | settings
        write_param(directory, param)
        shutil.copy(data, directory)
        log = run(([*mpiexec, ranks] if ranks else []) + [nrg], directory, error)
        assert not (directory / "psf.h5.parts").exists() or error, directory
        return log

    def same(name, reference="serial"):
        for group in ("/psf", "/grid", "/operators", "/meta"):
            result = subprocess.run([h5diff, work / reference / "psf.h5", work / name / "psf.h5", group, group], stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            assert result.returncode == 0 and not result.stdout.strip(), f"{name} differs from {reference} in {group}:\n{result.stdout[:2000]}"

    def cached(log):
        found = re.search(r"^mpnrg: (\d+) of (\d+) functions of three and four operators are in ", log, flags=re.M)
        assert found, log
        return int(found[1])

    snapshot("snapshot", 0)
    total = re.search(r"^mpnrg: (\d+) functions of three and four operators in ", psf("serial"), flags=re.M)
    assert total and int(total[1]) <= large
    total = int(total[1])

    for ranks in (2, 3):
        log = psf(f"ranks{ranks}", ranks)
        assert len(re.findall(r"^mpnrg: MPI rank \d+: \d+ functions", log, flags=re.M)) == ranks, log
        same(f"ranks{ranks}")
    log = psf("passes", 3, mpnrg_memory=0.001)
    assert re.search(r"in ([2-9]|\d\d+) passes", log), log
    same("passes")
    snapshot("snapshot_ranks", 2)
    psf("other_serial", source="snapshot_ranks")
    psf("other_ranks", 2, source="snapshot_ranks")
    same("other_ranks", "other_serial")

    cache = work / "cache"
    for name, ranks, expected in (("fill", 0, 0), ("hit", 0, total), ("hit_ranks", 3, total)):
        assert cached(psf(name, ranks, mpnrg_cache="../cache")) == expected, name
        same(name)
    entries = sorted(cache.glob("*.psf"))
    assert len(entries) == total and not list(cache.glob("*.tmp-*"))
    # One entry damaged, one truncated, one with the contents of another function
    contents = bytearray(entries[0].read_bytes())
    contents[-20] ^= 1
    entries[0].write_bytes(contents)
    entries[1].write_bytes(entries[1].read_bytes()[:-8])
    shutil.copy(entries[3], entries[2])
    log = psf("damaged", 2, mpnrg_cache="../cache")
    assert cached(log) == total - 3, log
    for message in ("its checksum is wrong", "it is truncated or damaged", "it belongs to another calculation"):
        assert message in log, log
    same("damaged")
    assert cached(psf("repaired", mpnrg_cache="../cache")) == total
    # Some functions calculated before, the rest now
    for entry in entries[::2]:
        entry.unlink()
    assert cached(psf("partly", 2, mpnrg_cache="../cache")) == total - len(entries[::2])
    same("partly")
    assert cached(psf("other_grid", mpnrg_cache="../cache", mpnrg_bins=2)) == 0
    snapshot("snapshot_keep", 0, keep=25)
    write = dict(mpnrg_cache="../cache", keep=25)
    assert cached(psf("other_snapshot", source="snapshot_keep", **write)) == 0

    # Functions of one and two operators only, and exact poles of a chain without truncation: calculated by rank 0
    (work / "two_point").write_text("d_up ddag_up\nddag_up d_up\nn_up\n")
    psf("two_serial", mpnrg_request="../two_point")
    psf("two_ranks", 2, mpnrg_request="../two_point")
    same("two_ranks", "two_serial")
    (work / "poles_request").write_text("d_up ddag_up\nd_up ddag_up n_down\n")
    short = dict(Nmax=2, keep=1000)
    write_param(work / "init_short", dict(PARAM, **short))
    run([nrginit], work / "init_short")
    short_data = work / "init_short" / "data"
    snapshot("snapshot_short", 0, data=short_data, **short)
    poles = dict(mpnrg_request="../poles_request", mpnrg_poles="true", **short)
    for name, ranks in (("poles_serial", 0), ("poles_ranks", 2)):
        directory = work / name
        write_param(directory, dict(PARAM, mpnrg="psf", mpnrg_snapshot="../snapshot_short/ckpt", **poles))
        shutil.copy(short_data, directory)
        run(([*mpiexec, ranks] if ranks else []) + [nrg], directory)
    result = subprocess.run([h5diff, work / "poles_serial" / "psf.h5", work / "poles_ranks" / "psf.h5", "/psf", "/psf"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert result.returncode == 0 and not result.stdout.strip(), result.stdout[:2000]

    psf("too_little_memory", 3, mpnrg_memory=1e-6, error="GB of memory")
    psf("no_snapshot", 2, source="nowhere", error="is not a complete snapshot")
    qs = dict(symtype="QS", variant="EPS")
    write_param(work / "init_qs", PARAM | qs)
    run([nrginit], work / "init_qs")
    qs_data = work / "init_qs" / "data"
    snapshot("snapshot_qs", 0, data=qs_data, **qs)

    def psf_qs(name, ranks=0, **settings):
        directory = work / name
        param = dict(PARAM, mpnrg="psf", mpnrg_snapshot="../snapshot_qs/ckpt", mpnrg_request="../request", mpnrg_bins=1) | qs | settings
        write_param(directory, param)
        shutil.copy(qs_data, directory)
        return run(([*mpiexec, ranks] if ranks else []) + [nrg], directory)

    psf_qs("qs_serial")
    for ranks in (2, 3):
        psf_qs(f"qs_ranks{ranks}", ranks)
        same(f"qs_ranks{ranks}", "qs_serial")
    assert re.search(r"in ([2-9]|\d\d+) passes", psf_qs("qs_passes", 3, mpnrg_memory=0.001))
    same("qs_passes", "qs_serial")
    # The cache holds the entries of the QSZ runs above.
    log = psf_qs("qs_fill", 2, mpnrg_cache="../cache")
    assert cached(log) == 0, log
    same("qs_fill", "qs_serial")
    for name, ranks in (("qs_hit", 0), ("qs_hit_ranks", 3)):
        log = psf_qs(name, ranks, mpnrg_cache="../cache")
        found = re.search(r"^mpnrg: (\d+) of (\d+) functions of three and four operators are in ", log, flags=re.M)
        assert found and found[1] == found[2] != "0", log
        same(name, "qs_serial")
    # The same model without magnetic field with QSZ: nothing is taken from the entries of the QS runs.
    EXTRA["B"] = 0
    write_param(work / "init_zero_field", PARAM)
    run([nrginit], work / "init_zero_field")
    zero_data = work / "init_zero_field" / "data"
    snapshot("snapshot_zero_field", 0, data=zero_data)
    assert cached(psf_qs("qs_fill_alone", mpnrg_cache="../cache_qs")) == 0
    directory = work / "qsz_after_qs"
    write_param(directory, dict(PARAM, mpnrg="psf", mpnrg_snapshot="../snapshot_zero_field/ckpt", mpnrg_request="../request", mpnrg_bins=1,
                                mpnrg_cache="../cache_qs"))
    shutil.copy(zero_data, directory)
    assert cached(run([nrg], directory)) == 0
    print("mpnrg ranks and cache: OK")


if __name__ == "__main__":
    main()
