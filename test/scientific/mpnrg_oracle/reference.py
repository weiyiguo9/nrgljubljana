"""Reference files (NPZ, no pickled objects) with a shell structure and its binned PSFs.

    metadata                  JSON: format, beta, number of shells, operator names and parities,
                              grid parameters, operator tuples, free-form "model" entry
    shell<n>/energies         absolute energies [s]
    shell<n>/kept             mask [s]
    shell<n>/isometry         <i, a | s> as [i, a, s]; i = kept states of shell n-1 in their order
    shell<n>/site_sign        sign [a] for fermion-odd operators
    shell<n>/rho              reduced density matrix [s, s'], KK and DD
    operator<k>               seed matrix of operator k of the metadata
    grid                      eps[b] at index b + M
    psf<p>, clamped<p>        PSF p at [b1 + M, b2 + M, ...]; weight clamped on each axis
    ed<p>                     exact Lehmann sum on the same grid (optional)
    sector<p>/<n>/<XX..>      part of PSF p from this outermost shell and sector (optional)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .binning import Histogram, LogGrid
from .density import reduced_density_matrices
from .expansion import binned_psf, binned_psf_by_sector
from .shells import SeedOperator, Shell, ShellStructure

FORMAT = "mpnrg-oracle-1"


def write_reference(path: Path | str, structure: ShellStructure, grid: LogGrid, tuples: Sequence[Sequence[str]], *,
                    ed: Sequence[Histogram] | None = None, sectors: bool = False, model: dict | None = None) -> None:
    names = list(structure.operators)
    metadata = {
        "format": FORMAT, "beta": structure.beta, "shells": len(structure.shells), "grid": asdict(grid) | {"M": grid.M},
        "operators": [{"name": name, "odd": structure.operators[name].odd} for name in names],
        "psf": [list(operators) for operators in tuples], "model": model or {},
    }
    arrays: dict[str, np.ndarray] = {"metadata": np.array(json.dumps(metadata)), "grid": grid.points}
    for n, (shell, rho) in enumerate(zip(structure.shells, reduced_density_matrices(structure))):
        for name in ("energies", "kept", "isometry", "site_sign"):
            arrays[f"shell{n}/{name}"] = getattr(shell, name)
        arrays[f"shell{n}/rho"] = rho
    for k, name in enumerate(names):
        arrays[f"operator{k}"] = structure.operators[name].matrix
    for p, operators in enumerate(tuples):
        result = binned_psf(structure, operators, grid)
        arrays[f"psf{p}"], arrays[f"clamped{p}"] = result.values, result.clamped
        if ed is not None:
            arrays[f"ed{p}"] = ed[p].values
        if sectors:
            for (n, sector), part in binned_psf_by_sector(structure, operators, grid).items():
                arrays[f"sector{p}/{n}/{sector}"] = part.values
    np.savez_compressed(path, **arrays)


def read_reference(path: Path | str) -> tuple[ShellStructure, LogGrid, dict[tuple[str, ...], np.ndarray]]:
    """Shell structure, grid and binned PSFs of a file written by write_reference."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata"]))
        if metadata["format"] != FORMAT:
            raise ValueError(f"{path}: format {metadata['format']}, expected {FORMAT}")
        shells = tuple(Shell(*(data[f"shell{n}/{name}"] for name in ("energies", "kept", "isometry", "site_sign")))
                       for n in range(metadata["shells"]))
        operators = {op["name"]: SeedOperator(data[f"operator{k}"], op["odd"]) for k, op in enumerate(metadata["operators"])}
        grid = LogGrid(**{key: value for key, value in metadata["grid"].items() if key != "M"})
        psf = {tuple(names): data[f"psf{p}"] for p, names in enumerate(metadata["psf"])}
    return ShellStructure(metadata["beta"], shells, operators), grid, psf
