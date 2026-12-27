"""Write a reference file for an Anderson impurity on a short Wilson chain.

From the repository root:

    PYTHONPATH=test/scientific python3 -B -m mpnrg_oracle out.npz --keep 12 \\
        --psf d_up ddag_up --psf d_up ddag_up d_dn ddag_dn
"""

from __future__ import annotations

import argparse

from .binning import LogGrid
from .lehmann import binned_lehmann
from .reference import write_reference
from .siam import Siam, dense_chain, diagonalize, iterative_diagonalization


def main() -> None:
    parser = argparse.ArgumentParser(prog="mpnrg_oracle", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output")
    parser.add_argument("--psf", nargs="+", action="append", required=True, metavar="OPERATOR",
                        help="2 to 4 names out of d, ddag, n, q, qdag with suffix _up or _dn, or contacts such as {q_up,ddag_dn}")
    parser.add_argument("--epsilon-d", type=float, default=-0.3)
    parser.add_argument("--U", type=float, default=0.8)
    parser.add_argument("--V", type=complex, default=0.25)
    parser.add_argument("--B", type=float, default=0.0)
    parser.add_argument("--b", type=complex, default=0.0, help="transverse field, b d_up^dagger d_dn + h.c.")
    parser.add_argument("--zeta", type=float, nargs="+", default=[0.05, -0.02, 0.01])
    parser.add_argument("--t", type=complex, nargs="*", default=[0.35, 0.15])
    parser.add_argument("--T", type=float, default=0.05)
    parser.add_argument("--keep", type=int, default=None, help="states per shell; default: all")
    parser.add_argument("--n-dec", type=int, default=4)
    parser.add_argument("--eps-min", type=float, default=2.5e-3)
    parser.add_argument("--eps-max", type=float, default=5.0)
    parser.add_argument("--zero-tol", type=float, default=1e-10)
    parser.add_argument("--ed", action="store_true", help="add the exact Lehmann sums (4-point: up to about 3 bath sites)")
    parser.add_argument("--sectors", action="store_true", help="add the contribution of every shell and sector")
    args = parser.parse_args()
    model = Siam(args.epsilon_d, args.U, args.V, tuple(args.zeta), tuple(args.t), args.T, args.B, args.b)
    grid = LogGrid(args.n_dec, args.eps_min, args.eps_max, args.zero_tol)
    structure = iterative_diagonalization(model, args.keep)
    for operators in args.psf:
        if not 2 <= len(operators) <= 4 or not set(operators) <= set(structure.operators):
            parser.error(f"--psf {' '.join(operators)}: need 2 to 4 of {' '.join(structure.operators)}")
    exact = None
    if args.ed:
        energies, vectors = diagonalize(dense_chain(model))
        exact = []
        for operators in args.psf:
            matrices = [vectors.conj().T @ structure.in_product_basis(name) @ vectors for name in operators]
            exact.append(binned_lehmann(energies, structure.beta, matrices, grid))
    settings = {name: str(value) for name, value in vars(args).items() if name not in ("output", "psf")}
    write_reference(args.output, structure, grid, args.psf, ed=exact, sectors=args.sectors, model=settings)


if __name__ == "__main__":
    main()
