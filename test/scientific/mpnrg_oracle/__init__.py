"""Dense reference implementation of the shell-diagonal multipoint NRG expansion.

S.-S. B. Lee, F. B. Kugler, J. von Delft, PRX 11, 041007 (2021), arXiv:2101.00708,
Eqs. (56)-(71). Equation numbers in this package refer to that paper.

shells.py     abstract shell structure (energies, K/D split, isometries, seed operators)
siam.py       generator: Anderson impurity on a short Wilson chain, and its exact Hamiltonian
density.py    full density matrix, by backward recursion and in the full Hilbert space
binning.py    logarithmic grid, and the unbinned (exact-pole) alternative
expansion.py  the shell-diagonal expansion for 2-, 3- and 4-point PSFs
lehmann.py    exact Lehmann sum
fullspace.py  second evaluation of the expansion with full-space projectors (for tests)
reference.py  reference files; command line in __main__.py
"""
