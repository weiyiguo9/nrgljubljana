// Traces over one shell of the expansion of partial spectral functions (PSFs) over the complete basis of discarded states,
// S.-S. B. Lee, F. B. Kugler and J. von Delft, Phys. Rev. X 11, 041007 (2021), Sec. V.
//
// S[A,B](eps) = sum_N sum_{XY = DD, DK, KD} sum_{s in X, t in Y} (rho_X A_XY)_st (B_YX)_ts delta(eps - (E_t - E_s))
//
// rho A is formed first, and the energy is relative to the row index of rho. This matters in the sector KD, because the
// reduced density matrix of the kept states is not diagonal. KK is the sum over the later shells.
//
// The functions know nothing about the origin of the operators and about earlier shells. A refinement of a sector of a PSF
// with more operators is thus the same sum restricted to the shells after n: the operators, possibly composites sliced in
// the other frequencies, enter between the kept states of shell n through Replay::insert_kept(), and the sink adds the
// frequencies of the slice. rho A can be used for all slices of B.

#ifndef _mpnrg_two_point_hpp_
#define _mpnrg_two_point_hpp_

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "types.hpp"
#include "snapshot.hpp"

namespace NRG::mpnrg {

// Weights in the full density matrix of all states of a subspace, summed over the later sites; 0 for the kept states.
template<scalar S> [[nodiscard]] std::vector<double> discarded_weights(const ShellData<S> &shell, const Invar &I) {
  if (!shell.last) return shell.discarded.at(I);
  const auto &rho = shell.rho.at(I); // diagonal, all states are discarded
  std::vector<double> weights;
  weights.reserve(size1(rho));
  for (const auto i : range0(size1(rho))) weights.push_back(std::real(rho(i, i)));
  return weights;
}

// Contribution of one shell to the expectation value Tr[rho O]. O is given between all states of the shell.
template<scalar S> [[nodiscard]] S shell_expectation(const ShellData<S> &shell, const TransferOperator<S> &op) {
  S sum{};
  if (op.transfer() != Transfer{}) return sum;
  for (const auto &[I, eig] : shell.diag)
    if (const auto *matrix = op.find(I)) {
      const auto weights = discarded_weights(shell, I);
      for (const auto s : eig.Drange()) sum += weights[s] * (*matrix)(s, s);
    }
  return sum;
}

// rho A between all states of the shell, without the sector KK, which is left zero. A is given between all states.
template<scalar S> [[nodiscard]] TransferOperator<S> density_times(const ShellData<S> &shell, const TransferOperator<S> &A) {
  TransferOperator<S> result(A.transfer(), A.parity());
  for (const auto &[sectors, matrix] : A.blocks()) {
    const auto &[bra, ket] = sectors;
    const auto &eig_bra = shell.diag.at(bra), &eig_ket = shell.diag.at(ket);
    const std::size_t rows = eig_bra.getnrall(), columns = eig_ket.getnrall();
    if (size1(matrix) != rows || size2(matrix) != columns)
      throw std::invalid_argument(fmt::format("mpnrg: operator block ({}) ({}) is not in the basis of all states of shell {}.", bra.str(), ket.str(), shell.N));
    const std::size_t kept_bra = eig_bra.Krange().size(), kept_ket = eig_ket.Krange().size();
    auto product = zero_matrix<S>(rows, columns);
    if (kept_bra && kept_ket < columns)
      product.block(0, kept_ket, kept_bra, columns - kept_ket).noalias() =
        shell.rho.at(bra) * matrix.block(0, kept_ket, kept_bra, columns - kept_ket);
    const auto weights = discarded_weights(shell, bra);
    for (const auto s : eig_bra.Drange()) product.row(s) = weights[s] * matrix.row(s);
    result.add(ket, std::move(product));
  }
  return result;
}

// Contribution of one shell to S[A,B]: calls add(eps, weight) for all peaks with a nonzero weight. rho_A is the result of
// density_times(shell, A), B is given between all states of the shell.
template<scalar S, typename Add> void shell_two_point(const ShellData<S> &shell, const TransferOperator<S> &rho_A, const TransferOperator<S> &B, Add &&add) {
  if (rho_A.transfer() + B.transfer() != Transfer{}) return; // vanishes by symmetry
  for (const auto &[sectors, left] : rho_A.blocks()) {
    const auto &[bra, ket] = sectors;
    const auto *right = B.find(bra); // <ket|B|bra>
    if (!right) continue;
    if (size1(*right) != size2(left) || size2(*right) != size1(left))
      throw std::invalid_argument(fmt::format("mpnrg: operator block ({}) ({}) is not in the basis of all states of shell {}.", ket.str(), bra.str(), shell.N));
    const auto &E_bra = shell.diag.at(bra).values, &E_ket = shell.diag.at(ket).values;
    const Matrix_traits<S> products = left.cwiseProduct(right->transpose());
    for (const auto s : range0(size1(products)))
      for (const auto t : range0(size2(products))) // zero in the sector KK
        if (const S weight = products(s, t); weight != S{}) add(E_ket.abs_zero(t) - E_bra.abs_zero(s), weight);
  }
}

} // namespace NRG::mpnrg

#endif
