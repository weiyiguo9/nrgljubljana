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

#include "../blas_gemm.hpp"
#include "types.hpp"
#include "snapshot.hpp"

namespace NRG::mpnrg {

// Weights in the full density matrix of the states of a subspace, summed over the later sites; 0 for the kept states.
template<scalar S> class DiscardedWeights {
 private:
   const std::vector<double> *weights = nullptr;
   const Matrix_traits<S> *rho        = nullptr; // last shell: diagonal, all states are discarded

 public:
   DiscardedWeights(const ShellData<S> &shell, const Invar &I) {
     if (shell.last)
       rho = &shell.rho.at(I);
     else
       weights = &shell.discarded.at(I);
   }
   [[nodiscard]] double operator[](const std::size_t s) const { return rho ? std::real((*rho)(s, s)) : (*weights)[s]; }
};

// Discarded states with smaller weights are omitted. Most shells have only such states: exp(-E/T) is negligible at energies far above T.
inline constexpr double negligible_weight = 1e-30;

// Contribution of one shell to the expectation value Tr[rho O]. O is given between all states of the shell.
template<scalar S> [[nodiscard]] S shell_expectation(const ShellData<S> &shell, const TransferOperator<S> &op) {
  S sum{};
  if (op.transfer() != Transfer{}) return sum;
  for (const auto &[I, eig] : shell.diag)
    if (const auto *matrix = op.find(I)) {
      const DiscardedWeights<S> weights(shell, I);
      for (const auto s : eig.Drange()) sum += weights[s] * (*matrix)(s, s);
    }
  return sum;
}

template<scalar S>
void check_all_states(const ShellData<S> &shell, const Invar &bra, const Invar &ket, const Matrix_traits<S> &matrix) {
  if (size1(matrix) != shell.diag.at(bra).getnrall() || size2(matrix) != shell.diag.at(ket).getnrall())
    throw std::invalid_argument(fmt::format("mpnrg: operator block ({}) ({}) is not in the basis of all states of shell {}.", bra.str(), ket.str(), shell.N));
}

// rho A between all states of the shell, without the sector KK and the rows with negligible weights, which are left zero. A is
// given between all states.
template<scalar S> [[nodiscard]] TransferOperator<S> density_times(const ShellData<S> &shell, const TransferOperator<S> &A) {
  TransferOperator<S> result(A.transfer(), A.parity());
  for (const auto &[sectors, matrix] : A.blocks()) {
    const auto &[bra, ket] = sectors;
    check_all_states(shell, bra, ket, matrix);
    const auto &eig_bra = shell.diag.at(bra);
    const std::size_t columns = size2(matrix), kept_bra = eig_bra.Krange().size(), kept_ket = shell.diag.at(ket).Krange().size();
    auto product = zero_matrix<S>(size1(matrix), columns);
    if (kept_bra && kept_ket < columns) {
      auto target = product.block(0, kept_ket, kept_bra, columns - kept_ket);
      gemm_nn<S>(S(1), shell.rho.at(bra), matrix.block(0, kept_ket, kept_bra, columns - kept_ket), S(0), target);
    }
    const DiscardedWeights<S> weights(shell, bra);
    for (const auto s : eig_bra.Drange())
      if (weights[s] > negligible_weight) product.row(s) = weights[s] * matrix.row(s);
    result.add(ket, std::move(product));
  }
  return result;
}

// Factors of a function S[A,B]. The weight of the transition from s to t is (rho A)_st conj((B^dagger)_st), so that all functions with
// the same transfer of A have the same transitions, and all matrices are read by rows.
template<scalar S> struct TwoPointTerm {
  const TransferOperator<S> *rho_A;     // from density_times()
  const TransferOperator<S> *B_adjoint; // between all states of the shell
};

// Contributions of one shell to several functions with the same transfer of A. For each state s, sink.energies(eps) is called with the
// energies E_t - E_s of the transitions to the states t of one subspace, without KK, then sink.weights(k, rho_A, B_adjoint) for each
// function k, with pointers to the matrix elements in the order of these energies.
template<scalar S, typename Sink>
void shell_two_point(const ShellData<S> &shell, const Transfer transfer, const std::vector<TwoPointTerm<S>> &terms, Sink &&sink) {
  struct Factors {
    std::size_t k;
    const Matrix_traits<S> *left, *right;
  };
  std::vector<Factors> factors;
  std::vector<double> E, eps;
  for (const auto &[ket, eig_ket] : shell.diag) {
    const auto bra = transfer.bra(ket);
    factors.clear();
    for (const auto k : range0(terms.size())) {
      if (terms[k].rho_A->transfer() != transfer || terms[k].B_adjoint->transfer() != transfer)
        throw std::invalid_argument("mpnrg: the operators have different transfers.");
      const auto *left = terms[k].rho_A->find(ket), *right = terms[k].B_adjoint->find(ket);
      if (!left || !right) continue;
      for (const auto *m : {left, right}) check_all_states(shell, bra, ket, *m);
      factors.push_back({k, left, right});
    }
    if (factors.empty()) continue;
    const auto &eig_bra = shell.diag.at(bra);
    const DiscardedWeights<S> weights(shell, bra);
    const std::size_t all = eig_ket.getnrall(), kept_bra = eig_bra.Krange().size(), kept_ket = eig_ket.Krange().size();
    E.resize(all);
    for (const auto t : range0(all)) E[t] = eig_ket.values.abs_zero(t);
    for (const auto s : range0(eig_bra.getnrall())) {
      const auto first = s < kept_bra ? kept_ket : 0;
      if (first == all || (s >= kept_bra && !(weights[s] > negligible_weight))) continue;
      const auto E_s = eig_bra.values.abs_zero(s);
      eps.resize(all - first);
      for (const auto t : range0(eps.size())) eps[t] = E[first + t] - E_s;
      sink.energies(eps);
      for (const auto &f : factors) sink.weights(f.k, &(*f.left)(s, first), &(*f.right)(s, first));
    }
  }
}

// The same for a single function: calls add(eps, weight) for all peaks with a nonzero weight.
template<scalar S, typename Add> void shell_two_point(const ShellData<S> &shell, const TransferOperator<S> &rho_A, const TransferOperator<S> &B, Add &&add) {
  if (rho_A.transfer() + B.transfer() != Transfer{}) return; // vanishes by symmetry
  struct Sink {
    Add &add;
    std::vector<double> eps;
    void energies(const std::vector<double> &e) { eps = e; }
    void weights(std::size_t, const S *a, const S *b) {
      for (const auto t : range0(eps.size()))
        if (const S weight = a[t] * conj_me(b[t]); weight != S{}) add(eps[t], weight);
    }
  };
  const auto B_adjoint = adjoint(B);
  shell_two_point<S>(shell, rho_A.transfer(), {{&rho_A, &B_adjoint}}, Sink{add, {}});
}

} // namespace NRG::mpnrg

#endif
