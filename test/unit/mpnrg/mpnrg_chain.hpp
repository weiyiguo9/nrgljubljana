// Short Wilson chain of the single-orbital Anderson model for the mpnrg tests, solved with the QSZ routines of the solver.

#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <core.hpp>
#include <mk_sym.hpp>
#include <symmetry/abelian-common.hpp>
#include <mpnrg/types.hpp>
#include <mpnrg/abelian_transfer.hpp>
#include <mpnrg/registry.hpp>
#include <mpnrg/replay.hpp>
#include <mpnrg/snapshot.hpp>

namespace mpnrg_test {

using namespace NRG;
using namespace NRG::mpnrg;
using cmpl = std::complex<double>;
namespace shell = NRG::AbelianShell;

inline constexpr Leg up{Spin::up, false}, down{Spin::down, false}, up_dag{Spin::up, true}, down_dag{Spin::down, true};
inline constexpr std::size_t impurity = 0, site0 = 1; // "channels" of the Fock space of the seed

// Random numbers with a fixed sequence, independent of the implementation of the distributions of the standard library.
template<scalar S> S random_scalar(std::mt19937 &gen) {
  const auto draw = [&gen] { return 2.0 * double(gen()) / double(std::mt19937::max()) - 1.0; };
  if constexpr (is_complex<S>::value) {
    const auto re = draw();
    return {re, draw()};
  } else
    return draw();
}

template<scalar S> S complex_or_real(const double re, const double im) {
  if constexpr (is_complex<S>::value)
    return {re, im};
  else
    return re;
}

template<scalar S> struct ChainShell {
  DiagInfo<S> all;  // all states
  DiagInfo<S> kept; // after truncation, as in the forward sweep of the solver
  SubspaceStructure substruct;
  MatrixElements<S> f_all; // creation operator of the last site, both spins, in the basis of all states
};

template<scalar S> class Chain {
 public:
   Params P;

 private:
   std::mt19937 gen{12345};
   std::map<Invar, std::vector<std::size_t>> fock_states; // of the seed: impurity and site 0
   std::map<Invar, Matrix_traits<S>> seed_vectors;        // rows: <eigenstate|Fock state>
   shell::Shell fock{shell::Kind::QSZ, 2};
   Opch<S> opch;
   Step step;

   // Eigenvectors in rows, U = V^dagger, with random phases (signs)
   RawEigen<S> diagonalize(const Matrix_traits<S> &h) {
     const auto dim = size1(h);
     ::Eigen::SelfAdjointEigenSolver<Matrix_traits<S>> solver(Matrix_traits<S>(h.template selfadjointView<::Eigen::Upper>()));
     RawEigen<S> raw(dim, dim);
     for (const auto r : range0(dim)) {
       raw.val[r] = solver.eigenvalues()(r);
       auto phase = random_scalar<S>(gen);
       phase /= std::abs(phase);
       raw.vec.row(r) = phase * solver.eigenvectors().col(r).adjoint();
     }
     return raw;
   }

   Matrix_traits<S> fock_matrix(const shell::Operator &op, const Invar &bra, const Invar &ket) const {
     const auto &rows = fock_states.at(bra), &columns = fock_states.at(ket);
     Matrix_traits<S> m(rows.size(), columns.size());
     for (const auto r : range0(rows.size()))
       for (const auto c : range0(columns.size())) m(r, c) = shell::to_coef<S>(fock.me(rows[r], op, columns[c]));
     return m;
   }

 public:
   static constexpr double U = 0.7;
   std::shared_ptr<Symmetry<S>> sym;
   Coef<S> coef;
   DiagInfo<S> seed;
   Operators<S> seed_operators;
   std::vector<ChainShell<S>> shells;

   Chain() : step(P), sym((P.absolute = true, set_symmetry<S>(P, "QSZ", 1))), coef(P) {
     P.Nmax = 10;
     opch = Opch<S>(P);
     // Particle-hole asymmetric, in a magnetic field, complex hopping if possible
     const auto V = complex_or_real<S>(0.31, 0.22);
     const auto hop = shell::product(shell::cdag(impurity, Spin::up), shell::c(site0, Spin::up))
        + shell::product(shell::cdag(impurity, Spin::down), shell::c(site0, Spin::down));
     const auto hop_back = shell::product(shell::cdag(site0, Spin::up), shell::c(impurity, Spin::up))
        + shell::product(shell::cdag(site0, Spin::down), shell::c(impurity, Spin::down));
     const auto h = U * interaction() + (-0.23) * shell::number(impurity) + 0.11 * shell::spinz(impurity) + 0.07 * shell::number(site0)
        + cmpl(V) * hop + std::conj(cmpl(V)) * hop_back;
     for (std::size_t i = 1; i <= fock.size(); ++i) fock_states[Invar(fock.qn(i).getqn(0), fock.qn(i).getqn(1) + 1)].push_back(i);
     for (const auto &I : fock_states | ranges::views::keys) {
       auto raw = diagonalize(fock_matrix(h, I, I));
       seed[I] = NRG::Eigen<S>(raw.val, 1.0);
       seed_vectors[I] = raw.vec;
     }
     seed_operators.opd["A_d"] = doublet(shell::cdag(impurity, Spin::up), shell::cdag(impurity, Spin::down));
     opch[0][0] = doublet(shell::cdag(site0, Spin::up), shell::cdag(site0, Spin::down));
     coef.xi.resize(1);
     coef.zeta.resize(1);
     for (const auto n : range0(std::size_t{8})) {
       coef.xi.set(n, 0, complex_or_real<S>(0.6, -0.35) * std::pow(0.7, double(n)));
       coef.zeta.set(n, 0, S(0.05 / double(n + 1)));
     }
   }
   Chain(const Chain &) = delete;
   Chain &operator=(const Chain &) = delete;

   static shell::Operator interaction() {
     return shell::product(shell::number(impurity, Spin::up), shell::number(impurity, Spin::down));
   }

   // Matrix elements of a Fock-space operator between the eigenstates of the seed, independent of the code under test
   TransferOperator<S> fock_operator(const shell::Operator &op, const Transfer transfer, const Parity parity) const {
     TransferOperator<S> result(transfer, parity);
     for (const auto &[ket, vectors] : seed_vectors) {
       const auto bra = transfer.bra(ket);
       if (seed_vectors.contains(bra)) result.add(ket, seed_vectors.at(bra) * fock_matrix(op, bra, ket) * vectors.adjoint());
     }
     return result;
   }
   MatrixElements<S> doublet(const shell::Operator &op_up, const shell::Operator &op_down) const {
     return merge({fock_operator(op_up, {1, 1}, Parity::odd), fock_operator(op_down, {1, -1}, Parity::odd)});
   }
   static MatrixElements<S> merge(const std::vector<TransferOperator<S>> &components) {
     MatrixElements<S> result;
     for (const auto &op : components) result.insert(op.blocks().begin(), op.blocks().end());
     return result;
   }

   [[nodiscard]] const DiagInfo<S> &previous() const { return shells.empty() ? seed : shells.back().kept; }

   // Add one site; keep at most nr_keep states in total (0: all).
   const ChainShell<S> &grow(const std::size_t nr_keep = 0) {
     ChainShell<S> s;
     const auto &prev = previous();
     s.substruct = SubspaceStructure(prev, *sym);
     std::vector<double> energies;
     for (const auto &[I, layout] : s.substruct) {
       if (!layout.total()) continue;
       auto h = zero_matrix<S>(layout.total());
       for (const auto i : range0(layout.combs()))
         for (const auto r : range0(layout.rmax(i))) h(layout.offset(i) + r, layout.offset(i) + r) = prev.at(layout.ancestor(i)).values.rel(r);
       sym->make_matrix(h, step, layout, I, layout.ancestor_labels(), opch, coef);
       auto eig = NRG::Eigen<S>(diagonalize(h), step);
       eig.values.set_corr(eig.values.all_rel());
       eig.values.set_scale(1.0);
       eig.values.set_shift(0.0);
       energies.insert(energies.end(), eig.values.all_rel().begin(), eig.values.all_rel().end());
       s.all[I] = std::move(eig);
     }
     split_in_blocks(s.all, s.substruct);
     for (auto &eig : s.all.eigs()) eig.truncate_prepare(eig.getnrall());
     if (nr_keep && nr_keep < energies.size()) {
       std::sort(energies.begin(), energies.end());
       const auto cutoff = 0.5 * (energies[nr_keep - 1] + energies[nr_keep]);
       for (auto &eig : s.all.eigs())
         eig.truncate_prepare(static_cast<std::size_t>(ranges::count_if(eig.values.all_rel(), [cutoff](const double e) { return e < cutoff; })));
     }
     s.kept = s.all;
     s.kept.truncate_perform();
     s.f_all = sym->recalc_chain_end(step, s.all, s.substruct)[0][0];
     opch = sym->recalc_chain_end(step, s.kept, s.substruct);
     step.next();
     shells.push_back(std::move(s));
     return shells.back();
   }

   // Operator with random blocks between all pairs of subspaces of the shell
   TransferOperator<S> random_operator(const DiagInfo<S> &diag, const Transfer transfer, const Parity parity) {
     TransferOperator<S> result(transfer, parity);
     for (const auto &[ket, eig] : diag) {
       const auto bra = diag.find(transfer.bra(ket));
       if (bra == diag.end() || !bra->second.getnrstored() || !eig.getnrstored()) continue;
       Matrix_traits<S> m(bra->second.getnrstored(), eig.getnrstored());
       for (const auto r : range0(size1(m)))
         for (const auto c : range0(size2(m))) m(r, c) = random_scalar<S>(gen);
       result.add(ket, m);
     }
     return result;
   }
};

// Shells of a truncated chain with the full density matrix at temperature T, calculated from its definition.
template<scalar S> struct Shells {
  static constexpr double T = 0.2;
  Chain<S> chain;
  std::vector<ShellData<S>> shells;
  DensMatElements<S> seed_density;

  explicit Shells(const std::vector<std::size_t> &keep) {
    chain.P.Nmax = keep.size();
    for (const auto k : keep) chain.grow(k);
    double Z = 0;
    double environment = std::pow(4.0, double(keep.size() - 1));
    for (std::size_t N = 0; N < keep.size(); N++, environment /= 4.0) {
      auto &shell = shells.emplace_back();
      shell.N = N;
      shell.last = N + 1 == keep.size();
      shell.diag = chain.shells[N].all;
      shell.substruct = chain.shells[N].substruct;
      for (const auto &[I, eig] : shell.diag) {
        std::vector<double> w(eig.getnrall(), 0.0);
        for (const auto s : eig.Drange()) Z += w[s] = environment * std::exp(-eig.values.abs_zero(s) / T);
        if (shell.last) {
          auto &rho = shell.rho[I] = zero_matrix<S>(w.size());
          for (const auto s : range0(w.size())) rho(s, s) = w[s];
        } else
          shell.discarded[I] = w;
      }
    }
    for (auto &shell : shells) {
      for (auto &rho : shell.rho | ranges::views::values) rho /= Z;
      for (auto &w : shell.discarded | ranges::views::values)
        for (auto &x : w) x /= Z;
    }
    for (auto N = keep.size() - 1; N > 0; N--) shells[N - 1].rho = reduced_density_matrix(shells[N], shells[N - 1].diag, *chain.sym);
    seed_density = reduced_density_matrix(shells[0], chain.seed, *chain.sym);
  }
};

inline void check(const std::string &what, const double residual, const double tolerance) {
  std::cout << fmt::format("RESIDUAL {:<72} {:.2e}\n", what, residual);
  EXPECT_LE(residual, tolerance) << what;
}

} // namespace mpnrg_test
