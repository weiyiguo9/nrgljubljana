// Propagation of an operator with an arbitrary QSZ transfer along the Wilson chain.

#ifndef _mpnrg_abelian_transfer_hpp_
#define _mpnrg_abelian_transfer_hpp_

#include <bit>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "types.hpp"
#include "../symmetry.hpp"
#include "../recalc.hpp"
#include "../tasks.hpp"
#include "../symmetry/abelian-common.hpp"

namespace NRG::mpnrg {

// Adapter to AbelianShell::recalc_tensor(), which also recalculates the doublets and triplets of the solver.
template<scalar S>
class Propagator {
 private:
   const Symmetry<S> &sym;
   AbelianShell::Shell shell;

   // The shell tables of the symmetry object are not accessible. They depend only on the number of channels of the added
   // shell, i.e. on the number of its states 4^channels.
   static std::size_t nr_channels(const Symmetry<S> &sym) {
     const auto combs = sym.nr_combs();
     const auto channels = static_cast<std::size_t>(std::countr_zero(combs)) / 2;
     if (channels == 0 || combs != std::size_t{1} << (2 * channels)) throw std::invalid_argument("mpnrg supports only the symmetry type QSZ.");
     return channels;
   }

   static void check_shell(const DiagInfo<S> &diag, const SubspaceStructure &substruct) {
     for (const auto &[I, eig] : diag) {
       if (eig.getnrall() == 0) continue;
       if (eig.getnrstored() != eig.getnrall())
         throw std::invalid_argument(fmt::format("mpnrg propagation requires all states of the shell; subspace ({}) is truncated.", I.str()));
       const auto layout = substruct.find(I);
       if (layout == substruct.end() || eig.U.size() != layout->second.combs())
         throw std::invalid_argument(fmt::format("mpnrg propagation: no eigenvector blocks for subspace ({}).", I.str()));
     }
   }

 public:
   explicit Propagator(const Symmetry<S> &sym_) : sym(sym_), shell(AbelianShell::Kind::QSZ, nr_channels(sym_)) {
     bool qsz = Invar::qntype == std::vector<int>{additive, additive} && Invar::names.contains("Q") && Invar::names.contains("SSZ");
     for (const auto i : range0(shell.size())) qsz = qsz && sym.input_subspaces()[i] == shell.in(i + 1);
     if (!qsz) throw std::invalid_argument("mpnrg supports only the symmetry type QSZ.");
   }

   // Factors of the states of the added site in the propagation of a fermionic operator of the earlier sites
   [[nodiscard]] std::vector<double> odd_signs() const {
     std::vector<double> signs(shell.size());
     for (const auto &[i, ip, factor] : shell.recalc_rows(true)) signs.at(i - 1) = factor;
     return signs;
   }

   // Map 'op' from the kept states of the previous shell to all states of the current shell (kept and discarded, in the
   // order of diag). The arguments diag and substruct are those of Symmetry::recalc_doublet(): eigenvectors split in
   // blocks, and the layout of the kept states of the previous shell.
   [[nodiscard]] TransferOperator<S> operator()(const DiagInfo<S> &diag, const SubspaceStructure &substruct, const TransferOperator<S> &op) const {
     return std::move((*this)(diag, substruct, std::vector<const TransferOperator<S> *>{&op}, 1).front());
   }

   // The same for several operators, with one task for each block of each operator, see parallel_tasks()
   [[nodiscard]] std::vector<TransferOperator<S>> operator()(const DiagInfo<S> &diag, const SubspaceStructure &substruct,
                                                             const std::vector<const TransferOperator<S> *> &ops, const std::size_t threads) const {
     check_shell(diag, substruct);
     struct Task {
       std::size_t op;
       Invar ket;
       MatrixElements<S> block;
     };
     std::vector<Task> tasks;
     for (const auto k : range0(ops.size()))
       for (const auto &ket : diag.subspaces()) {
         // Skip blocks that vanish because all ancestor blocks are absent.
         const auto contributes = [&, index = k](const std::size_t i) { return ops[index]->find(sym.ancestor(ket, i)) != nullptr; };
         if (ranges::any_of(range0(shell.size()), contributes)) tasks.push_back({k, ket, {}});
       }
     parallel_tasks(tasks.size(), threads, [&](const std::size_t i) {
       auto &[k, ket, block] = tasks[i];
       const auto &op = *ops[k];
       AbelianShell::recalc_tensor<S>(sym, shell, diag, substruct, op.blocks(), op.transfer().bra(ket), ket, op.transfer().invar(), op.fermionic(),
                                      block);
     });
     std::vector<MatrixElements<S>> blocks(ops.size());
     for (auto &task : tasks) blocks[task.op].merge(task.block);
     std::vector<TransferOperator<S>> result;
     for (const auto k : range0(ops.size())) result.emplace_back(ops[k]->transfer(), ops[k]->parity(), std::move(blocks[k]));
     return result;
   }
};

// Numbers of states in the invariant subspaces of a shell.
struct SectorDims {
  std::size_t all;
  std::size_t kept;
};
using ShellDims = std::map<Invar, SectorDims>;

template<scalar S> [[nodiscard]] ShellDims shell_dims(const DiagInfo<S> &diag) {
  ShellDims dims;
  for (const auto &[I, eig] : diag) dims.emplace(I, SectorDims{eig.getnrall(), static_cast<std::size_t>(eig.getnrkept())});
  return dims;
}

// Verify that the blocks are in the basis of all states (&SectorDims::all) or of the kept states (&SectorDims::kept).
template<scalar S>
void check_basis(const TransferOperator<S> &op, const ShellDims &dims, const std::size_t SectorDims::*states) {
  for (const auto &[sectors, matrix] : op.blocks()) {
    const auto bra = dims.find(sectors.first), ket = dims.find(sectors.second);
    if (bra == dims.end() || ket == dims.end() || bra->second.*states != size1(matrix) || ket->second.*states != size2(matrix))
      throw std::invalid_argument(fmt::format("mpnrg: operator block ({}) ({}) is not in the basis of {} states of the shell.", sectors.first.str(),
                                              sectors.second.str(), states == &SectorDims::all ? "all" : "the kept"));
  }
}

// The part of 'op' between the kept states. 'op' is given in the basis of all states of the shell.
template<scalar S> [[nodiscard]] TransferOperator<S> kept_block(const TransferOperator<S> &op, const ShellDims &dims) {
  check_basis(op, dims, &SectorDims::all);
  TransferOperator<S> result(op.transfer(), op.parity());
  for (const auto &[sectors, matrix] : op.blocks()) {
    const auto rows = dims.at(sectors.first).kept, columns = dims.at(sectors.second).kept;
    if (rows && columns) result.add(sectors.second, submatrix_const(matrix, {0, rows}, {0, columns}));
  }
  return result;
}

template<scalar S> [[nodiscard]] TransferOperator<S> kept_block(const TransferOperator<S> &op, const DiagInfo<S> &diag) {
  return kept_block(op, shell_dims(diag));
}

} // namespace NRG::mpnrg

#endif
