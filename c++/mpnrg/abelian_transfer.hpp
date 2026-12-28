// Propagation of an operator with an arbitrary transfer along the Wilson chain.

#ifndef _mpnrg_abelian_transfer_hpp_
#define _mpnrg_abelian_transfer_hpp_

#include <bit>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "algebra.hpp"
#include "types.hpp"
#include "../symmetry.hpp"
#include "../recalc.hpp"
#include "../tasks.hpp"

namespace NRG::mpnrg {

// The algebra of a symmetry object, with the coefficients of the sites that it adds in each shell
template<scalar S> class ShellAlgebra {
 private:
   const Symmetry<S> &sym;
   const Algebra *algebra_ = nullptr;
   std::shared_ptr<const AddedSites> sites;

 public:
   explicit ShellAlgebra(const Symmetry<S> &sym_) : sym(sym_) {
     // The type of the symmetry object is not accessible. Its quantum numbers and shell must be those of the algebra.
     const auto combs = sym.nr_combs();
     const auto channels = static_cast<std::size_t>(std::countr_zero(combs)) / 2;
     if (Invar::qntype == std::vector<int>{additive, additive} && Invar::names.contains("Q") && channels > 0 && combs == std::size_t{1} << (2 * channels))
       for (const auto &[spin, algebra] : {std::pair{"SSZ", &algebra_qsz()}, std::pair{"SS", &algebra_qs()}}) {
         if (!Invar::names.contains(std::string(spin))) continue;
         auto candidate = algebra->added_sites(channels);
         bool agrees = candidate->size() == combs;
         for (std::size_t i = 0; agrees && i < combs; i++) agrees = sym.input_subspaces()[i] == candidate->in(i);
         if (!agrees) continue;
         algebra_ = algebra;
         sites = std::move(candidate);
       }
     if (!algebra_) throw std::invalid_argument("mpnrg supports only the symmetry types QSZ and QS.");
   }
   [[nodiscard]] const Algebra &algebra() const { return *algebra_; }
   [[nodiscard]] const Algebra *operator->() const { return algebra_; }
   [[nodiscard]] const std::vector<AddedSites::Row> &rows(const Invar &bra, const Transfer &t, const Invar &ket, const bool fermionic) const {
     return sites->rows(bra, t, ket, fermionic);
   }
   [[nodiscard]] Invar ancestor(const Invar &I, const std::size_t i) const { return sym.ancestor(I, i); }
};

// Adapter to Symmetry::recalc_general(), which also recalculates the operators of the solver.
template<scalar S>
class Propagator {
 private:
   const Symmetry<S> &sym;
   ShellAlgebra<S> algebra_;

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
   explicit Propagator(const Symmetry<S> &sym_) : sym(sym_), algebra_(sym_) {}
   [[nodiscard]] const Algebra &algebra() const { return algebra_.algebra(); }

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
       Invar bra, ket;
       std::optional<Matrix_traits<S>> block;
     };
     std::vector<Task> tasks;
     for (const auto k : range0(ops.size())) {
       const auto &op = *ops[k];
       if (&op.algebra() != &algebra()) throw std::invalid_argument("mpnrg propagation: the operator belongs to another symmetry type.");
       for (const auto &ket : diag.subspaces())
         for (const auto &bra : algebra().bras(op.transfer(), ket)) {
           if (!sym.have_stored_subspaces(diag, bra, ket)) continue;
           // Skip blocks that vanish because all ancestor blocks are absent.
           const auto contributes = [&, &I = bra, &J = ket](const auto &row) {
             return op.find(algebra_.ancestor(I, row.bra), algebra_.ancestor(J, row.ket)) != nullptr;
           };
           if (ranges::any_of(algebra_.rows(bra, op.transfer(), ket, op.fermionic()), contributes)) tasks.push_back({k, bra, ket, {}});
         }
     }
     parallel_tasks(tasks.size(), threads, [&](const std::size_t i) {
       auto &[k, bra, ket, block] = tasks[i];
       const auto &op = *ops[k];
       std::vector<Recalc<S>> table;
       for (const auto &row : algebra_.rows(bra, op.transfer(), ket, op.fermionic()))
         table.push_back({row.bra + 1, row.ket + 1, algebra_.ancestor(bra, row.bra), algebra_.ancestor(ket, row.ket), coef_traits<S>(row.factor)});
       block = sym.recalc_general(diag, substruct, op.blocks(), bra, ket, table, algebra().invar(op.transfer()));
     });
     std::vector<MatrixElements<S>> blocks(ops.size());
     for (auto &task : tasks)
       if (task.block) blocks[task.op].emplace(Twoinvar(task.bra, task.ket), std::move(*task.block));
     std::vector<TransferOperator<S>> result;
     for (const auto k : range0(ops.size())) result.emplace_back(ops[k]->transfer(), ops[k]->parity(), std::move(blocks[k]), algebra());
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
  TransferOperator<S> result(op.transfer(), op.parity(), op.algebra());
  for (const auto &[sectors, matrix] : op.blocks()) {
    const auto rows = dims.at(sectors.first).kept, columns = dims.at(sectors.second).kept;
    if (rows && columns) result.add(sectors.first, sectors.second, submatrix_const(matrix, {0, rows}, {0, columns}));
  }
  return result;
}

template<scalar S> [[nodiscard]] TransferOperator<S> kept_block(const TransferOperator<S> &op, const DiagInfo<S> &diag) {
  return kept_block(op, shell_dims(diag));
}

} // namespace NRG::mpnrg

#endif
