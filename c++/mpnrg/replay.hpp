// Forward replay of operators along the Wilson chain, one propagation path for primitive and composite operators.

#ifndef _mpnrg_replay_hpp_
#define _mpnrg_replay_hpp_

#include <stdexcept>
#include <utility>

#include <fmt/format.h>
#include <range/v3/all.hpp>

#include "types.hpp"
#include "abelian_transfer.hpp"

namespace NRG::mpnrg {

template<scalar S>
class Replay {
 private:
   Propagator<S> propagate;
   OperatorSet<S> current; // in the basis of all states of the current shell
   OperatorSet<S> pending; // composite operators between the kept states of the current shell
   ShellDims dims;         // of the current shell

 public:
   // Start from operators in the basis of all states of the seed.
   Replay(const Symmetry<S> &sym, OperatorSet<S> seed, const DiagInfo<S> &seed_diag) :
     propagate(sym), current(std::move(seed)), dims(shell_dims(seed_diag)) {
     for (const auto &op : current | ranges::views::values) check_basis(op, dims, &SectorDims::all);
   }

   // Operators in the basis of all states of the current shell.
   [[nodiscard]] const OperatorSet<S> &operators() const noexcept { return current; }
   [[nodiscard]] const TransferOperator<S> &at(const OperatorId &id) const { return current.at(id); }

   // Add a composite operator between the kept states of the current shell. It appears in operators() from the next shell on.
   void insert_kept(const OperatorId &id, TransferOperator<S> op) {
     if (current.contains(id) || pending.contains(id)) throw std::invalid_argument(fmt::format("mpnrg: duplicate operator {}.", id));
     check_basis(op, dims, &SectorDims::kept);
     pending.emplace(id, std::move(op));
   }
   void erase(const OperatorId &id) {
     current.erase(id);
     pending.erase(id);
   }

   // Go to the next shell, given its eigensystem (all states, eigenvectors split in blocks) and ancestor layout.
   void advance(const DiagInfo<S> &diag, const SubspaceStructure &substruct) {
     OperatorSet<S> next;
     for (const auto &[id, op] : current) next.emplace(id, propagate(diag, substruct, kept_block(op, dims)));
     for (const auto &[id, op] : pending) next.emplace(id, propagate(diag, substruct, op));
     current = std::move(next);
     pending.clear();
     dims = shell_dims(diag);
   }
};

} // namespace NRG::mpnrg

#endif
