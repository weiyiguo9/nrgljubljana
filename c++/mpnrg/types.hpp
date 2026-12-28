// Operators of the multipoint NRG (mpnrg) engine, keyed by their transfer of quantum numbers.
//
// The solver stores operators in fixed families (singlet, doublet, triplet, ...) whose transfer follows from the family.
// Here each operator carries one definite transfer, in QSZ (Delta Q, Delta 2S_z) and in QS (Delta Q, rank of the tensor), and its
// fermion parity, so that pair operators (Delta Q = +-2), spin flips and products of operators are all represented and propagated
// in the same way. The rules of the symmetry type are in algebra.hpp.
//
// Conventions:
// - Orientation: the block with key (bra, ket) holds <bra|O|ket>, rows = bra, columns = ket, and bra = ket + transfer. This
//   is the orientation of the solver's MatrixElements; A_d, for example, holds d^dag with transfers (+1, +-1).
// - In QS the blocks contain the reduced matrix elements <bra||O||ket>, and several bra belong to one ket.
// - An absent block is zero.
// - Matrix elements are those of the operator itself. No sign or factor is implied by the name of an operator.

#ifndef _mpnrg_types_hpp_
#define _mpnrg_types_hpp_

#include <algorithm>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <range/v3/all.hpp>

#include "../traits.hpp"
#include "../invar.hpp"
#include "../eigen.hpp"
#include "../numerics.hpp"
#include "../operators.hpp"
#include "algebra.hpp"
#include "operator_names.hpp"

namespace NRG::mpnrg {

enum class Parity { even, odd };

[[nodiscard]] constexpr Parity operator*(const Parity a, const Parity b) { return a == b ? Parity::even : Parity::odd; }

template<scalar S>
class TransferOperator {
 public:
   using Matrix = Matrix_traits<S>;

 private:
   Transfer transfer_;
   Parity parity_ = Parity::even;
   MatrixElements<S> blocks_;
   const Algebra *algebra_ = &algebra_qsz();

   void require_same_type(const TransferOperator &other) const {
     if (transfer_ != other.transfer_ || parity_ != other.parity_ || algebra_ != other.algebra_)
       throw std::invalid_argument(fmt::format("Sum of operators with different transfers or parities: {} and {}.",
                                               transfer_.str(), other.transfer_.str()));
   }

 public:
   TransferOperator() = default; // zero operator that conserves the quantum numbers
   TransferOperator(const Transfer transfer, const Parity parity, const Algebra &algebra = algebra_qsz()) :
     transfer_(transfer), parity_(parity), algebra_(&algebra) {
     if (!algebra.possible(transfer, parity == Parity::odd))
       throw std::invalid_argument(fmt::format("Transfer {} is impossible for an operator of {} parity.", transfer.str(),
                                               parity == Parity::odd ? "odd" : "even"));
   }
   TransferOperator(const Transfer transfer, const Parity parity, MatrixElements<S> blocks, const Algebra &algebra = algebra_qsz()) :
     TransferOperator(transfer, parity, algebra) {
     for (const auto &sectors : blocks | ranges::views::keys)
       if (!algebra.connects(sectors.first, transfer, sectors.second))
         throw std::invalid_argument(fmt::format("Operator block ({}) ({}) has transfer {}, expected {}.", sectors.first.str(), sectors.second.str(),
                                                 Transfer::between(sectors.first, sectors.second).str(), transfer.str()));
     blocks_ = std::move(blocks);
   }

   [[nodiscard]] const Transfer &transfer() const noexcept { return transfer_; }
   [[nodiscard]] Parity parity() const noexcept { return parity_; }
   [[nodiscard]] bool fermionic() const noexcept { return parity_ == Parity::odd; }
   [[nodiscard]] const MatrixElements<S> &blocks() const noexcept { return blocks_; }
   [[nodiscard]] bool empty() const noexcept { return blocks_.empty(); }
   [[nodiscard]] const Algebra &algebra() const noexcept { return *algebra_; }
   // Block <bra|O|ket>, or nullptr if it is absent (zero).
   [[nodiscard]] const Matrix *find(const Invar &bra, const Invar &ket) const {
     const auto it = blocks_.find(Twoinvar(bra, ket));
     return it == blocks_.end() ? nullptr : &it->second;
   }
   // The same if 'ket' determines the bra subspace: always in QSZ, for scalars in QS
   [[nodiscard]] const Matrix *find(const Invar &ket) const { return find(algebra_->only_bra(transfer_, ket), ket); }

   // Add a matrix to a block
   void add(const Invar &bra, const Invar &ket, Matrix matrix) {
     if (!algebra_->connects(bra, transfer_, ket))
       throw std::invalid_argument(fmt::format("Operator block ({}) ({}) does not agree with the transfer {}.", bra.str(), ket.str(), transfer_.str()));
     const Twoinvar sectors(bra, ket);
     const auto it = blocks_.find(sectors);
     if (it == blocks_.end()) {
       blocks_.emplace(sectors, std::move(matrix));
       return;
     }
     if (size1(it->second) != size1(matrix) || size2(it->second) != size2(matrix))
       throw std::invalid_argument(fmt::format("Operator blocks ({}) ({}) have different dimensions.", sectors.first.str(), ket.str()));
     it->second += matrix;
   }
   // The same if 'ket' determines the bra subspace, see find()
   void add(const Invar &ket, Matrix matrix) { add(algebra_->only_bra(transfer_, ket), ket, std::move(matrix)); }

   TransferOperator &operator+=(const TransferOperator &other) {
     require_same_type(other);
     for (const auto &[sectors, matrix] : other.blocks_) add(sectors.first, sectors.second, matrix);
     return *this;
   }
   TransferOperator &operator-=(const TransferOperator &other) {
     require_same_type(other);
     for (const auto &[sectors, matrix] : other.blocks_) add(sectors.first, sectors.second, -matrix);
     return *this;
   }
   TransferOperator &operator*=(const S factor) {
     for (auto &[sectors, matrix] : blocks_) matrix *= factor;
     return *this;
   }
   friend TransferOperator operator+(TransferOperator a, const TransferOperator &b) { return std::move(a += b); }
   friend TransferOperator operator-(TransferOperator a, const TransferOperator &b) { return std::move(a -= b); }
   friend TransferOperator operator*(const S factor, TransferOperator a) { return std::move(a *= factor); }
};

// Largest absolute value of a matrix element.
template<scalar S> [[nodiscard]] double max_abs(const TransferOperator<S> &op) {
  double result = 0;
  for (const auto &[sectors, matrix] : op.blocks())
    if (finite_size(matrix)) {
      const double value = matrix.cwiseAbs().maxCoeff();
      if (!(value <= result)) result = value; // keeps NaN
    }
  return result;
}

// In QS the adjoint tensor, see algebra.hpp
template<scalar S> [[nodiscard]] TransferOperator<S> adjoint(const TransferOperator<S> &op) {
  const auto &algebra = op.algebra();
  TransferOperator<S> result(algebra.conjugate(op.transfer()), op.parity(), algebra);
  for (const auto &[sectors, matrix] : op.blocks()) {
    const auto &[ket, bra] = sectors; // of the adjoint operator
    result.add(bra, ket, algebra.adjoint(bra, ket, op.transfer()) * herm(matrix));
  }
  return result;
}

// Matrix product A.B, in QS the tensor (A x B)^ab. It is the product of the operators only if the intermediate states form a complete
// basis; between truncated shells it is the product with the projector to the stored states inserted.
template<scalar S> [[nodiscard]] TransferOperator<S> product(const TransferOperator<S> &a, const TransferOperator<S> &b, const Transfer &ab) {
  const auto &algebra = a.algebra();
  if (&algebra != &b.algebra()) throw std::invalid_argument("Product of operators with different symmetry types.");
  TransferOperator<S> result(ab, a.parity() * b.parity(), algebra);
  for (const auto &[sectors, right] : b.blocks()) {
    const auto &[middle, ket] = sectors;
    for (const auto &bra : algebra.bras(a.transfer(), middle)) {
      const auto *left = a.find(bra, middle);
      if (!left) continue;
      if (size2(*left) != size1(right))
        throw std::invalid_argument(fmt::format("Operator product: different numbers of states in the intermediate subspace ({}).", middle.str()));
      const auto factor = algebra.product(bra, middle, ket, a.transfer(), b.transfer(), ab);
      if (factor == 0.0) continue;
      Matrix_traits<S> block(size1(*left), size2(right));
      gemm_nn<S>(S(factor), *left, right, S(0), block);
      result.add(bra, ket, std::move(block));
    }
  }
  return result;
}
// The same if there is a single product: always in QSZ, with a scalar in QS
template<scalar S> [[nodiscard]] TransferOperator<S> product(const TransferOperator<S> &a, const TransferOperator<S> &b) {
  return product(a, b, a.algebra().only_product(a.transfer(), b.transfer()));
}

// AB + BA if both operators are fermionic, AB - BA otherwise. In QS the tensor of rank ab in the Clebsch-Gordan series of this combination
// of the components. See product() for the condition on the basis.
template<scalar S>
[[nodiscard]] TransferOperator<S> graded_commutator(const TransferOperator<S> &a, const TransferOperator<S> &b, const Transfer &ab) {
  const auto sign = a.algebra().exchange(a.transfer(), b.transfer(), ab) * (a.fermionic() && b.fermionic() ? 1.0 : -1.0);
  auto result = product(a, b, ab);
  if (sign > 0)
    result += product(b, a, ab);
  else
    result -= product(b, a, ab);
  return result;
}
template<scalar S> [[nodiscard]] TransferOperator<S> graded_commutator(const TransferOperator<S> &a, const TransferOperator<S> &b) {
  return graded_commutator(a, b, a.algebra().only_product(a.transfer(), b.transfer()));
}

template<scalar S> [[nodiscard]] TransferOperator<S> identity(const DiagInfo<S> &diag, const Algebra &algebra = algebra_qsz()) {
  TransferOperator<S> result({0, 0}, Parity::even, algebra);
  for (const auto &[I, eig] : diag)
    if (eig.getnrstored()) result.add(I, I, id_matrix<S>(eig.getnrstored()));
  return result;
}

// QSZ: separate the components of a solver operator, e.g. d^dag_up and d^dag_down in the doublet A_d.
template<scalar S>
[[nodiscard]] std::map<Transfer, TransferOperator<S>> split_by_transfer(const MatrixElements<S> &blocks, const Parity parity) {
  std::map<Transfer, TransferOperator<S>> result;
  for (const auto &[sectors, matrix] : blocks) {
    const auto transfer = Transfer::between(sectors.first, sectors.second);
    result.try_emplace(transfer, transfer, parity).first->second.add(sectors.second, matrix);
  }
  return result;
}

template<scalar S> using OperatorSet = std::map<OperatorId, TransferOperator<S>>;

} // namespace NRG::mpnrg

#endif
