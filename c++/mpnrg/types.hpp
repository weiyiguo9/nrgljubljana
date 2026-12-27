// Operators of the multipoint NRG (mpnrg) engine, keyed by their transfer of quantum numbers.
//
// The solver stores operators in fixed families (singlet, doublet, triplet, ...) whose transfer follows from the family.
// Here each operator carries one definite QSZ transfer (Delta Q, Delta 2S_z) and its fermion parity, so that pair
// operators (Delta Q = +-2), spin flips and products of operators are all represented and propagated in the same way.
//
// Conventions:
// - Orientation: the block with key (bra, ket) holds <bra|O|ket>, rows = bra, columns = ket, and bra = ket + transfer. This
//   is the orientation of the solver's MatrixElements; A_d, for example, holds d^dag with transfers (+1, +-1).
// - An absent block is zero.
// - Matrix elements are those of the operator itself. No sign or factor is implied by the name of an operator.

#ifndef _mpnrg_types_hpp_
#define _mpnrg_types_hpp_

#include <algorithm>
#include <compare>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "../traits.hpp"
#include "../invar.hpp"
#include "../eigen.hpp"
#include "../numerics.hpp"
#include "../operators.hpp"
#include "operator_names.hpp"

namespace NRG::mpnrg {

enum class Parity { even, odd };

[[nodiscard]] constexpr Parity operator*(const Parity a, const Parity b) { return a == b ? Parity::even : Parity::odd; }

// Change of the quantum numbers (Q, 2S_z) from ket to bra.
struct Transfer {
  int charge = 0;
  int spin   = 0; // Delta(2S_z)

  [[nodiscard]] constexpr auto operator<=>(const Transfer &) const = default;
  [[nodiscard]] constexpr Transfer operator+(const Transfer &other) const { return {charge + other.charge, spin + other.spin}; }
  [[nodiscard]] constexpr Transfer operator-() const { return {-charge, -spin}; }
  [[nodiscard]] Invar invar() const { return Invar(charge, spin); }
  [[nodiscard]] Invar bra(Invar ket) const {
    ket.combine(invar());
    return ket;
  }
  // The label SSZ is 2S_z+1; the constant cancels.
  [[nodiscard]] static Transfer between(const Invar &bra, const Invar &ket) {
    return {bra.getqn(0) - ket.getqn(0), bra.getqn(1) - ket.getqn(1)};
  }
  [[nodiscard]] std::string str() const { return fmt::format("(dQ={}, d2Sz={})", charge, spin); }
};

template<scalar S>
class TransferOperator {
 public:
   using Matrix = Matrix_traits<S>;

 private:
   Transfer transfer_;
   Parity parity_ = Parity::even;
   MatrixElements<S> blocks_;

   void require_same_type(const TransferOperator &other) const {
     if (transfer_ != other.transfer_ || parity_ != other.parity_)
       throw std::invalid_argument(fmt::format("Sum of operators with different transfers or parities: {} and {}.",
                                               transfer_.str(), other.transfer_.str()));
   }

 public:
   TransferOperator() = default; // zero operator that conserves the quantum numbers
   // In QSZ the charge fixes the fermion parity; a contradictory parity would give wrong fermionic signs.
   TransferOperator(const Transfer transfer, const Parity parity) : transfer_(transfer), parity_(parity) {
     if ((transfer.charge % 2 != 0) != (parity == Parity::odd) || (transfer.charge + transfer.spin) % 2 != 0)
       throw std::invalid_argument(fmt::format("Transfer {} is impossible for an operator of {} parity.", transfer.str(),
                                               parity == Parity::odd ? "odd" : "even"));
   }
   TransferOperator(const Transfer transfer, const Parity parity, MatrixElements<S> blocks) : TransferOperator(transfer, parity) {
     for (const auto &[sectors, matrix] : blocks)
       if (const auto t = Transfer::between(sectors.first, sectors.second); t != transfer)
         throw std::invalid_argument(fmt::format("Operator block ({}) ({}) has transfer {}, expected {}.", sectors.first.str(), sectors.second.str(),
                                                 t.str(), transfer.str()));
     blocks_ = std::move(blocks);
   }

   [[nodiscard]] const Transfer &transfer() const noexcept { return transfer_; }
   [[nodiscard]] Parity parity() const noexcept { return parity_; }
   [[nodiscard]] bool fermionic() const noexcept { return parity_ == Parity::odd; }
   [[nodiscard]] const MatrixElements<S> &blocks() const noexcept { return blocks_; }
   [[nodiscard]] bool empty() const noexcept { return blocks_.empty(); }
   // Block <ket + transfer|O|ket>, or nullptr if it is absent (zero).
   [[nodiscard]] const Matrix *find(const Invar &ket) const {
     const auto it = blocks_.find(Twoinvar(transfer_.bra(ket), ket));
     return it == blocks_.end() ? nullptr : &it->second;
   }

   // Add a matrix to the block with the given ket sector. The transfer determines the bra sector.
   void add(const Invar &ket, Matrix matrix) {
     const Twoinvar sectors(transfer_.bra(ket), ket);
     const auto it = blocks_.find(sectors);
     if (it == blocks_.end()) {
       blocks_.emplace(sectors, std::move(matrix));
       return;
     }
     if (size1(it->second) != size1(matrix) || size2(it->second) != size2(matrix))
       throw std::invalid_argument(fmt::format("Operator blocks ({}) ({}) have different dimensions.", sectors.first.str(), ket.str()));
     it->second += matrix;
   }

   TransferOperator &operator+=(const TransferOperator &other) {
     require_same_type(other);
     for (const auto &[sectors, matrix] : other.blocks_) add(sectors.second, matrix);
     return *this;
   }
   TransferOperator &operator-=(const TransferOperator &other) {
     require_same_type(other);
     for (const auto &[sectors, matrix] : other.blocks_) add(sectors.second, -matrix);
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

template<scalar S> [[nodiscard]] TransferOperator<S> adjoint(const TransferOperator<S> &op) {
  TransferOperator<S> result(-op.transfer(), op.parity());
  for (const auto &[sectors, matrix] : op.blocks()) result.add(sectors.first, herm(matrix));
  return result;
}

// Matrix product A.B. It is the product of the operators only if the intermediate states form a complete basis; between
// truncated shells it is the product with the projector to the stored states inserted.
template<scalar S> [[nodiscard]] TransferOperator<S> product(const TransferOperator<S> &a, const TransferOperator<S> &b) {
  TransferOperator<S> result(a.transfer() + b.transfer(), a.parity() * b.parity());
  for (const auto &[sectors, right] : b.blocks()) {
    const auto &[middle, ket] = sectors;
    if (const auto *left = a.find(middle)) {
      if (size2(*left) != size1(right))
        throw std::invalid_argument(fmt::format("Operator product: different numbers of states in the intermediate subspace ({}).", middle.str()));
      Matrix_traits<S> block(size1(*left), size2(right));
      gemm_nn<S>(S(1), *left, right, S(0), block);
      result.add(ket, std::move(block));
    }
  }
  return result;
}

// AB + BA if both operators are fermionic, AB - BA otherwise. See product() for the condition on the basis.
template<scalar S> [[nodiscard]] TransferOperator<S> graded_commutator(const TransferOperator<S> &a, const TransferOperator<S> &b) {
  auto result = product(a, b);
  if (a.fermionic() && b.fermionic())
    result += product(b, a);
  else
    result -= product(b, a);
  return result;
}

template<scalar S> [[nodiscard]] TransferOperator<S> identity(const DiagInfo<S> &diag) {
  TransferOperator<S> result({0, 0}, Parity::even);
  for (const auto &[I, eig] : diag)
    if (eig.getnrstored()) result.add(I, id_matrix<S>(eig.getnrstored()));
  return result;
}

// Separate the components of a solver operator, e.g. d^dag_up and d^dag_down in the doublet A_d.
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
