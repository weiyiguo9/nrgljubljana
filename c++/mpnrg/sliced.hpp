// Operators sliced in a transition energy, for the partial spectral functions of three and four operators.
//
// O^eps attaches a transition energy to every matrix element and bins it like in grid.hpp: O = sum_k O_k, where the slice O_k
// contains the parts of the matrix elements assigned to the grid point k. The slices of an operator are propagated together.

#ifndef _mpnrg_sliced_hpp_
#define _mpnrg_sliced_hpp_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "../blas_gemm.hpp"
#include "abelian_transfer.hpp"
#include "grid.hpp"
#include "types.hpp"

namespace NRG::mpnrg {

// Half-open interval of slices
struct Range {
  int begin = 0, end = 0;
  [[nodiscard]] bool empty() const { return end <= begin; }
  [[nodiscard]] std::size_t size() const { return empty() ? 0 : static_cast<std::size_t>(end - begin); }
  [[nodiscard]] bool operator==(const Range &) const = default;
};
[[nodiscard]] inline Range hull(const Range &a, const Range &b) {
  if (a.empty()) return b;
  if (b.empty()) return a;
  return {std::min(a.begin, b.begin), std::max(a.end, b.end)};
}

// Slices are numbered from 0. Slice b+M+1 belongs to the bin b of the grid. The first and the last slice, b = -+(M+1), receive the
// weight beyond the grid, which belongs to the bins -+M; it stays separate until the end, so that it can be reported.
class SliceGrid {
 private:
   LogGrid grid_;
   double zero_tol_;

 public:
   struct Part {
     int slice;
     double fraction;
   };
   struct Parts {
     std::array<Part, 2> parts;
     std::size_t size;
     [[nodiscard]] const Part *begin() const { return parts.data(); }
     [[nodiscard]] const Part *end() const { return parts.data() + size; }
   };

   SliceGrid(LogGrid grid, const double zero_tol) : grid_(std::move(grid)), zero_tol_(zero_tol) {}
   [[nodiscard]] const LogGrid &grid() const { return grid_; }
   [[nodiscard]] double zero_tol() const { return zero_tol_; }
   [[nodiscard]] int size() const { return 2 * grid_.M() + 3; }
   [[nodiscard]] int bin(const int slice) const { return std::clamp(slice - grid_.M() - 1, -grid_.M(), grid_.M()); }
   [[nodiscard]] bool clamped(const int slice) const { return slice == 0 || slice == size() - 1; }
   [[nodiscard]] double energy(const int slice) const { return grid_.energy(bin(slice)); }
   [[nodiscard]] Parts split(const double E) const {
     const auto l = grid_.locate(E, zero_tol_);
     if (l.clamped) return {{{{E < 0 ? 0 : size() - 1, 1.0}, {0, 0.0}}}, 1};
     Parts p{{{{l[0].bin + grid_.M() + 1, l[0].fraction}, {0, 0.0}}}, l.size};
     if (l.size == 2) p.parts[1] = {l[1].bin + grid_.M() + 1, l[1].fraction};
     return p;
   }
   // All slices that contain parts of energies in the interval. The slices increase with the energy.
   [[nodiscard]] Range range(const double lowest, const double highest) const {
     const auto a = split(lowest), b = split(highest);
     Range r{a.parts[0].slice, a.parts[0].slice + 1};
     for (const auto &parts : {a, b})
       for (const auto &part : parts) r = hull(r, {part.slice, part.slice + 1});
     return r;
   }
};

// Row-major matrices rows x columns, one for each slice in 'range', stored one after the other
template<scalar S> struct SlicedMatrix {
  std::size_t rows = 0, columns = 0;
  Range range;
  std::vector<S> data;

  SlicedMatrix() = default;
  SlicedMatrix(const std::size_t rows_, const std::size_t columns_, const Range &range_) :
    rows(rows_), columns(columns_), range(range_), data(rows_ * columns_ * range_.size()) {}
  [[nodiscard]] std::size_t elements() const { return rows * columns; }
  [[nodiscard]] bool empty() const { return data.empty(); }
  [[nodiscard]] S *slice(const int k) { return data.data() + static_cast<std::size_t>(k - range.begin) * elements(); }
  [[nodiscard]] const S *slice(const int k) const { return data.data() + static_cast<std::size_t>(k - range.begin) * elements(); }
};

// The blocks are labelled by the ket subspace, as in TransferOperator, and have the same range of slices.
template<scalar S> struct SlicedOperator {
  Transfer transfer;
  bool fermionic = false;
  Range range;
  std::map<Invar, SlicedMatrix<S>> blocks;

  [[nodiscard]] const SlicedMatrix<S> *find(const Invar &ket) const {
    const auto it = blocks.find(ket);
    return it == blocks.end() ? nullptr : &it->second;
  }
};

// Part of a row-major matrix
template<typename T> struct View {
  T *data;
  std::size_t rows, columns, stride;
  [[nodiscard]] T *row(const std::size_t i) const { return data + i * stride; }
  [[nodiscard]] T &operator()(const std::size_t i, const std::size_t j) const { return data[i * stride + j]; }
  [[nodiscard]] View part(const std::size_t row0, const std::size_t nr_rows, const std::size_t column0, const std::size_t nr_columns) const {
    return {data + row0 * stride + column0, nr_rows, nr_columns, stride};
  }
};
template<scalar S> [[nodiscard]] View<const S> view(const Matrix_traits<S> &m) {
  return {m.data(), size1(m), size2(m), static_cast<std::size_t>(m.outerStride())};
}

// C += factor op(A) op(B)
template<scalar S>
void add_product(const S factor, const View<const S> &A, const GemmTranspose opA, const View<const S> &B, const GemmTranspose opB, const View<S> &C) {
  const auto inner = opA == GemmTranspose::none ? A.columns : A.rows;
  if (inner != (opB == GemmTranspose::none ? B.rows : B.columns) || C.rows != (opA == GemmTranspose::none ? A.rows : A.columns)
      || C.columns != (opB == GemmTranspose::none ? B.columns : B.rows))
    throw std::logic_error("mpnrg: dimensions of a matrix product do not match.");
  if (inner == 0 || C.rows == 0 || C.columns == 0) return;
  const auto m = checked_blas_int(C.columns, "GEMM M"), n = checked_blas_int(C.rows, "GEMM N"), k = checked_blas_int(inner, "GEMM K");
  const auto lda = checked_blas_int(A.stride, "GEMM A"), ldb = checked_blas_int(B.stride, "GEMM B"), ldc = checked_blas_int(C.stride, "GEMM C");
  const char a = gemm_transpose_char(opA), b = gemm_transpose_char(opB);
  const S one(1);
  call_gemm(&b, &a, &m, &n, &k, &factor, B.data, &ldb, A.data, &lda, &one, C.data, &ldc); // C^T = op(B)^T op(A)^T
}

// Real floating-point operations of a product of matrices with these dimensions
template<scalar S> [[nodiscard]] double product_work(const double rows, const double inner, const double columns) {
  return (is_complex<S>::value ? 8.0 : 2.0) * rows * inner * columns;
}

// Adds the slices of A^eps B, eps = E_ket - E_bra for the matrix elements of A, to C.
template<scalar S>
void add_sliced_product(const SliceGrid &grid, const View<const S> &A, const double *E_bra, const double *E_ket, const View<const S> &B,
                        SlicedMatrix<S> &C) {
  for (std::size_t i = 0; i < A.rows; i++)
    for (std::size_t m = 0; m < A.columns; m++) {
      if (A(i, m) == S{}) continue;
      const S *from = B.row(m);
      for (const auto &[slice, fraction] : grid.split(E_ket[m] - E_bra[i])) {
        const S factor = A(i, m) * fraction;
        S *to = C.slice(slice) + i * C.columns;
        for (std::size_t j = 0; j < B.columns; j++) to[j] += factor * from[j];
      }
    }
}

// Adds the transposed slices of C A^(-eps), eps = E_bra - E_ket for the matrix elements of A, to R: R_k(j, i) += [C A_k]_ij.
// C is given as its transpose.
template<scalar S>
void add_sliced_product_transposed(const SliceGrid &grid, const View<const S> &C_transposed, const View<const S> &A, const double *E_bra,
                                   const double *E_ket, SlicedMatrix<S> &R) {
  for (std::size_t m = 0; m < A.rows; m++)
    for (std::size_t j = 0; j < A.columns; j++) {
      if (A(m, j) == S{}) continue;
      const S *from = C_transposed.row(m);
      for (const auto &[slice, fraction] : grid.split(E_bra[m] - E_ket[j])) {
        const S factor = A(m, j) * fraction;
        S *to = R.slice(slice) + j * R.columns;
        for (std::size_t i = 0; i < C_transposed.columns; i++) to[i] += factor * from[i];
      }
    }
}

// Propagation of sliced operators from the kept states of one shell to the next one, and of their duals in the opposite direction
template<scalar S> class SlicedPropagator {
 private:
   using T = GemmTranspose;
   const Symmetry<S> &sym;
   std::vector<double> odd_signs; // of the states of the added site

   [[nodiscard]] S sign(const std::size_t i, const bool fermionic) const { return S(fermionic ? odd_signs.at(i) : 1.0); }

 public:
   explicit SlicedPropagator(const Symmetry<S> &sym_) : sym(sym_), odd_signs(Propagator<S>(sym_).odd_signs()) {}

   // Block <bra|X|ket> of all slices between the first 'rows' and the first 'columns' states of the shell. X is given between the
   // kept states of the preceding shell.
   [[nodiscard]] SlicedMatrix<S> forward(const DiagInfo<S> &diag, const SlicedOperator<S> &X, const Invar &bra, const Invar &ket, const std::size_t rows,
                                         const std::size_t columns) const {
     SlicedMatrix<S> result(rows, columns, X.range);
     if (result.empty()) return result;
     const auto &U_bra = diag.at(bra).U, &U_ket = diag.at(ket).U;
     std::vector<S> buffer;
     for (std::size_t i = 0; i < odd_signs.size(); i++) {
       const auto *x = X.find(sym.ancestor(ket, i));
       if (!x || x->empty()) continue;
       const auto left = view<S>(U_bra.get(i)), right = view<S>(U_ket.get(i));
       const auto nr = X.range.size();
       buffer.assign(nr * x->rows * columns, S{});
       add_product<S>(S(1), {x->data.data(), nr * x->rows, x->columns, x->columns}, T::none, right.part(0, columns, 0, right.columns),
                      T::conjugate_transpose, {buffer.data(), nr * x->rows, columns, columns});
       for (std::size_t k = 0; k < nr; k++)
         add_product<S>(sign(i, X.fermionic), left.part(0, rows, 0, left.columns), T::none,
                        {buffer.data() + k * x->rows * columns, x->rows, columns, columns}, T::none,
                        {result.data.data() + k * result.elements(), rows, columns, columns});
     }
     return result;
   }

   // Tr[Y X] = Tr[Y' X'] for all X' between the kept states of the preceding shell and X = forward(X'), i.e. Y' = sum U^dagger Y U.
   // Y is given on the first states of each subspace; the other matrix elements are zero.
   [[nodiscard]] SlicedOperator<S> backward(const DiagInfo<S> &diag, const SlicedOperator<S> &Y) const {
     SlicedOperator<S> result{Y.transfer, Y.fermionic, Y.range, {}};
     std::vector<S> buffer;
     for (const auto &[ket, y] : Y.blocks) {
       if (y.empty()) continue;
       const auto &U_bra = diag.at(Y.transfer.bra(ket)).U, &U_ket = diag.at(ket).U;
       for (std::size_t i = 0; i < odd_signs.size(); i++) {
         const auto left = view<S>(U_bra.get(i)), right = view<S>(U_ket.get(i));
         if (left.columns == 0 || right.columns == 0) continue;
         auto &target = result.blocks.try_emplace(sym.ancestor(ket, i), left.columns, right.columns, Y.range).first->second;
         const auto nr = Y.range.size();
         buffer.assign(nr * y.rows * right.columns, S{});
         add_product<S>(S(1), {y.data.data(), nr * y.rows, y.columns, y.columns}, T::none, right.part(0, y.columns, 0, right.columns), T::none,
                        {buffer.data(), nr * y.rows, right.columns, right.columns});
         for (std::size_t k = 0; k < nr; k++)
           add_product<S>(sign(i, Y.fermionic), left.part(0, y.rows, 0, left.columns), T::conjugate_transpose,
                          {buffer.data() + k * y.rows * right.columns, y.rows, right.columns, right.columns}, T::none,
                          {target.data.data() + k * target.elements(), target.rows, target.columns, target.columns});
       }
     }
     return result;
   }
};

} // namespace NRG::mpnrg

#endif
