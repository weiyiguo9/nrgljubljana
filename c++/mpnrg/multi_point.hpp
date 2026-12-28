// Partial spectral functions (PSFs) of three and four operators on the frequency grid, by the expansion over the discarded
// states of S.-S. B. Lee, F. B. Kugler and J. von Delft, Phys. Rev. X 11, 041007 (2021), Eqs. (62)-(71).
//
// Notation: x1, ..., x4 are the states between the operators of Tr[rho A B C D], each kept (K) or discarded (D) in shell n.
// O^eps slices O in a transition energy (sliced.hpp). The expansion refines a sector of shell n by the shells after n, in which
// the products of operators through a discarded state of shell n are composite operators sliced in one or two energies. All
// contributions are obtained here with operators sliced in a single energy, and one pass over the shells in each direction:
//
// - Composites of two operators from all earlier shells are summed before they are propagated:
//     F_AB = sum_n (A_KD)^eps1 B_DK,  F_CD = sum_n C_KD (D_DK)^(-eps3),  F_BC = sum_n (B_KD)^(eps2-eps1) C_DK.
//   The sum over pairs of F_AB from shell n and F_CD from shell n' contains the refinements of KDKD (n = n'), and of KKKD
//   and KDKK in which the second composite is formed later.
// - Composites with two energies enter only through traces with one primitive operator, which are linear in them:
//     S[A, X](eps1) = Tr[Y_A(n) X],  S[X, D](eps3) = Tr[X Z_D(n)]  for X between the kept states of shell n.
//   Y_A = sum over later shells of (rho A)^eps1 without KK, and Z_D = that of D^(-eps3) rho, both reduced to shell n, follow
//   from a backward pass. They are independent of the other operators.
//
// The contributions of shell n to S[A,B,C,D] are then
//   x1=D:        [(rho A)^eps1 B + rho F_AB]^eps2 [C D^(-eps3) + F_CD]                           x2, x3, x4 = D, K
//   x1=K, x3=D:  [(rho A_KD)^eps1 B_DD + rho F_AB + Y_A B_KD]^eps2 [C_DD (D_DK)^(-eps3) + F_CD]
//                + [(A_KD)^eps1 B_DD + F_AB]^eps2 [C_DK Z_D]
//   and, with eps2 = eps1 + (eps2-eps1) evaluated on the grid as in Eq. (71b),
//   x1=D:        (rho A)^eps1 F_BC D^(-eps3)                                                     x2, x3 = D, K
//   x1=K:        [(rho A_KD)^eps1 + Y_A] F_BC (D_DK)^(-eps3) + (A_KD)^eps1 F_BC Z_D
// and those to S[A,B,C]
//   x1=D:        (rho A)^eps1 B C^(-eps2)
//   x1=K:        [(rho A_KD)^eps1 B_DD + Y_A B_KD] (C_DK)^(-eps2) + (A_KD)^eps1 B_DK Z_C.
// The energies of the products with rho are relative to the row index of rho, those of the composites to their own row index.

#ifndef _mpnrg_multi_point_hpp_
#define _mpnrg_multi_point_hpp_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <range/v3/all.hpp>

#include "../tasks.hpp"
#include "abelian_transfer.hpp"
#include "psf_file.hpp"
#include "replay.hpp"
#include "request.hpp"
#include "sliced.hpp"
#include "snapshot.hpp"
#include "two_point.hpp"
#include "types.hpp"

namespace NRG::mpnrg {

// Bins and peaks with smaller weights are not stored. Rounding leaves such weights in a large part of the bins of a function of four operators.
inline constexpr double smallest_stored_weight = 1e-20;

struct MultiPointOptions {
  std::size_t threads = 1;    // for parallel_tasks()
  double memory = 4e9;        // limit in bytes
  bool verbose = true;
  bool store_all_duals = true; // false: always recalculate Y and Z in segments of the chain
};

struct MultiPointEstimate {
  double memory = 0;      // largest total size of all matrices, bytes
  double work = 0;        // floating-point operations in matrix products
  std::size_t stride = 0; // number of shells in a segment for which Y and Z are in memory
  std::size_t group = 1;  // number of composites F_BC between all states in memory
};

// 'Shells' provides first(), last() and shell(N), like Snapshot.
template<scalar S, typename Shells> class MultiPoint {
 private:
   using T = GemmTranspose;
   using Pair = std::pair<OperatorId, OperatorId>;

   // One symmetry subspace of a shell. States 0..kept-1 are K, the others D; those from 'active' on have a negligible weight.
   struct Sector {
     std::size_t all = 0, kept = 0, active = 0;
     std::vector<double> E;
     std::vector<double> weights; // of the discarded states
     [[nodiscard]] std::size_t discarded() const { return all - kept; }
   };
   using Basis = std::map<Invar, Sector>;

   // Slices of x1 -> x2 with the energy E_x2 - E_x1 in one shell: x1 in K and x2 in D; x1 in D, active, and x2 arbitrary
   struct LocalRanges {
     Range KD, DX;
     [[nodiscard]] Range all() const { return hull(KD, DX); }
   };

   enum class Side { first, last }; // Y_A or Z_D
   using DualId = std::pair<Side, OperatorId>;
   using Duals = std::map<DualId, SlicedOperator<S>>;

   struct Tuple {
     std::size_t index;         // in the list of requests
     OperatorTuple names;
     std::vector<S> *result;
     std::size_t left = 0, right = 0;
   };
   struct Batch {
     std::vector<Tuple> three, four;
     std::vector<Pair> AB, CD, BC;      // of the PSFs of four operators
     std::map<Pair, std::vector<Tuple>> three_by_AB;
     std::vector<std::vector<Tuple>> four_by_BC;
     std::vector<DualId> duals;
   };
   struct Composites {
     std::vector<SlicedOperator<S>> AB, CD, BC;
   };
   // Factors with the row x1 and the column x3; for the right factor these are the transposed matrices
   struct Factors {
     SlicedMatrix<S> D, K1, K2;
   };
   // Everything known about the current shell
   struct Current {
     std::size_t n = 0;
     ShellData<S> data;
     std::map<OperatorId, TransferOperator<S>> op, rho_op; // rho_op: products with rho without KK, see density_times()
   };

   const Shells &shells;
   const OperatorSet<S> &operators;
   const std::vector<OperatorTuple> &requests;
   const Symmetry<S> &Sym;
   Propagator<S> propagate;
   SlicedPropagator<S> sliced;
   SliceGrid grid;
   MultiPointOptions options;
   std::size_t length;                                          // number of shells
   std::vector<Basis> bases;                                    // [shell], of all shells
   std::vector<std::map<OperatorId, TransferOperator<S>>> kept; // [shell]: primitive operators between the kept states before this shell
   std::size_t width;                                           // number of slices

   [[nodiscard]] static double bytes(const double elements) { return elements * sizeof(S); }
   [[nodiscard]] Transfer transfer(const OperatorId &name) const { return operators.at(name).transfer(); }
   [[nodiscard]] Transfer transfer(const Pair &p) const { return transfer(p.first) + transfer(p.second); }
   [[nodiscard]] static const Sector *find(const Basis &basis, const Invar &I) {
     const auto it = basis.find(I);
     return it == basis.end() || it->second.all == 0 ? nullptr : &it->second;
   }

   [[nodiscard]] static Basis make_basis(const ShellData<S> &shell) {
     Basis basis;
     for (const auto &[I, eig] : shell.diag) {
       Sector s;
       s.all = eig.getnrall();
       s.kept = s.active = eig.Krange().size();
       for (const auto i : range0(s.all)) s.E.push_back(eig.values.abs_zero(i));
       s.weights.assign(s.all, 0.0);
       const DiscardedWeights<S> weights(shell, I);
       for (const auto i : eig.Drange()) {
         s.weights[i] = weights[i];
         if (weights[i] > negligible_weight) s.active = i + 1;
       }
       basis.emplace(I, std::move(s));
     }
     return basis;
   }

   // Forward pass of the primitive operators
   void prepare() {
     OperatorSet<S> needed;
     for (const auto &names : requests)
       for (const auto &name : names) needed.try_emplace(name, operators.at(name));
     kept.resize(length);
     for (const auto &[name, op] : needed) kept[0].emplace(name, op);
     for (const auto n : range0(length)) {
       const auto shell = shells.shell(shells.first() + n);
       bases.push_back(make_basis(shell));
       if (n + 1 == length) break;
       std::vector<std::pair<OperatorId, TransferOperator<S>>> next;
       for (const auto &name : needed | ranges::views::keys) next.emplace_back(name, TransferOperator<S>{});
       parallel_tasks(next.size(), options.threads, [&](const std::size_t i) {
         next[i].second = kept_block(propagate(shell.diag, shell.substruct, kept[n].at(next[i].first)), shell.diag);
       });
       for (auto &[name, op] : next) kept[n + 1].emplace(name, std::move(op));
     }
   }

   // Ranges of slices

   // x2 = x1 + shift
   [[nodiscard]] LocalRanges local_ranges(const std::size_t n, const Transfer shift) const {
     LocalRanges r;
     for (const auto &[I, x1] : bases[n]) {
       const auto *x2 = find(bases[n], shift.bra(I));
       if (!x2 || x1.all == 0) continue;
       if (x1.kept && x2->discarded()) r.KD = hull(r.KD, grid.range(x2->E[x2->kept] - x1.E[x1.kept - 1], x2->E.back() - x1.E.front()));
       if (x1.active > x1.kept) r.DX = hull(r.DX, grid.range(x2->E.front() - x1.E[x1.active - 1], x2->E.back() - x1.E[x1.kept]));
     }
     return r;
   }
   [[nodiscard]] Transfer shift(const DualId &id) const { return id.first == Side::first ? -transfer(id.second) : transfer(id.second); }
   [[nodiscard]] LocalRanges local_ranges(const std::size_t n, const Side side, const OperatorId &name) const {
     return local_ranges(n, shift({side, name}));
   }
   // Of Y or Z between the kept states of shell n
   [[nodiscard]] Range dual_range(const std::size_t n, const DualId &id) const {
     Range r;
     for (std::size_t m = n + 1; m < length; m++) r = hull(r, local_ranges(m, shift(id)).all());
     return r;
   }
   // Of F between the kept states of shell n; 'side' and 'name' describe the sliced operator
   [[nodiscard]] Range composite_range(const std::size_t n, const Side side, const OperatorId &name) const {
     Range r;
     for (std::size_t m = 0; m <= n; m++) r = hull(r, local_ranges(m, side, name).KD);
     return r;
   }

   // Current shell

   [[nodiscard]] Current load(const std::size_t n, const std::set<OperatorId> &names, const std::set<OperatorId> &with_rho) const {
     Current c;
     c.n = n;
     c.data = shells.shell(shells.first() + n);
     std::vector<OperatorId> list(names.begin(), names.end());
     std::vector<TransferOperator<S>> full(list.size()), product(list.size());
     parallel_tasks(list.size(), options.threads, [&](const std::size_t i) {
       full[i] = propagate(c.data.diag, c.data.substruct, kept[n].at(list[i]));
       if (with_rho.contains(list[i])) product[i] = density_times(c.data, full[i]);
     });
     for (const auto i : range0(list.size())) {
       c.op.emplace(list[i], std::move(full[i]));
       if (with_rho.contains(list[i])) c.rho_op.emplace(list[i], std::move(product[i]));
     }
     return c;
   }

   // Y or Z between the kept states of shell n-1 from that of shell n ('later', null for the last shell)
   [[nodiscard]] SlicedOperator<S> previous_dual(const Current &c, const DualId &id, const SlicedOperator<S> *later) const {
     const auto &basis = bases[c.n];
     const auto &op = c.op.at(id.second);
     SlicedOperator<S> Y{op.transfer(), op.fermionic(), dual_range(c.n - 1, id), {}};
     if (Y.range.empty()) return Y;
     const auto insert_kept = [&](const Invar &ket, SlicedMatrix<S> &y) {
       const auto *old = later ? later->find(ket) : nullptr;
       if (!old) return;
       for (int k = old->range.begin; k < old->range.end; k++)
         for (const auto i : range0(old->rows)) std::copy_n(old->slice(k) + i * old->columns, old->columns, y.slice(k) + i * y.columns);
     };
     if (id.first == Side::first) { // rows x1, columns x2
       const auto &rho_A = c.rho_op.at(id.second);
       for (const auto &[ket, x2] : basis) {
         const auto bra = op.transfer().bra(ket);
         const auto *x1 = find(basis, bra);
         if (!x1 || !x2.all || !x1->active) continue;
         SlicedMatrix<S> y(x1->active, x2.all, Y.range);
         if (const auto *m = rho_A.find(ket))
           for (const auto i : range0(x1->active))
             for (std::size_t j = i < x1->kept ? x2.kept : 0; j < x2.all; j++)
               for (const auto &[slice, fraction] : grid.split(x2.E[j] - x1->E[i])) y.slice(slice)[i * y.columns + j] += (*m)(i, j) * fraction;
         insert_kept(ket, y);
         Y.blocks.emplace(ket, std::move(y));
       }
     } else { // rows x2, columns x1
       for (const auto &[ket, x1] : basis) {
         const auto bra = op.transfer().bra(ket);
         const auto *x2 = find(basis, bra);
         if (!x2 || !x1.active) continue;
         SlicedMatrix<S> y(x2->all, x1.active, Y.range);
         if (const auto *m = op.find(ket))
           for (const auto i : range0(x2->all)) {
             for (std::size_t j = x1.kept; j < x1.active; j++)
               for (const auto &[slice, fraction] : grid.split(x2->E[i] - x1.E[j]))
                 y.slice(slice)[i * y.columns + j] += (*m)(i, j) * fraction * x1.weights[j];
             if (i < x2->kept) continue;
             for (const auto j : range0(x1.kept)) {
               const auto &rho = c.data.rho.at(ket);
               for (const auto &[slice, fraction] : grid.split(x2->E[i] - x1.E[j])) {
                 const S factor = (*m)(i, j) * fraction;
                 S *to = y.slice(slice) + i * y.columns;
                 for (const auto r : range0(x1.kept)) to[r] += factor * rho(j, r);
               }
             }
           }
         insert_kept(ket, y);
         Y.blocks.emplace(ket, std::move(y));
       }
     }
     return sliced.backward(c.data.diag, Y);
   }

   // Duals of shell n-1 from those of shell n
   [[nodiscard]] Duals previous_duals(const Batch &batch, const std::size_t n, const Duals *later) const {
     std::set<OperatorId> names, with_rho;
     for (const auto &[side, name] : batch.duals) {
       names.insert(name);
       if (side == Side::first) with_rho.insert(name);
     }
     const auto c = load(n, names, with_rho);
     std::vector<SlicedOperator<S>> list(batch.duals.size());
     parallel_tasks(list.size(), options.threads, [&](const std::size_t i) {
       list[i] = previous_dual(c, batch.duals[i], later ? &later->at(batch.duals[i]) : nullptr);
     });
     Duals result;
     for (const auto i : range0(list.size())) result.emplace(batch.duals[i], std::move(list[i]));
     return result;
   }

   // Traces

   // result(eps1, eps2, eps3) += sum L(eps1)_13 R(eps3)_13 with the energy eps2 = E_3 - E_1; R is the transposed right factor.
   void contract(const SlicedMatrix<S> &L, const SlicedMatrix<S> &R, const double *E1, const double *E3, std::vector<S> &result) const {
     if (L.empty() || R.empty()) return;
     struct Element {
       int slice;
       std::size_t position;
       double fraction;
     };
     std::vector<Element> unsorted;
     unsorted.reserve(2 * L.elements());
     std::vector<std::size_t> start(width + 1, 0);
     for (const auto i : range0(L.rows))
       for (const auto j : range0(L.columns))
         for (const auto &[slice, fraction] : grid.split(E3[j] - E1[i])) {
           unsorted.push_back({slice, i * L.columns + j, fraction});
           start[slice + 1]++;
         }
     std::partial_sum(start.begin(), start.end(), start.begin());
     std::vector<Element> elements(unsorted.size());
     auto next = start;
     for (const auto &e : unsorted) elements[next[e.slice]++] = e;
     std::vector<S> left, right;
     const auto n1 = checked_blas_int(L.range.size(), "GEMM M"), n3 = checked_blas_int(R.range.size(), "GEMM N"), ld = checked_blas_int(width, "GEMM C");
     const char trans = 'T', none = 'N';
     const S one(1);
     for (const auto k : range0(width)) {
       const auto first = start[k], count = start[k + 1] - first;
       if (!count) continue;
       left.resize(count * L.range.size());
       right.resize(count * R.range.size());
       for (int s = L.range.begin; s < L.range.end; s++) {
         const S *from = L.slice(s);
         S *to = left.data() + static_cast<std::size_t>(s - L.range.begin) * count;
         for (std::size_t p = 0; p < count; p++) to[p] = from[elements[first + p].position] * elements[first + p].fraction;
       }
       for (int s = R.range.begin; s < R.range.end; s++) {
         const S *from = R.slice(s);
         S *to = right.data() + static_cast<std::size_t>(s - R.range.begin) * count;
         for (std::size_t p = 0; p < count; p++) to[p] = from[elements[first + p].position];
       }
       const auto inner = checked_blas_int(count, "GEMM K");
       call_gemm(&trans, &none, &n1, &n3, &inner, &one, left.data(), &inner, right.data(), &inner, &one,
                 result.data() + static_cast<std::size_t>(L.range.begin) + width * (static_cast<std::size_t>(R.range.begin) + width * k), &ld);
     }
   }

   // Left factors for x1 in the subspace I, and the contribution of the shell to F_AB
   [[nodiscard]] Factors left_factors(const Current &c, const Duals *duals, const Invar &I, const Pair &pair, const SlicedOperator<S> *F,
                                      SlicedOperator<S> &F_next) const {
     Factors f;
     const auto &basis = bases[c.n];
     const auto &[A, B] = pair;
     const auto x2_label = (-transfer(A)).bra(I), x3_label = (-transfer(pair)).bra(I);
     const auto *x1 = find(basis, I), *x2 = find(basis, x2_label), *x3 = find(basis, x3_label);
     if (!x1 || !x3 || !x1->active) return f;
     const auto local = local_ranges(c.n, Side::first, A);
     const auto F_range = F ? F->range : Range{};
     const auto from_F = F ? sliced.forward(c.data.diag, *F, I, x3_label, x1->active, x3->all) : SlicedMatrix<S>{};
     const auto add_F = [&](SlicedMatrix<S> &to, const std::size_t row0, const std::size_t column0, const std::vector<double> *weights) {
       if (from_F.empty()) return;
       for (int k = F_range.begin; k < F_range.end; k++)
         for (const auto i : range0(to.rows)) {
           const S *from = from_F.slice(k) + (row0 + i) * from_F.columns + column0;
           const double factor = weights ? (*weights)[row0 + i] : 1.0;
           S *row = to.slice(k) + i * to.columns;
           for (const auto j : range0(to.columns)) row[j] += factor * from[j];
         }
     };
     const auto *a = x2 ? c.op.at(A).find(x2_label) : nullptr, *rho_a = x2 ? c.rho_op.at(A).find(x2_label) : nullptr;
     const auto *b = x2 ? c.op.at(B).find(x3_label) : nullptr;
     const bool path = a && b;
     const auto k1 = x1->kept, k2 = x2 ? x2->kept : 0, k3 = x3->kept, d2 = x2 ? x2->discarded() : 0, d3 = x3->discarded();
     if (x1->active > k1) {
       f.D = SlicedMatrix<S>(x1->active - k1, x3->all, hull(local.DX, F_range));
       add_F(f.D, k1, 0, &x1->weights);
       if (path) add_sliced_product<S>(grid, view<S>(*rho_a).part(k1, x1->active - k1, 0, x2->all), &x1->E[k1], x2->E.data(), view<S>(*b), f.D);
     }
     if (!k1) return f;
     if (d3) {
       const auto *Y = duals ? &duals->at({Side::first, A}) : nullptr;
       f.K2 = SlicedMatrix<S>(k1, d3, hull(local.KD, F_range));
       add_F(f.K2, 0, k3, nullptr);
       f.K1 = SlicedMatrix<S>(k1, d3, hull(f.K2.range, Y ? Y->range : Range{}));
       if (!from_F.empty())
         for (int k = F_range.begin; k < F_range.end; k++)
           add_product<S>(S(1), view<S>(c.data.rho.at(I)), T::none, {from_F.slice(k) + k3, k1, d3, from_F.columns}, T::none,
                          {f.K1.slice(k), k1, d3, d3});
       if (path && d2) {
         const auto b_DD = view<S>(*b).part(k2, d2, k3, d3);
         add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], b_DD, f.K2);
         add_sliced_product<S>(grid, view<S>(*rho_a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], b_DD, f.K1);
       }
       const auto *y = Y && b && k2 ? Y->find(x2_label) : nullptr;
       if (y && !y->empty())
         for (int k = y->range.begin; k < y->range.end; k++)
           add_product<S>(S(1), {y->slice(k), k1, k2, k2}, T::none, view<S>(*b).part(0, k2, k3, d3), T::none, {f.K1.slice(k), k1, d3, d3});
     }
     if (k3 && !F_next.range.empty()) {
       SlicedMatrix<S> next(k1, k3, F_next.range);
       add_F(next, 0, 0, nullptr);
       if (path && d2)
         add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, 0, k3), next);
       F_next.blocks.emplace(x3_label, std::move(next));
     }
     return f;
   }

   // Transposed right factors for x1 in the subspace I, and the contribution of the shell to F_CD
   [[nodiscard]] Factors right_factors(const Current &c, const Duals *duals, const Invar &I, const Pair &pair, const SlicedOperator<S> *F,
                                       SlicedOperator<S> &F_next) const {
     Factors f;
     const auto &basis = bases[c.n];
     const auto &[C, D] = pair;
     const auto x4_label = transfer(D).bra(I), x3_label = transfer(pair).bra(I);
     const auto *x1 = find(basis, I), *x4 = find(basis, x4_label), *x3 = find(basis, x3_label);
     if (!x1 || !x3 || !x1->active) return f;
     const auto local = local_ranges(c.n, Side::last, D);
     const auto F_range = F ? F->range : Range{};
     const auto from_F = F ? sliced.forward(c.data.diag, *F, x3_label, I, x3->all, x1->active) : SlicedMatrix<S>{};
     const auto add_F = [&](SlicedMatrix<S> &to, const std::size_t row0, const std::size_t column0) {
       if (from_F.empty()) return;
       for (int k = F_range.begin; k < F_range.end; k++)
         for (const auto i : range0(to.rows))
           for (const auto j : range0(to.columns))
             to.slice(k)[i * to.columns + j] += from_F.slice(k)[(column0 + j) * from_F.columns + row0 + i];
     };
     const auto *op_d = x4 ? c.op.at(D).find(I) : nullptr, *op_c = x4 ? c.op.at(C).find(x4_label) : nullptr;
     Matrix_traits<S> c_transposed;
     if (op_c) c_transposed = op_c->transpose();
     const bool path = op_c && op_d;
     const auto k1 = x1->kept, k3 = x3->kept, k4 = x4 ? x4->kept : 0, d3 = x3->discarded(), d4 = x4 ? x4->discarded() : 0;
     if (x1->active > k1) {
       f.D = SlicedMatrix<S>(x1->active - k1, x3->all, hull(local.DX, F_range));
       add_F(f.D, k1, 0);
       if (path)
         add_sliced_product_transposed<S>(grid, view<S>(c_transposed), view<S>(*op_d).part(0, x4->all, k1, x1->active - k1), x4->E.data(),
                                          &x1->E[k1], f.D);
     }
     if (!k1) return f;
     if (d3) {
       f.K1 = SlicedMatrix<S>(k1, d3, hull(local.KD, F_range));
       add_F(f.K1, 0, k3);
       if (path && d4)
         add_sliced_product_transposed<S>(grid, view<S>(c_transposed).part(k4, d4, k3, d3), view<S>(*op_d).part(k4, d4, 0, k1), &x4->E[k4],
                                          x1->E.data(), f.K1);
       const auto *Z = duals ? &duals->at({Side::last, D}) : nullptr;
       const auto *z = Z && op_c && k4 ? Z->find(I) : nullptr;
       if (z && !z->empty()) {
         f.K2 = SlicedMatrix<S>(k1, d3, Z->range);
         for (int k = z->range.begin; k < z->range.end; k++)
           add_product<S>(S(1), {z->slice(k), k4, k1, k1}, T::transpose, view<S>(c_transposed).part(0, k4, k3, d3), T::none, {f.K2.slice(k), k1, d3, d3});
       }
     }
     if (k3 && !F_next.range.empty()) {
       SlicedMatrix<S> next(k1, k3, F_next.range), block(k3, k1, F_next.range);
       add_F(next, 0, 0);
       if (path && d4)
         add_sliced_product_transposed<S>(grid, view<S>(c_transposed).part(k4, d4, 0, k3), view<S>(*op_d).part(k4, d4, 0, k1), &x4->E[k4],
                                          x1->E.data(), next);
       for (int k = next.range.begin; k < next.range.end; k++)
         for (const auto i : range0(k1))
           for (const auto j : range0(k3)) block.slice(k)[j * k1 + i] = next.slice(k)[i * k3 + j];
       F_next.blocks.emplace(I, std::move(block));
     }
     return f;
   }

   // Contributions with F_AB and F_CD, and without composites
   void shell_pairs(const Current &c, const Duals *duals, Batch &batch, Composites &F, Composites &next) const {
     const auto &basis = bases[c.n];
     std::vector<Factors> left(batch.AB.size()), right(batch.CD.size());
     for (const auto &[I, x1] : basis) {
       if (!x1.active) continue;
       parallel_tasks(left.size() + right.size(), options.threads, [&, &label = I](const std::size_t i) {
         if (i < left.size())
           left[i] = left_factors(c, duals, label, batch.AB[i], c.n ? &F.AB[i] : nullptr, next.AB[i]);
         else {
           const auto j = i - left.size();
           right[j] = right_factors(c, duals, label, batch.CD[j], c.n ? &F.CD[j] : nullptr, next.CD[j]);
         }
       });
       parallel_tasks(batch.four.size(), options.threads, [&, &label = I, &sector = x1](const std::size_t i) {
         auto &t = batch.four[i];
         const auto x3 = basis.find((-(transfer(t.names[0]) + transfer(t.names[1]))).bra(label));
         if (x3 == basis.end()) return;
         const auto &L = left[t.left], &R = right[t.right];
         contract(L.D, R.D, sector.E.data() + sector.kept, x3->second.E.data(), *t.result);
         contract(L.K1, R.K1, sector.E.data(), x3->second.E.data() + x3->second.kept, *t.result);
         contract(L.K2, R.K2, sector.E.data(), x3->second.E.data() + x3->second.kept, *t.result);
       });
     }
   }

   // F_BC with x3 in one subspace, between all states: column-major [x2 + n2 (eps21 + n21 x3)]
   struct MiddleBlock {
     Invar x3, x2;
     std::vector<S> data;
     std::optional<SlicedMatrix<S>> next; // contribution to F_BC between the kept states of this shell
   };

   [[nodiscard]] MiddleBlock middle_block(const Current &c, const Pair &pair, const Invar &x3_label, const SlicedOperator<S> *F, const Range &next_range) const {
     const auto &basis = bases[c.n];
     const auto &[B, C] = pair;
     const auto x2_label = transfer(pair).bra(x3_label), middle_label = transfer(C).bra(x3_label);
     MiddleBlock result{x3_label, x2_label, {}, {}};
     const auto &x3 = basis.at(x3_label);
     const auto *x2 = find(basis, x2_label), *middle = find(basis, middle_label);
     if (!x2 || !x3.all) return result;
     const auto n2 = x2->all, k2 = x2->kept, k3 = x3.kept;
     const auto block = F && !F->range.empty() ? sliced.forward(c.data.diag, *F, x2_label, x3_label, n2, x3.all) : SlicedMatrix<S>{};
     if (k2 && k3 && !next_range.empty()) {
       auto &next = result.next.emplace(k2, k3, next_range);
       if (!block.empty())
         for (int k = block.range.begin; k < block.range.end; k++)
           for (const auto i : range0(k2)) std::copy_n(block.slice(k) + i * block.columns, k3, next.slice(k) + i * k3);
       const auto *b = middle ? c.op.at(B).find(middle_label) : nullptr, *op_c = middle ? c.op.at(C).find(x3_label) : nullptr;
       if (b && op_c && middle->discarded())
         add_sliced_product<S>(grid, view<S>(*b).part(0, k2, middle->kept, middle->discarded()), x2->E.data(), &middle->E[middle->kept],
                               view<S>(*op_c).part(middle->kept, middle->discarded(), 0, k3), next);
     }
     if (block.empty()) return result;
     const auto n21 = block.range.size();
     result.data.resize(block.data.size());
     for (const auto e : range0(n21))
       for (const auto i : range0(n2)) {
         const S *from = block.data.data() + (e * n2 + i) * x3.all;
         S *to = result.data.data() + i + n2 * e;
         for (const auto j : range0(x3.all)) to[n2 * n21 * j] = from[j];
       }
     return result;
   }

   // C += op(A) B for column-major matrices
   static void accumulate(const GemmTranspose op, const std::size_t m, const std::size_t n, const std::size_t k, const S *a, const std::size_t lda, const S *b,
                          const std::size_t ldb, S *to, const std::size_t ldc) {
     if (!m || !n || !k) return;
     const char transpose = gemm_transpose_char(op), none = 'N';
     const auto mm = checked_blas_int(m, "GEMM M"), nn = checked_blas_int(n, "GEMM N"), kk = checked_blas_int(k, "GEMM K");
     const auto la = checked_blas_int(lda, "GEMM A"), lb = checked_blas_int(ldb, "GEMM B"), lc = checked_blas_int(ldc, "GEMM C");
     const S one(1);
     call_gemm(&transpose, &none, &mm, &nn, &kk, &one, a, &la, b, &lb, &one, to, &lc);
   }

   // Contributions with F_BC of PSFs with the same B, C, and D. 'range' contains the slices of F_BC.
   void shell_middle(const Current &c, const Duals *duals, const std::vector<MiddleBlock> &blocks, const Range &range,
                     const std::vector<const Tuple *> &tuples) const {
     const auto &basis = bases[c.n];
     const auto &D = tuples.front()->names.back();
     const auto n21 = range.size();
     // Weights [eps1 + n1 (eps21 + n21 eps3)]: with the slices of D, and with those of Z_D
     struct Weights {
       Range eps1, eps3;
       std::size_t n21;
       std::vector<S> data;
       Weights(const Range &eps1_, const Range &eps3_, const std::size_t n21_) :
         eps1(eps1_), eps3(eps3_), n21(n21_), data(eps1.size() * n21 * eps3.size()) {}
       [[nodiscard]] S *at(const int e1, const int e3) {
         return data.data() + static_cast<std::size_t>(e1 - eps1.begin) + eps1.size() * n21 * static_cast<std::size_t>(e3 - eps3.begin);
       }
     };
     const auto local_D = local_ranges(c.n, Side::last, D);
     const auto *Z_D = duals ? &duals->at({Side::last, D}) : nullptr;
     std::vector<Weights> with_D, with_Z;
     for (const auto *t : tuples) {
       const auto &A = t->names.front();
       const auto local_A = local_ranges(c.n, Side::first, A);
       with_D.emplace_back(hull(local_A.all(), duals ? duals->at({Side::first, A}).range : Range{}), local_D.all(), n21);
       with_Z.emplace_back(local_A.KD, Z_D ? Z_D->range : Range{}, n21);
     }
     std::vector<S> product, z_column, row, bare, y_row, through_D, part, fractions; // reused, to avoid frequent allocations
     for (const auto &block : blocks) {
       if (block.data.empty()) continue;
       const auto &x2 = basis.at(block.x2), &x3 = basis.at(block.x3);
       const auto x1_label = (-transfer(D)).bra(block.x3); // the same for all A
       const auto *x1 = find(basis, x1_label);
       if (!x1 || !x1->active) continue;
       const auto n2 = x2.all, k2 = x2.kept, d2 = x2.discarded(), n3 = x3.all, k3 = x3.kept, size = n2 * n21;
       const auto *d = c.op.at(D).find(x1_label);
       const auto *Z = Z_D && k3 ? Z_D->find(x1_label) : nullptr;
       if (Z && Z->empty()) Z = nullptr;
       struct First {
         const Matrix_traits<S> *a, *rho_a;
         const SlicedMatrix<S> *Y;
       };
       std::vector<First> firsts;
       for (const auto *t : tuples) {
         const auto &A = t->names.front();
         const auto *Y = duals && k2 ? duals->at({Side::first, A}).find(block.x2) : nullptr;
         firsts.push_back({c.op.at(A).find(block.x2), c.rho_op.at(A).find(block.x2), Y && !Y->empty() ? Y : nullptr});
       }
       for (const auto s : range0(x1->active)) {
         const bool is_kept = s < x1->kept;
         const auto first2 = is_kept ? k2 : 0, first3 = is_kept ? k3 : 0; // KK is in the duals
         // F_BC with the column s of D: column-major [x2 + n2 (eps21 + n21 eps3)]
         Range range3;
         if (d && first3 < n3) {
           range3 = grid.range(x3.E[first3] - x1->E[s], x3.E.back() - x1->E[s]);
           product.assign(size * range3.size(), S{});
           // The states x3 are sorted by energy, so that a few of them belong to a few slices.
           constexpr std::size_t group = 32;
           for (auto begin = first3; begin < n3; begin += group) {
             const auto end = std::min(begin + group, n3), rows = end - begin;
             const auto part3 = grid.range(x3.E[begin] - x1->E[s], x3.E[end - 1] - x1->E[s]);
             fractions.assign(rows * part3.size(), S{});
             for (auto j = begin; j < end; j++)
               for (const auto &[slice, fraction] : grid.split(x3.E[j] - x1->E[s]))
                 fractions[j - begin + rows * static_cast<std::size_t>(slice - part3.begin)] += (*d)(j, s) * fraction;
             accumulate(T::none, size, part3.size(), rows, block.data.data() + size * begin, size, fractions.data(), rows,
                        product.data() + size * static_cast<std::size_t>(part3.begin - range3.begin), size);
           }
         }
         const bool use_Z = is_kept && Z;
         if (use_Z) { // column-major [x3 + k3 eps3]
           z_column.resize(k3 * Z->range.size());
           for (int k = Z->range.begin; k < Z->range.end; k++)
             for (const auto j : range0(k3)) z_column[j + k3 * static_cast<std::size_t>(k - Z->range.begin)] = Z->slice(k)[j * x1->kept + s];
         }
         for (const auto i : range0(tuples.size())) {
           const auto &f = firsts[i];
           if (f.a && first2 < n2) { // slices of the row s of A, column-major [x2 + n2 eps1]
             const auto range1 = grid.range(x2.E[first2] - x1->E[s], x2.E.back() - x1->E[s]);
             const auto n1 = range1.size();
             row.assign(n2 * n1, S{});
             bare.assign(use_Z && d2 ? n2 * n1 : 0, S{});
             for (std::size_t j = first2; j < n2; j++)
               for (const auto &[slice, fraction] : grid.split(x2.E[j] - x1->E[s])) {
                 const auto position = j + n2 * static_cast<std::size_t>(slice - range1.begin);
                 row[position] += (*f.rho_a)(s, j) * fraction;
                 if (!bare.empty()) bare[position] += (*f.a)(s, j) * fraction;
               }
             if (!range3.empty())
               accumulate(T::transpose, n1, n21 * range3.size(), n2 - first2, row.data() + first2, n2, product.data() + first2, n2,
                          with_D[i].at(range1.begin, range3.begin), with_D[i].eps1.size());
             if (!bare.empty()) { // (A_KD)^eps1 F_BC between D and K, [eps1 + n1 (eps21 + n21 x3)], then the sum over x3
               through_D.assign(n1 * n21 * k3, S{});
               accumulate(T::transpose, n1, n21 * k3, d2, bare.data() + k2, n2, block.data.data() + k2, n2, through_D.data(), n1);
               part.assign(n1 * n21 * Z->range.size(), S{});
               accumulate(T::none, n1 * n21, Z->range.size(), k3, through_D.data(), n1 * n21, z_column.data(), k3, part.data(), n1 * n21);
               for (const auto e : range0(n21 * Z->range.size())) { // the slices of this row are a part of all
                 S *to = with_Z[i].at(range1.begin, Z->range.begin) + with_Z[i].eps1.size() * e;
                 for (const auto k : range0(n1)) to[k] += part[k + n1 * e];
               }
             }
           }
           if (is_kept && f.Y && !range3.empty()) { // column-major [x2 + k2 eps1]
             y_row.resize(k2 * f.Y->range.size());
             for (int k = f.Y->range.begin; k < f.Y->range.end; k++)
               std::copy_n(f.Y->slice(k) + s * k2, k2, y_row.data() + static_cast<std::size_t>(k - f.Y->range.begin) * k2);
             accumulate(T::transpose, f.Y->range.size(), n21 * range3.size(), k2, y_row.data(), k2, product.data(), n2,
                        with_D[i].at(f.Y->range.begin, range3.begin), with_D[i].eps1.size());
           }
         }
       }
     }
     // eps2 = eps1 + (eps2-eps1): the sum of the two grid points is split over the grid like any energy.
     for (const auto i : range0(tuples.size()))
       for (const auto *w : {&with_D[i], &with_Z[i]}) {
         if (w->data.empty()) continue;
         auto &result = *tuples[i]->result;
         const auto n1 = w->eps1.size();
         for (const auto a : range0(n1))
           for (const auto b : range0(n21)) {
             const auto slice1 = static_cast<std::size_t>(w->eps1.begin) + a;
             const auto sum = grid.energy(w->eps1.begin + static_cast<int>(a)) + grid.energy(range.begin + static_cast<int>(b));
             for (const auto &[slice, fraction] : grid.split(sum))
               for (const auto e : range0(w->eps3.size()))
                 result[slice1 + width * (static_cast<std::size_t>(w->eps3.begin) + e + width * static_cast<std::size_t>(slice))] +=
                   fraction * w->data[a + n1 * (b + n21 * e)];
           }
       }
   }

   // All contributions with F_BC, for 'group' pairs B, C at a time
   void shell_middle(const Current &c, const Duals *duals, const Batch &batch, const std::size_t group, const Composites &F, Composites &next) const {
     const auto &basis = bases[c.n];
     for (std::size_t begin = 0; begin < batch.BC.size(); begin += group) {
       const auto end = std::min(begin + group, batch.BC.size());
       struct BlockTask {
         std::size_t pair;
         const Invar *x3;
         double work;
       };
       std::vector<BlockTask> block_tasks;
       for (auto p = begin; p < end; p++)
         for (const auto &[x3_label, x3] : basis)
           if (const auto *x2 = find(basis, transfer(batch.BC[p]).bra(x3_label))) block_tasks.push_back({p, &x3_label, double(x2->all * x3.all)});
       ranges::stable_sort(block_tasks, ranges::greater{}, &BlockTask::work);
       std::vector<MiddleBlock> blocks(block_tasks.size());
       parallel_tasks(blocks.size(), options.threads, [&](const std::size_t i) {
         const auto p = block_tasks[i].pair;
         blocks[i] = middle_block(c, batch.BC[p], *block_tasks[i].x3, c.n ? &F.BC[p] : nullptr, next.BC[p].range);
       });
       std::vector<std::vector<MiddleBlock>> by_pair(end - begin);
       for (const auto i : range0(blocks.size())) {
         const auto p = block_tasks[i].pair;
         if (blocks[i].next) next.BC[p].blocks.emplace(blocks[i].x3, std::move(*blocks[i].next));
         by_pair[p - begin].push_back(std::move(blocks[i]));
       }
       if (c.n == 0) continue;
       // Each PSF belongs to one task.
       struct TupleTask {
         std::size_t pair;
         std::vector<const Tuple *> tuples;
       };
       std::vector<TupleTask> tuple_tasks;
       for (auto p = begin; p < end; p++) {
         if (F.BC[p].range.empty()) continue;
         std::map<OperatorId, std::vector<const Tuple *>> by_D;
         for (const auto &t : batch.four_by_BC[p]) by_D[t.names.back()].push_back(&t);
         for (auto &tuples : by_D | ranges::views::values) tuple_tasks.push_back({p, std::move(tuples)});
       }
       ranges::stable_sort(tuple_tasks, ranges::greater{}, [](const auto &t) { return t.tuples.size(); });
       parallel_tasks(tuple_tasks.size(), options.threads, [&](const std::size_t i) {
         const auto &[p, tuples] = tuple_tasks[i];
         shell_middle(c, duals, by_pair[p - begin], F.BC[p].range, tuples);
       });
     }
   }

   // PSFs of three operators with the same A and B
   void shell_three(const Current &c, const Duals *duals, const Pair &pair, const std::vector<Tuple> &tuples) const {
     const auto &basis = bases[c.n];
     const auto &[A, B] = pair;
     const auto local = local_ranges(c.n, Side::first, A);
     const auto *Y = duals ? &duals->at({Side::first, A}) : nullptr;
     for (const auto &[I, x1] : basis) {
       const auto x2_label = (-transfer(A)).bra(I), x3_label = (-transfer(pair)).bra(I);
       const auto *x2 = find(basis, x2_label), *x3 = find(basis, x3_label);
       if (!x1.active || !x2 || !x3) continue;
       const auto *a = c.op.at(A).find(x2_label), *rho_a = c.rho_op.at(A).find(x2_label), *b = c.op.at(B).find(x3_label);
       if (!b) continue; // Y can have blocks in which A vanishes
       const auto k1 = x1.kept, k2 = x2->kept, k3 = x3->kept, d2 = x2->discarded(), d3 = x3->discarded(), d1 = x1.active - k1;
       SlicedMatrix<S> L_D, L_K, L_KK;
       if (d1 && rho_a) {
         L_D = SlicedMatrix<S>(d1, x3->all, local.DX);
         add_sliced_product<S>(grid, view<S>(*rho_a).part(k1, d1, 0, x2->all), &x1.E[k1], x2->E.data(), view<S>(*b), L_D);
       }
       if (k1 && d3) {
         L_K = SlicedMatrix<S>(k1, d3, hull(local.KD, Y ? Y->range : Range{}));
         if (d2 && rho_a) add_sliced_product<S>(grid, view<S>(*rho_a).part(0, k1, k2, d2), x1.E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, k3, d3), L_K);
         const auto *y = Y && k2 ? Y->find(x2_label) : nullptr;
         if (y && !y->empty())
           for (int k = y->range.begin; k < y->range.end; k++)
             add_product<S>(S(1), {y->slice(k), k1, k2, k2}, T::none, view<S>(*b).part(0, k2, k3, d3), T::none, {L_K.slice(k), k1, d3, d3});
       }
       if (k1 && k3 && d2 && duals && a) {
         L_KK = SlicedMatrix<S>(k1, k3, local.KD);
         add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1.E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, 0, k3), L_KK);
       }
       for (const auto &t : tuples) {
         const auto &C = t.names.back();
         auto &result = *t.result;
         const auto *op_c = c.op.at(C).find(I);
         const auto add = [&, &sector = x1](const SlicedMatrix<S> &L, const std::size_t first1, const std::size_t first3) {
           if (L.empty() || !op_c) return;
           for (const auto i : range0(L.rows))
             for (const auto j : range0(L.columns)) {
               const S element = (*op_c)(first3 + j, first1 + i);
               if (element == S{}) continue;
               for (const auto &[slice, fraction] : grid.split(x3->E[first3 + j] - sector.E[first1 + i])) {
                 S *to = result.data() + width * static_cast<std::size_t>(slice) + static_cast<std::size_t>(L.range.begin);
                 const S factor = element * fraction;
                 const S *from = L.data.data() + i * L.columns + j;
                 for (std::size_t k = 0; k < L.range.size(); k++) to[k] += factor * from[k * L.elements()];
               }
             }
         };
         add(L_D, k1, 0);
         add(L_K, 0, k3);
         const auto *z = duals && !L_KK.empty() ? duals->at({Side::last, C}).find(I) : nullptr;
         if (!z || z->empty()) continue;
         SlicedMatrix<S> z_transposed(k1, k3, z->range);
         for (int k = z->range.begin; k < z->range.end; k++)
           for (const auto i : range0(k1))
             for (const auto j : range0(k3)) z_transposed.slice(k)[i * k3 + j] = z->slice(k)[j * k1 + i];
         // Row-major with the row eps2
         add_product<S>(S(1), {z_transposed.data.data(), z->range.size(), k1 * k3, k1 * k3}, T::none, {L_KK.data.data(), L_KK.range.size(), k1 * k3, k1 * k3},
                        T::transpose, {result.data() + width * static_cast<std::size_t>(z->range.begin) + static_cast<std::size_t>(L_KK.range.begin),
                                       z->range.size(), L_KK.range.size(), width});
       }
     }
   }

   void process(const std::size_t n, const Duals *duals, Batch &batch, const std::size_t group, Composites &F) const {
     std::set<OperatorId> names, firsts;
     for (const auto *list : {&batch.three, &batch.four})
       for (const auto &t : *list) {
         names.insert(t.names.begin(), t.names.end());
         firsts.insert(t.names.front());
       }
     const auto c = load(n, names, firsts);
     std::vector<const typename decltype(batch.three_by_AB)::value_type *> groups;
     for (const auto &item : batch.three_by_AB) groups.push_back(&item);
     parallel_tasks(groups.size(), options.threads, [&](const std::size_t i) { shell_three(c, duals, groups[i]->first, groups[i]->second); });
     if (batch.four.empty()) return;
     Composites next;
     const auto empty = [&](const std::vector<Pair> &pairs, const Side side) {
       std::vector<SlicedOperator<S>> result;
       for (const auto &p : pairs)
         result.push_back({transfer(p), operators.at(p.first).fermionic() != operators.at(p.second).fermionic(),
                           n + 1 < length ? composite_range(n, side, side == Side::first ? p.first : p.second) : Range{}, {}});
       return result;
     };
     next.AB = empty(batch.AB, Side::first);
     next.CD = empty(batch.CD, Side::last);
     next.BC = empty(batch.BC, Side::first);
     shell_pairs(c, duals, batch, F, next);
     F.AB.clear();
     F.CD.clear();
     shell_middle(c, duals, batch, group, F, next);
     F = std::move(next);
   }

   [[nodiscard]] Batch make_batch(const std::vector<std::size_t> &indices, std::vector<std::vector<S>> *results) const {
     Batch batch;
     const auto position = [](std::vector<Pair> &list, const Pair &p) {
       const auto it = ranges::find(list, p);
       if (it != list.end()) return static_cast<std::size_t>(it - list.begin());
       list.push_back(p);
       return list.size() - 1;
     };
     const auto dual = [&](const Side side, const OperatorId &name) {
       if (ranges::find(batch.duals, DualId{side, name}) == batch.duals.end()) batch.duals.emplace_back(side, name);
     };
     for (const auto i : range0(indices.size())) {
       const auto &names = requests[indices[i]];
       Tuple t{indices[i], names, results ? &(*results)[i] : nullptr};
       dual(Side::first, names.front());
       dual(Side::last, names.back());
       if (names.size() == 3) {
         batch.three_by_AB[{names[0], names[1]}].push_back(t);
         batch.three.push_back(t);
       } else {
         t.left = position(batch.AB, {names[0], names[1]});
         t.right = position(batch.CD, {names[2], names[3]});
         const auto middle = position(batch.BC, {names[1], names[2]});
         batch.four_by_BC.resize(batch.BC.size());
         batch.four_by_BC[middle].push_back(t);
         batch.four.push_back(t);
       }
     }
     return batch;
   }

   void calculate(const std::vector<std::size_t> &indices, const std::size_t stride, const std::size_t group, std::vector<std::vector<S>> &results) const {
     auto batch = make_batch(indices, &results);
     Composites F;
     std::map<std::size_t, Duals> stored; // [n]: between the kept states of shell n
     const auto segment_end = [&](const std::size_t n) { return std::min((n / stride + 1) * stride, length) - 1; };
     // Fill 'stored' for the shells lowest..highest-1, given that of the shell 'highest' (none for the last one), and remove the
     // shells in between that are not selected by 'keep'.
     const auto backward = [&](const std::size_t highest, const std::size_t lowest, const auto &keep) {
       for (auto n = highest; n > lowest; n--) {
         const auto it = stored.find(n);
         stored[n - 1] = previous_duals(batch, n, it == stored.end() ? nullptr : &it->second);
         if (n < highest && !keep(n)) stored.erase(n);
       }
     };
     if (stride < length) backward(length - 1, segment_end(0), [&](const std::size_t n) { return segment_end(n) == n; });
     auto time = std::chrono::steady_clock::now();
     for (std::size_t n = 0; n < length; n++) {
       if (n % stride == 0) backward(segment_end(n), n, [](const std::size_t) { return true; });
       const auto it = stored.find(n);
       process(n, it == stored.end() ? nullptr : &it->second, batch, group, F);
       if (it != stored.end()) stored.erase(it);
       if (options.verbose) {
         const auto now = std::chrono::steady_clock::now();
         fmt::print("mpnrg: shell {}, {:.1f} s\n", shells.first() + n, std::chrono::duration<double>(now - time).count());
         std::fflush(stdout);
         time = now;
       }
     }
   }

   // Entry of psf.h5 without the energies. The weights beyond the grid are moved to its outermost bins.
   [[nodiscard]] PsfEntry entry(const OperatorTuple &names, std::vector<S> &w) const {
     PsfEntry e;
     e.operators = names;
     const auto axes = names.size() - 1;
     e.clamped_weight.assign(axes, 0.0);
     if (w.empty()) return e;
     // Position of (eps1, eps2, eps3): eps1 + width (eps3 + width eps2); of (eps1, eps2): eps1 + width eps2
     const auto third = axes == 3 ? width : 1, last = width - 1;
     const auto at = [&](const std::size_t i, const std::size_t j, const std::size_t k) -> S & { return w[i + width * (k + third * j)]; };
     S total{};
     for (const auto &x : w) total += x;
     e.total_weight = total;
     // Weights in the outermost slices of one axis, and then their addition to the next slices
     const auto outer = [&](const auto &f) {
       for (const auto a : range0(width))
         for (const auto b : range0(third))
           for (const auto end : {std::size_t{0}, last}) f(0, at(end, a, b), at(end ? end - 1 : 1, a, b));
       for (const auto a : range0(width))
         for (const auto b : range0(third))
           for (const auto end : {std::size_t{0}, last}) f(1, at(a, end, b), at(a, end ? end - 1 : 1, b));
       if (axes == 3)
         for (const auto a : range0(width))
           for (const auto b : range0(width))
             for (const auto end : {std::size_t{0}, last}) f(2, at(a, b, end), at(a, b, end ? end - 1 : 1));
     };
     outer([&e](const std::size_t axis, const S &x, const S &) { e.clamped_weight[axis] += x; });
     outer([](const std::size_t, S &x, S &next) {
       next += x;
       x = S{};
     });
     const auto stored = [](const S &x) { return std::abs(x) > smallest_stored_weight; };
     const auto peaks = static_cast<std::size_t>(ranges::count_if(w, stored));
     e.bins.reserve(peaks * axes);
     e.weights.reserve(peaks);
     for (const auto i : range0(width))
       for (const auto j : range0(width))
         for (const auto k : range0(third))
           if (const S &x = at(i, j, k); stored(x)) {
             e.bins.push_back(grid.bin(static_cast<int>(i)));
             e.bins.push_back(grid.bin(static_cast<int>(j)));
             if (axes == 3) e.bins.push_back(grid.bin(static_cast<int>(k)));
             e.weights.push_back(x);
           }
     return e;
   }

   // Estimate of memory and work

   template<typename F> void for_blocks(const std::size_t n, const Transfer shift, F &&f) const {
     for (const auto &[I, x1] : bases[n])
       if (const auto *x2 = find(bases[n], shift.bra(I)); x2 && x1.all) f(I, x1, *x2);
   }
   // Operations of SlicedPropagator::forward() for one slice
   [[nodiscard]] double forward_work(const std::size_t n, const Invar &bra, const Invar &ket, const std::size_t rows, const std::size_t columns) const {
     if (n == 0) return 0;
     double work = 0;
     for (std::size_t i = 0; i < Sym.nr_combs(); i++) {
       const auto *a = find(bases[n - 1], Sym.ancestor(bra, i)), *b = find(bases[n - 1], Sym.ancestor(ket, i));
       if (a && b) work += product_work<S>(a->kept, b->kept, columns) + product_work<S>(rows, a->kept, columns);
     }
     return work;
   }
   [[nodiscard]] double backward_work(const std::size_t n, const Invar &bra, const Invar &ket, const std::size_t rows, const std::size_t columns) const {
     if (n == 0) return 0;
     double work = 0;
     for (std::size_t i = 0; i < Sym.nr_combs(); i++) {
       const auto *a = find(bases[n - 1], Sym.ancestor(bra, i)), *b = find(bases[n - 1], Sym.ancestor(ket, i));
       if (a && b) work += product_work<S>(rows, columns, b->kept) + product_work<S>(a->kept, rows, b->kept);
     }
     return work;
   }

   [[nodiscard]] MultiPointEstimate estimate(const std::vector<std::size_t> &indices, const std::size_t stride, const std::size_t group) const {
     const auto batch = make_batch(indices, nullptr);
     const double tasks = double(options.threads);
     MultiPointEstimate e;
     e.stride = stride;
     e.group = group;
     std::vector<double> dual_size(length, 0); // of all Y and Z of a shell
     std::vector<double> dual_step(length, 0); // matrices for the calculation of one Y or Z
     double dual_work = 0;
     for (const auto &id : batch.duals)
       for (const auto n : range0(length)) {
         double step = 0;
         const double slices = double(dual_range(n, id).size()), previous = n ? double(dual_range(n - 1, id).size()) : 0;
         for_blocks(n, shift(id), [&](const Invar &I, const Sector &x1, const Sector &x2) {
           dual_size[n] += n + 1 < length ? bytes(slices * double(x1.kept * x2.kept)) : 0;
           step += 1.25 * bytes(previous * double(x1.active * x2.all));
           const auto label = shift(id).bra(I);
           dual_work += previous * (id.first == Side::first ? backward_work(n, I, label, x1.active, x2.all) : backward_work(n, label, I, x2.all, x1.active));
         });
         dual_step[n] = std::max(dual_step[n], step);
       }
     double results = 0, largest_result = 0, primitives = 0;
     for (const auto i : indices) {
       const auto size = std::pow(double(width), double(requests[i].size() - 1));
       results += bytes(size);
       largest_result = std::max(largest_result, size * (sizeof(S) + 2 * sizeof(double) + 3 * sizeof(int))); // conversion to PsfEntry
     }
     for (const auto &list : kept)
       for (const auto &op : list | ranges::views::values)
         for (const auto &m : op.blocks() | ranges::views::values) primitives += bytes(double(m.size()));
     double ends = 0; // duals at the ends of the segments
     if (stride < length)
       for (auto n = stride - 1; n + 1 < length; n += stride) ends += dual_size[n];
     e.work = dual_work * (stride < length ? 2 : 1);
     std::vector<double> F_size(length, 0);
     for (const auto n : range0(length)) {
       const auto &basis = bases[n];
       double shell_data = 0;
       for (const auto &x : basis | ranges::views::values) shell_data += bytes(double(x.all * x.all)) * (3.0 + 2.0 * double(kept[0].size()));
       double pairs = 0, middle = 0;
       if (!batch.four.empty()) {
         std::map<Invar, double> by_x1;
         double largest_factor = 0; // contract() copies parts of two of them
         struct Sizes {
           Range D, K1, K2;
         };
         std::vector<Sizes> left, right;
         const auto factors = [&](const Pair &p, const Side side, std::vector<Sizes> &sizes) {
           const auto &name = side == Side::first ? p.first : p.second;
           const auto local = local_ranges(n, side, name);
           const auto F = n ? composite_range(n - 1, side, name) : Range{}, dual = dual_range(n, {side, name}), next = composite_range(n, side, name);
           if (side == Side::first)
             sizes.push_back({hull(local.DX, F), hull(hull(local.KD, F), dual), hull(local.KD, F)});
           else
             sizes.push_back({hull(local.DX, F), hull(local.KD, F), dual});
           const auto shift3 = side == Side::first ? -transfer(p) : transfer(p);
           const auto &s = sizes.back();
           for_blocks(n, shift3, [&](const Invar &I, const Sector &x1, const Sector &x3) {
             const double size_D = bytes(double((x1.active - x1.kept) * x3.all * s.D.size())), size_K1 = bytes(double(x1.kept * x3.discarded() * s.K1.size()));
             largest_factor = std::max({largest_factor, size_D, size_K1});
             by_x1[I] += size_D + size_K1 + bytes(double(x1.kept * x3.discarded() * s.K2.size()))
                + bytes(double(x1.active * x3.all * F.size())) * std::min(1.0, 2 * tasks / double(batch.AB.size() + batch.CD.size()));
             if (n + 1 < length) F_size[n] += bytes(double(x1.kept * x3.kept * next.size()));
             const auto label = shift3.bra(I);
             e.work += double(F.size()) * (side == Side::first ? forward_work(n, I, label, x1.active, x3.all) : forward_work(n, label, I, x3.all, x1.active));
             e.work += product_work<S>(double((side == Side::first ? F.size() : 0) + dual.size()) * double(x1.kept), double(x1.kept), double(x3.discarded()));
           });
         };
         for (const auto &p : batch.AB) factors(p, Side::first, left);
         for (const auto &p : batch.CD) factors(p, Side::last, right);
         for (const auto &size : by_x1 | ranges::views::values) pairs = std::max(pairs, size);
         pairs += 2 * largest_factor * tasks;
         for (const auto &t : batch.four) {
           const auto &L = left[t.left], &R = right[t.right];
           for_blocks(n, -(transfer(t.names[0]) + transfer(t.names[1])), [&](const Invar &, const Sector &x1, const Sector &x3) {
             e.work += 2 * product_work<S>(double(L.D.size()), double((x1.active - x1.kept) * x3.all), double(R.D.size()))
                + 2 * product_work<S>(1, double(x1.kept * x3.discarded()), double(L.K1.size() * R.K1.size() + L.K2.size() * R.K2.size()));
           });
         }
         double current = 0; // of the pairs in memory at the same time
         for (const auto b : range0(batch.BC.size())) {
           const auto &p = batch.BC[b];
           if (b % group == 0) current = 0;
           const auto F = n ? composite_range(n - 1, Side::first, p.first) : Range{}, next = composite_range(n, Side::first, p.first);
           double blocks = 0, largest = 0, scratch = 0;
           for_blocks(n, transfer(p), [&](const Invar &I, const Sector &x3, const Sector &x2) {
             const auto size = bytes(double(x2.all * x3.all * F.size()));
             blocks += size;
             largest = std::max(largest, size);
             if (n + 1 < length) F_size[n] += bytes(double(x2.kept * x3.kept * next.size()));
             e.work += double(F.size()) * forward_work(n, transfer(p).bra(I), I, x2.all, x3.all);
           });
           for (const auto &t : batch.four_by_BC[b]) {
             const auto &A = t.names.front(), &D = t.names.back();
             const auto local_A = local_ranges(n, Side::first, A), local_D = local_ranges(n, Side::last, D);
             const auto Y = dual_range(n, {Side::first, A}), Z = dual_range(n, {Side::last, D});
             scratch += bytes(double(F.size()) * double(hull(local_A.all(), Y).size() * local_D.all().size() + local_A.KD.size() * Z.size()));
             for_blocks(n, -transfer(A), [&](const Invar &I, const Sector &x1, const Sector &x2) {
               const auto *x3 = find(basis, transfer(D).bra(I));
               if (!x3) return;
               const double rows = double(x1.kept) * double(F.size());
               e.work += product_work<S>(rows * double(Y.size()), double(x2.kept), double(local_D.KD.size()))
                  + product_work<S>(rows * double(local_A.KD.size()), double(x2.discarded()), double(local_D.KD.size()))
                  + product_work<S>(rows * double(local_A.KD.size()), double(x3->kept), double(Z.size()) + double(x2.discarded()))
                  + product_work<S>(double((x1.active - x1.kept) * F.size() * local_A.DX.size()), double(x2.all), double(local_D.DX.size()));
             });
           }
           current += blocks + 2 * largest + scratch;
           middle = std::max(middle, current);
         }
       }
       // Y and Z from this shell to the end of its segment
       const auto end = std::min((n / stride + 1) * stride, length);
       double duals = ends;
       for (auto m = n; m < end; m++) duals += dual_size[m];
       e.memory = std::max(e.memory, results + largest_result + primitives + shell_data + duals + (n ? F_size[n - 1] : 0) + F_size[n]
                                       + std::max({pairs, middle, dual_step[n] * std::min(tasks, double(batch.duals.size()))}));
     }
     return e;
   }

   // The fastest variant that fits is used.
   [[nodiscard]] MultiPointEstimate estimate(const std::vector<std::size_t> &indices) const {
     const auto segment = std::min(length, static_cast<std::size_t>(std::ceil(std::sqrt(double(length)))));
     MultiPointEstimate e;
     for (const auto group : {std::max<std::size_t>(options.threads, 1), std::size_t{1}})
       for (const auto stride : {length, segment}) {
         if (stride == length && !options.store_all_duals && segment < length) continue;
         e = estimate(indices, stride, group);
         if (e.memory <= options.memory) return e;
       }
     return e;
   }

   using Plan = std::vector<std::pair<std::vector<std::size_t>, MultiPointEstimate>>;

   void add_batches(Plan &plan, const std::vector<std::size_t> &indices) const {
     const auto e = estimate(indices);
     if (e.memory <= options.memory) {
       plan.emplace_back(indices, e);
       return;
     }
     if (indices.size() == 1)
       throw std::runtime_error(fmt::format("mpnrg: the partial spectral function of {} needs about {:.3g} GB of memory, and the limit is {:.3g} GB. Reduce "
                                            "mpnrg_bins, or increase mpnrg_memory if the computer has more memory.",
                                            fmt::join(requests[indices.front()], " "), e.memory / 1e9, options.memory / 1e9));
     const auto half = indices.begin() + static_cast<std::ptrdiff_t>(indices.size() / 2);
     add_batches(plan, {indices.begin(), half});
     add_batches(plan, {half, indices.end()});
   }

 public:
   // The references must remain valid. All requests have three or four operators. 'seed' is the basis of 'operators_'.
   MultiPoint(const Shells &shells_, const DiagInfo<S> &seed, const OperatorSet<S> &operators_, const std::vector<OperatorTuple> &requests_,
              const Symmetry<S> &Sym_, SliceGrid grid_, const MultiPointOptions &options_) :
     shells(shells_), operators(operators_), requests(requests_), Sym(Sym_), propagate(Sym_), sliced(Sym_), grid(std::move(grid_)), options(options_),
     length(shells_.last() - shells_.first() + 1), width(static_cast<std::size_t>(grid.size())) {
     for (const auto &names : requests) {
       if (names.size() != 3 && names.size() != 4) throw std::logic_error("mpnrg: MultiPoint calculates functions of three and four operators.");
       for (const auto &name : names) check_basis(operators.at(name), shell_dims(seed), &SectorDims::all);
     }
     prepare();
   }

   // Calls sink(index, entry) for each request, in an arbitrary order. The entries do not contain the energies of the bins.
   void run(const std::function<void(std::size_t, PsfEntry)> &sink) const {
     std::vector<std::size_t> indices;
     for (const auto k : range0(requests.size())) {
       Transfer sum;
       bool vanishes = false;
       for (const auto &name : requests[k]) {
         sum = sum + transfer(name);
         vanishes = vanishes || operators.at(name).empty();
       }
       std::vector<S> none;
       if (vanishes || sum != Transfer{})
         sink(k, entry(requests[k], none));
       else
         indices.push_back(k);
     }
     if (indices.empty()) return;
     ranges::sort(indices, {}, [this](const std::size_t k) { return std::make_pair(requests[k].size(), requests[k]); }); // similar ones together
     Plan plan;
     add_batches(plan, indices);
     if (options.verbose) {
       double memory = 0, work = 0;
       for (const auto &e : plan | ranges::views::values) {
         memory = std::max(memory, e.memory);
         work += e.work;
       }
       fmt::print("mpnrg: {} functions of three and four operators in {} {}: about {:.2g} GB of memory (limit {:.3g} GB), {:.2g} floating-point operations\n",
                  indices.size(), plan.size(), plan.size() == 1 ? "pass" : "passes", memory / 1e9, options.memory / 1e9, work);
       std::fflush(stdout);
     }
     for (const auto &[batch, e] : plan) {
       std::vector<std::vector<S>> results(batch.size());
       for (const auto i : range0(batch.size())) results[i].assign(requests[batch[i]].size() == 3 ? width * width : width * width * width, S{});
       calculate(batch, e.stride, e.group, results);
       for (const auto i : range0(batch.size())) {
         sink(batch[i], entry(requests[batch[i]], results[i]));
         results[i] = std::vector<S>(); // unlike = {}, this releases the memory
       }
     }
   }
};

// PSFs of three and four operators with exact energies, for chains without truncation: all states are discarded in the last shell, and
// the PSFs are single traces over its states. Calls sink(index, entry) for each request. 'memory' is the limit in bytes for one PSF.
template<scalar S, typename Shells>
void exact_multi_point(const Shells &shells, const DiagInfo<S> &seed, const OperatorSet<S> &operators, const std::vector<OperatorTuple> &requests,
                       const Symmetry<S> &Sym, const double memory, const std::function<void(std::size_t, PsfEntry)> &sink) {
  OperatorSet<S> needed;
  for (const auto &names : requests)
    for (const auto &name : names) needed.try_emplace(name, operators.at(name));
  Replay<S> replay(Sym, std::move(needed), seed);
  ShellData<S> shell;
  for (auto N = shells.first(); N <= shells.last(); N++) {
    shell = shells.shell(N);
    if (N < shells.last())
      for (const auto &eig : shell.diag.eigs())
        if (!eig.Drange().empty())
          throw std::invalid_argument(fmt::format("mpnrg_poles=true: partial spectral functions of three and four operators have exact energies only for "
                                                  "chains without truncation, but states are discarded in shell {}. Increase keep, or use the grid.", N));
    replay.advance(shell.diag, shell.substruct);
  }
  for (const auto k : range0(requests.size())) {
    const auto &names = requests[k];
    const auto axes = names.size() - 1;
    PsfEntry e;
    e.operators = names;
    e.clamped_weight.assign(axes, 0.0);
    Transfer sum;
    for (const auto &name : names) sum = sum + operators.at(name).transfer();
    // Subspaces and blocks between x1 = x5, x2, ...
    struct Path {
      std::vector<Invar> states;
      std::vector<const Matrix_traits<S> *> blocks;
    };
    std::vector<Path> paths;
    double peaks = 0;
    if (sum == Transfer{})
      for (const auto &I : shell.diag.subspaces()) {
        Path p{{I}, {}};
        double size = double(shell.diag.at(I).getnrall());
        for (const auto &name : names) {
          const auto &op = replay.at(name);
          const auto ket = (-op.transfer()).bra(p.states.back());
          const auto *block = op.find(ket);
          if (!block) break;
          p.blocks.push_back(block);
          p.states.push_back(ket);
          if (p.blocks.size() < names.size()) size *= double(size2(*block));
        }
        if (p.blocks.size() < names.size()) continue;
        paths.push_back(std::move(p));
        peaks += size;
      }
    if (const auto size = 2 * peaks * double(sizeof(std::complex<double>) + axes * sizeof(double)); size > memory)
      throw std::runtime_error(fmt::format("mpnrg: up to {:.2g} peaks with exact energies in the partial spectral function of {}, {:.3g} GB, and the limit is "
                                           "{:.3g} GB. Use a shorter chain, or the grid.", peaks, fmt::join(names, " "), size / 1e9, memory / 1e9));
    S total{};
    for (const auto &p : paths) {
      const DiscardedWeights<S> weights(shell, p.states.front());
      const auto energy = [&](const std::size_t j, const std::size_t i) { return shell.diag.at(p.states[j]).values.abs_zero(i); };
      const auto &A = *p.blocks[0], &B = *p.blocks[1], &C = *p.blocks[2];
      const auto add = [&](const S &w, const std::initializer_list<double> energies) {
        total += w;
        if (std::abs(w) <= smallest_stored_weight) return;
        e.energies.insert(e.energies.end(), energies);
        e.weights.push_back(w);
      };
      for (const auto i : range0(size1(A)))
        for (const auto j : range0(size2(A))) {
          const S a = weights[i] * A(i, j);
          if (a == S{}) continue;
          const auto E1 = energy(0, i), eps1 = energy(1, j) - E1;
          for (const auto l : range0(size2(B))) {
            const S ab = a * B(j, l);
            if (ab == S{}) continue;
            const auto eps2 = energy(2, l) - E1;
            if (axes == 2)
              add(ab * C(l, i), {eps1, eps2});
            else
              for (const auto m : range0(size2(C))) add(ab * C(l, m) * (*p.blocks[3])(m, i), {eps1, eps2, energy(3, m) - E1});
          }
        }
    }
    e.total_weight = total;
    sink(k, std::move(e));
  }
}

} // namespace NRG::mpnrg

#endif
