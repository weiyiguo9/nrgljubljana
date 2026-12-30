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
//
// Symmetry (algebra.hpp): with SU(2) spin, all operators are tensors with reduced matrix elements, and a function of four operators is
// S_K[A,B,C,D] = Tr[rho ((A x B)^K x (C x D)^K)^0] with the coupling channel K. The composites are tensors, too: F_AB and F_CD of rank K,
// and one F_BC for each rank K'. The products above contain the sum over the subspaces of the state between the two operators, with
// Algebra::product(), and the trace over x1 and x3 contains Algebra::trace(). The contributions with F_BC are first
// Tr[rho ((A x F_BC^K') x D)^0], with a product of these two factors for x1, x2, and x3, and then divided between the channels K with
// Algebra::recoupling(). Y_A and Z_D are tensors with the ranks of A and D. In QSZ each sum has one term, and all factors are 1.

#ifndef _mpnrg_multi_point_hpp_
#define _mpnrg_multi_point_hpp_

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <range/v3/all.hpp>

#include "../tasks.hpp"
#include "abelian_transfer.hpp"
#include "functions.hpp"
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

// Wall time spent in the parts of the calculation, in seconds
struct MultiPointTimes {
  double primitives = 0; // forward pass of the primitive operators
  double load = 0;       // reading a shell and propagating the operators to all its states
  double duals = 0;      // Y and Z
  double three = 0;      // PSFs of three operators
  double factors = 0;    // left and right factors, F_AB and F_CD
  double contract = 0;   // traces of the factors
  double middle = 0;     // F_BC
  double traces = 0;     // traces with F_BC

  // Calls f and adds its duration to 'total'.
  template<typename F> static void measure(double &total, F &&f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    total += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }
};

// 'Shells' provides first(), last() and shell(N), like Snapshot.
template<scalar S, typename Shells> class MultiPoint {
 private:
   using T = GemmTranspose;
   // Product of two operators with the transfer t
   struct Pair {
     OperatorId first, second;
     Transfer t;
     [[nodiscard]] auto operator<=>(const Pair &) const = default;
   };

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
     Transfer channel;          // of the product of the first two operators
     std::vector<S> *result;
     std::size_t left = 0, right = 0;
   };
   // PSFs of the same four operators in all channels
   struct MiddleTuple {
     OperatorId A, D;
     std::vector<std::pair<Transfer, std::vector<S> *>> results; // [channel]
   };
   // PSFs with the same operators B and C
   struct Middle {
     std::vector<std::size_t> BC; // products of B and C with all transfers, in Batch::BC
     std::vector<MiddleTuple> tuples;
   };
   struct Batch {
     std::vector<Tuple> three, four;
     std::vector<Pair> AB, CD, BC;      // of the PSFs of four operators
     std::map<Pair, std::vector<Tuple>> three_by_AB;
     std::vector<Middle> middles;
     std::vector<DualId> duals;
   };
   struct Composites {
     std::vector<SlicedOperator<S>> AB, CD, BC;
   };
   // The work of the parts of a batch as estimate() counts it. Each composite is calculated once for all functions that need it.
   struct BatchWork {
     std::vector<double> duals, AB, CD, BC;   // as in Batch
     std::vector<std::vector<double>> traces; // [middle][tuple]: with F_BC, for all channels of four operators
     std::map<Pair, double> three;            // as Batch::three_by_AB: the factors of A and B
     std::map<std::size_t, double> own;       // [request]: the traces of one function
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
   std::vector<CoupledTuple> requests;
   Propagator<S> propagate;
   SlicedPropagator<S> sliced;
   const Algebra &algebra;
   SliceGrid grid;
   MultiPointOptions options;
   std::size_t length;                                          // number of shells
   std::vector<Basis> bases;                                    // [shell], of all shells
   std::vector<std::map<OperatorId, TransferOperator<S>>> kept; // [shell]: primitive operators between the kept states before this shell
   struct SliceRanges {
     std::vector<LocalRanges> local;     // [shell]
     std::vector<Range> dual, composite; // [shell]
   };
   std::map<Transfer, SliceRanges> slice_ranges; // by the shift between the two subspaces; the estimates ask for them very often
   std::size_t width;                                           // number of slices
  mutable MultiPointTimes times;                               // updated outside of the parallel loops

   // The order in which run() passes the requests on: first those that vanish, then the others by size, operators and channel. Results that
   // are stored and passed on later must follow it, because sums of several functions depend on the order of the terms at rounding.
 public:
   [[nodiscard]] static std::vector<std::size_t> sink_order(const OperatorSet<S> &operators, const std::vector<CoupledTuple> &requests) {
     std::vector<std::size_t> order, others;
     for (const auto k : range0(requests.size())) {
       const auto &[names, channel] = requests[k];
       std::vector<Transfer> transfers;
       bool vanishes = false;
       for (const auto &name : names) {
         transfers.push_back(operators.at(name).transfer());
         vanishes = vanishes || operators.at(name).empty();
       }
       const auto channels = operators.at(names.front()).algebra().channels(transfers);
       (vanishes || ranges::find(channels, channel) == channels.end() ? order : others).push_back(k);
     }
     ranges::sort(others, {}, [&requests](const std::size_t k) { return std::tuple(requests[k].names.size(), requests[k].names, requests[k].channel); });
     order.insert(order.end(), others.begin(), others.end());
     return order;
   }

 private:
   // Similar requests together, so that they share composites when they are divided
   void sort_requests(std::vector<std::size_t> &indices) const {
     ranges::sort(indices, {}, [this](const std::size_t k) { return std::tuple(requests[k].names.size(), requests[k].names, requests[k].channel); });
   }
   [[nodiscard]] std::vector<std::size_t> sorted_requests() const {
     std::vector<std::size_t> indices(requests.size());
     std::iota(indices.begin(), indices.end(), std::size_t{0});
     sort_requests(indices);
     return indices;
   }

   [[nodiscard]] static double bytes(const double elements) { return elements * sizeof(S); }
   [[nodiscard]] Transfer transfer(const OperatorId &name) const { return operators.at(name).transfer(); }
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
     for (const auto &request : requests)
       for (const auto &name : request.names) needed.try_emplace(name, operators.at(name));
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
     for (const auto &name : needed | ranges::views::keys)
       for (const auto side : {Side::first, Side::last}) {
         const auto [it, is_new] = slice_ranges.try_emplace(shift({side, name}));
         if (!is_new) continue;
         auto &r = it->second;
         for (const auto n : range0(length)) r.local.push_back(find_local_ranges(n, it->first));
         for (const auto n : range0(length)) {
           Range dual, composite;
           for (std::size_t m = n + 1; m < length; m++) dual = hull(dual, r.local[m].all());
           for (std::size_t m = 0; m <= n; m++) composite = hull(composite, r.local[m].KD);
           r.dual.push_back(dual);
           r.composite.push_back(composite);
         }
       }
   }

   // f(I1, x1, x2) or f(I1, x1, x2, I2) for all pairs of subspaces with I2 = I1 + shift
   template<typename F> void for_blocks(const std::size_t n, const Transfer shift, F &&f) const {
     for (const auto &[I, x1] : bases[n]) {
       if (!x1.all) continue;
       for (const auto &label : algebra.bras(shift, I)) {
         const auto *x2 = find(bases[n], label);
         if (!x2) continue;
         if constexpr (std::is_invocable_v<F, const Invar &, const Sector &, const Sector &, const Invar &>)
           f(I, x1, *x2, label);
         else
           f(I, x1, *x2);
       }
     }
   }

   // Ranges of slices

   // x2 = x1 + shift
   [[nodiscard]] LocalRanges find_local_ranges(const std::size_t n, const Transfer shift) const {
     LocalRanges r;
     for_blocks(n, shift, [&](const Invar &, const Sector &x1, const Sector &x2) {
       if (x1.kept && x2.discarded()) r.KD = hull(r.KD, grid.range(x2.E[x2.kept] - x1.E[x1.kept - 1], x2.E.back() - x1.E.front()));
       if (x1.active > x1.kept) r.DX = hull(r.DX, grid.range(x2.E.front() - x1.E[x1.active - 1], x2.E.back() - x1.E[x1.kept]));
     });
     return r;
   }
   [[nodiscard]] Transfer shift(const DualId &id) const { return id.first == Side::first ? algebra.conjugate(transfer(id.second)) : transfer(id.second); }
   // The following three are tabulated by prepare() for the operators of the requests.
   [[nodiscard]] const LocalRanges &local_ranges(const std::size_t n, const Side side, const OperatorId &name) const {
     return slice_ranges.at(shift({side, name})).local[n];
   }
   // Of Y or Z between the kept states of shell n: the hull of the local ranges of the later shells
   [[nodiscard]] Range dual_range(const std::size_t n, const DualId &id) const { return slice_ranges.at(shift(id)).dual[n]; }
   // Of F between the kept states of shell n: the hull of the ranges KD up to this shell. 'side' and 'name' describe the sliced operator.
   [[nodiscard]] Range composite_range(const std::size_t n, const Side side, const OperatorId &name) const {
     return slice_ranges.at(shift({side, name})).composite[n];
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
     const auto insert_kept = [&](const Invar &bra, const Invar &ket, SlicedMatrix<S> &y) {
       const auto *old = later ? later->find(bra, ket) : nullptr;
       if (!old) return;
       for (int k = old->range.begin; k < old->range.end; k++)
         for (const auto i : range0(old->rows)) std::copy_n(old->slice(k) + i * old->columns, old->columns, y.slice(k) + i * y.columns);
     };
     const auto *rho_A = id.first == Side::first ? &c.rho_op.at(id.second) : nullptr;
     // Rows x1, columns x2
     const auto first_block = [&](const Invar &bra, const Invar &ket, const Sector &x1, const Sector &x2) {
       if (!x1.active) return;
       SlicedMatrix<S> y(x1.active, x2.all, Y.range);
       if (const auto *m = rho_A->find(bra, ket))
         for (const auto i : range0(x1.active))
           for (std::size_t j = i < x1.kept ? x2.kept : 0; j < x2.all; j++)
             for (const auto &[slice, fraction] : grid.split(x2.E[j] - x1.E[i])) y.slice(slice)[i * y.columns + j] += (*m)(i, j) * fraction;
       insert_kept(bra, ket, y);
       Y.blocks.emplace(Twoinvar(bra, ket), std::move(y));
     };
     // Rows x2, columns x1
     const auto last_block = [&](const Invar &bra, const Invar &ket, const Sector &x2, const Sector &x1) {
       if (!x1.active) return;
       SlicedMatrix<S> y(x2.all, x1.active, Y.range);
       if (const auto *m = op.find(bra, ket))
         for (const auto i : range0(x2.all)) {
           for (std::size_t j = x1.kept; j < x1.active; j++)
             for (const auto &[slice, fraction] : grid.split(x2.E[i] - x1.E[j]))
               y.slice(slice)[i * y.columns + j] += (*m)(i, j) * fraction * x1.weights[j];
           if (i < x2.kept) continue;
           for (const auto j : range0(x1.kept)) {
             const auto &rho = c.data.rho.at(ket);
             for (const auto &[slice, fraction] : grid.split(x2.E[i] - x1.E[j])) {
               const S factor = (*m)(i, j) * fraction;
               S *to = y.slice(slice) + i * y.columns;
               for (const auto r : range0(x1.kept)) to[r] += factor * rho(j, r);
             }
           }
         }
       insert_kept(bra, ket, y);
       Y.blocks.emplace(Twoinvar(bra, ket), std::move(y));
     };
     for (const auto &[ket, sector] : basis) {
       if (!sector.all) continue;
       for (const auto &bra : algebra.bras(op.transfer(), ket))
         if (const auto *row_sector = find(basis, bra)) {
           if (id.first == Side::first)
             first_block(bra, ket, *row_sector, sector);
           else
             last_block(bra, ket, *row_sector, sector);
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
     Current c;
     MultiPointTimes::measure(times.load, [&] { c = load(n, names, with_rho); });
     std::vector<SlicedOperator<S>> list(batch.duals.size());
     MultiPointTimes::measure(times.duals, [&] {
       parallel_tasks(list.size(), options.threads, [&](const std::size_t i) {
         list[i] = previous_dual(c, batch.duals[i], later ? &later->at(batch.duals[i]) : nullptr);
       });
     });
     Duals result;
     for (const auto i : range0(list.size())) result.emplace(batch.duals[i], std::move(list[i]));
     return result;
   }

   // Traces

   // result(eps1, eps2, eps3) += factor sum L(eps1)_13 R(eps3)_13 with the energy eps2 = E_3 - E_1; R is the transposed right factor.
   void contract(const SlicedMatrix<S> &L, const SlicedMatrix<S> &R, const double *E1, const double *E3, const double factor,
                 std::vector<S> &result) const {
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
     const S alpha(factor), one(1);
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
       call_gemm(&trans, &none, &n1, &n3, &inner, &alpha, left.data(), &inner, right.data(), &inner, &one,
                 result.data() + static_cast<std::size_t>(L.range.begin) + width * (static_cast<std::size_t>(R.range.begin) + width * k), &ld);
     }
   }

   // Left factors for x1 and x3 in two subspaces, and the contribution of the shell to F_AB
   [[nodiscard]] Factors left_factors(const Current &c, const Duals *duals, const Invar &I, const Invar &x3_label, const Pair &pair,
                                      const SlicedOperator<S> *F, SlicedOperator<S> &F_next) const {
     Factors f;
     const auto &basis = bases[c.n];
     const auto &A = pair.first, &B = pair.second;
     const auto *x1 = find(basis, I), *x3 = find(basis, x3_label);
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
     const auto k1 = x1->kept, k3 = x3->kept, d3 = x3->discarded();
     const auto *Y = duals ? &duals->at({Side::first, A}) : nullptr;
     SlicedMatrix<S> next;
     if (x1->active > k1) {
       f.D = SlicedMatrix<S>(x1->active - k1, x3->all, hull(local.DX, F_range));
       add_F(f.D, k1, 0, &x1->weights);
     }
     if (k1 && d3) {
       f.K2 = SlicedMatrix<S>(k1, d3, hull(local.KD, F_range));
       add_F(f.K2, 0, k3, nullptr);
       f.K1 = SlicedMatrix<S>(k1, d3, hull(f.K2.range, Y ? Y->range : Range{}));
       if (!from_F.empty())
         for (int k = F_range.begin; k < F_range.end; k++)
           add_product<S>(S(1), view<S>(c.data.rho.at(I)), T::none, {from_F.slice(k) + k3, k1, d3, from_F.columns}, T::none,
                          {f.K1.slice(k), k1, d3, d3});
     }
     if (k1 && k3 && !F_next.range.empty()) {
       next = SlicedMatrix<S>(k1, k3, F_next.range);
       add_F(next, 0, 0, nullptr);
     }
     for (const auto &x2_label : algebra.kets(transfer(A), I)) {
       const auto *x2 = find(basis, x2_label);
       const auto factor = x2 ? algebra.product(I, x2_label, x3_label, transfer(A), transfer(B), pair.t) : 0.0;
       if (factor == 0.0) continue;
       const auto *a = c.op.at(A).find(I, x2_label), *rho_a = c.rho_op.at(A).find(I, x2_label), *b = c.op.at(B).find(x2_label, x3_label);
       if (!b) continue; // Y can have blocks in which A vanishes
       const auto k2 = x2->kept, d2 = x2->discarded();
       if (!f.D.empty() && a)
         add_sliced_product<S>(grid, view<S>(*rho_a).part(k1, x1->active - k1, 0, x2->all), &x1->E[k1], x2->E.data(), view<S>(*b), f.D, factor);
       if (k1 && d3) {
         if (a && d2) {
           const auto b_DD = view<S>(*b).part(k2, d2, k3, d3);
           add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], b_DD, f.K2, factor);
           add_sliced_product<S>(grid, view<S>(*rho_a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], b_DD, f.K1, factor);
         }
         const auto *y = Y && k2 ? Y->find(I, x2_label) : nullptr;
         if (y && !y->empty())
           for (int k = y->range.begin; k < y->range.end; k++)
             add_product<S>(S(factor), {y->slice(k), k1, k2, k2}, T::none, view<S>(*b).part(0, k2, k3, d3), T::none, {f.K1.slice(k), k1, d3, d3});
       }
       if (!next.empty() && a && d2)
         add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1->E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, 0, k3), next, factor);
     }
     if (!next.empty()) F_next.blocks.emplace(Twoinvar(I, x3_label), std::move(next));
     return f;
   }

   // Transposed right factors for x1 and x3 in two subspaces, and the contribution of the shell to F_CD
   [[nodiscard]] Factors right_factors(const Current &c, const Duals *duals, const Invar &I, const Invar &x3_label, const Pair &pair,
                                       const SlicedOperator<S> *F, SlicedOperator<S> &F_next) const {
     Factors f;
     const auto &basis = bases[c.n];
     const auto &C = pair.first, &D = pair.second;
     const auto *x1 = find(basis, I), *x3 = find(basis, x3_label);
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
     const auto k1 = x1->kept, k3 = x3->kept, d3 = x3->discarded();
     const auto *Z = duals ? &duals->at({Side::last, D}) : nullptr;
     SlicedMatrix<S> next;
     if (x1->active > k1) {
       f.D = SlicedMatrix<S>(x1->active - k1, x3->all, hull(local.DX, F_range));
       add_F(f.D, k1, 0);
     }
     if (k1 && d3) {
       f.K1 = SlicedMatrix<S>(k1, d3, hull(local.KD, F_range));
       add_F(f.K1, 0, k3);
     }
     if (k1 && k3 && !F_next.range.empty()) {
       next = SlicedMatrix<S>(k1, k3, F_next.range);
       add_F(next, 0, 0);
     }
     for (const auto &x4_label : algebra.bras(transfer(D), I)) {
       const auto *x4 = find(basis, x4_label);
       const auto factor = x4 ? algebra.product(x3_label, x4_label, I, transfer(C), transfer(D), pair.t) : 0.0;
       if (factor == 0.0) continue;
       const auto *op_d = c.op.at(D).find(x4_label, I), *op_c = c.op.at(C).find(x3_label, x4_label);
       if (!op_c) continue;
       const Matrix_traits<S> c_transposed = op_c->transpose();
       const auto k4 = x4->kept, d4 = x4->discarded();
       if (!f.D.empty() && op_d)
         add_sliced_product_transposed<S>(grid, view<S>(c_transposed), view<S>(*op_d).part(0, x4->all, k1, x1->active - k1), x4->E.data(),
                                          &x1->E[k1], f.D, factor);
       if (k1 && d3) {
         if (op_d && d4)
           add_sliced_product_transposed<S>(grid, view<S>(c_transposed).part(k4, d4, k3, d3), view<S>(*op_d).part(k4, d4, 0, k1), &x4->E[k4],
                                            x1->E.data(), f.K1, factor);
         const auto *z = Z && k4 ? Z->find(x4_label, I) : nullptr;
         if (z && !z->empty()) {
           if (f.K2.empty()) f.K2 = SlicedMatrix<S>(k1, d3, Z->range);
           for (int k = z->range.begin; k < z->range.end; k++)
             add_product<S>(S(factor), {z->slice(k), k4, k1, k1}, T::transpose, view<S>(c_transposed).part(0, k4, k3, d3), T::none,
                            {f.K2.slice(k), k1, d3, d3});
         }
       }
       if (!next.empty() && op_d && d4)
         add_sliced_product_transposed<S>(grid, view<S>(c_transposed).part(k4, d4, 0, k3), view<S>(*op_d).part(k4, d4, 0, k1), &x4->E[k4],
                                          x1->E.data(), next, factor);
     }
     if (!next.empty()) {
       SlicedMatrix<S> block(k3, k1, F_next.range);
       for (int k = next.range.begin; k < next.range.end; k++)
         for (const auto i : range0(k1))
           for (const auto j : range0(k3)) block.slice(k)[j * k1 + i] = next.slice(k)[i * k3 + j];
       F_next.blocks.emplace(Twoinvar(x3_label, I), std::move(block));
     }
     return f;
   }

   // Contributions with F_AB and F_CD, and without composites
   void shell_pairs(const Current &c, const Duals *duals, Batch &batch, Composites &F, Composites &next) const {
     const auto &basis = bases[c.n];
     using FactorList = std::vector<std::pair<Invar, Factors>>; // [x3]
     std::vector<FactorList> left(batch.AB.size()), right(batch.CD.size());
     for (const auto &[I, x1] : basis) {
       if (!x1.active) continue;
       const auto factors_start = std::chrono::steady_clock::now();
       parallel_tasks(left.size() + right.size(), options.threads, [&, &label = I](const std::size_t i) {
         if (i < left.size()) {
           const auto &pair = batch.AB[i];
           left[i].clear();
           for (const auto &x3 : algebra.kets(pair.t, label))
             if (find(basis, x3)) left[i].emplace_back(x3, left_factors(c, duals, label, x3, pair, c.n ? &F.AB[i] : nullptr, next.AB[i]));
         } else {
           const auto j = i - left.size();
           const auto &pair = batch.CD[j];
           right[j].clear();
           for (const auto &x3 : algebra.bras(pair.t, label))
             if (find(basis, x3)) right[j].emplace_back(x3, right_factors(c, duals, label, x3, pair, c.n ? &F.CD[j] : nullptr, next.CD[j]));
         }
       });
       times.factors += std::chrono::duration<double>(std::chrono::steady_clock::now() - factors_start).count();
      const auto contract_start = std::chrono::steady_clock::now();
      parallel_tasks(batch.four.size(), options.threads, [&, &label = I, &sector = x1](const std::size_t i) {
         auto &t = batch.four[i];
         const auto &L_list = left[t.left], &R_list = right[t.right];
         if (L_list.size() != R_list.size()) throw std::logic_error("mpnrg: the factors have different subspaces.");
         for (const auto k : range0(L_list.size())) {
           const auto &x3_label = L_list[k].first;
           if (x3_label != R_list[k].first) throw std::logic_error("mpnrg: the factors have different subspaces.");
           const auto &x3 = basis.at(x3_label);
           const auto &L = L_list[k].second, &R = R_list[k].second;
           const auto factor = algebra.trace(label, x3_label, t.channel);
           contract(L.D, R.D, sector.E.data() + sector.kept, x3.E.data(), factor, *t.result);
           contract(L.K1, R.K1, sector.E.data(), x3.E.data() + x3.kept, factor, *t.result);
           contract(L.K2, R.K2, sector.E.data(), x3.E.data() + x3.kept, factor, *t.result);
         }
       });
       times.contract += std::chrono::duration<double>(std::chrono::steady_clock::now() - contract_start).count();
     }
   }

   // F_BC with x2 and x3 in two subspaces, between all states: column-major [x2 + n2 (eps21 + n21 x3)]
   struct MiddleBlock {
     Invar x3, x2;
     std::vector<S> data;
     std::optional<SlicedMatrix<S>> next; // contribution to F_BC between the kept states of this shell
   };

   [[nodiscard]] MiddleBlock middle_block(const Current &c, const Pair &pair, const Invar &x2_label, const Invar &x3_label, const SlicedOperator<S> *F,
                                          const Range &next_range) const {
     const auto &basis = bases[c.n];
     const auto &B = pair.first, &C = pair.second;
     MiddleBlock result{x3_label, x2_label, {}, {}};
     const auto &x3 = basis.at(x3_label);
     const auto *x2 = find(basis, x2_label);
     if (!x2 || !x3.all) return result;
     const auto n2 = x2->all, k2 = x2->kept, k3 = x3.kept;
     const auto block = F && !F->range.empty() ? sliced.forward(c.data.diag, *F, x2_label, x3_label, n2, x3.all) : SlicedMatrix<S>{};
     if (k2 && k3 && !next_range.empty()) {
       auto &next = result.next.emplace(k2, k3, next_range);
       if (!block.empty())
         for (int k = block.range.begin; k < block.range.end; k++)
           for (const auto i : range0(k2)) std::copy_n(block.slice(k) + i * block.columns, k3, next.slice(k) + i * k3);
       for (const auto &middle_label : algebra.bras(transfer(C), x3_label)) {
         const auto *middle = find(basis, middle_label);
         const auto factor = middle ? algebra.product(x2_label, middle_label, x3_label, transfer(B), transfer(C), pair.t) : 0.0;
         if (factor == 0.0) continue;
         const auto *b = c.op.at(B).find(x2_label, middle_label), *op_c = c.op.at(C).find(middle_label, x3_label);
         if (b && op_c && middle->discarded())
           add_sliced_product<S>(grid, view<S>(*b).part(0, k2, middle->kept, middle->discarded()), x2->E.data(), &middle->E[middle->kept],
                                 view<S>(*op_c).part(middle->kept, middle->discarded(), 0, k3), next, factor);
       }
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

   // Contributions with one F_BC of PSFs with the same B, C, and D. 'range' contains the slices of F_BC.
   void shell_middle(const Current &c, const Duals *duals, const std::vector<MiddleBlock> &blocks, const Range &range, const Pair &pair,
                     const std::vector<const MiddleTuple *> &tuples) const {
     const auto &basis = bases[c.n];
     const auto &D = tuples.front()->D;
     const auto conjugate_D = algebra.conjugate(transfer(D));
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
       const auto &A = t->A;
       const auto local_A = local_ranges(c.n, Side::first, A);
       with_D.emplace_back(hull(local_A.all(), duals ? duals->at({Side::first, A}).range : Range{}), local_D.all(), n21);
       with_Z.emplace_back(local_A.KD, Z_D ? Z_D->range : Range{}, n21);
     }
     std::vector<S> product, z_column, row, bare, y_row, through_D, part, fractions; // reused, to avoid frequent allocations
     const auto add_block = [&](const MiddleBlock &block, const Invar &x1_label) {
       const auto &x2 = basis.at(block.x2), &x3 = basis.at(block.x3);
       const auto *x1 = find(basis, x1_label);
       if (!x1 || !x1->active) return;
       const auto n2 = x2.all, k2 = x2.kept, d2 = x2.discarded(), n3 = x3.all, k3 = x3.kept, size = n2 * n21;
       const auto *d = c.op.at(D).find(block.x3, x1_label);
       const auto *Z = Z_D && k3 ? Z_D->find(block.x3, x1_label) : nullptr;
       if (Z && Z->empty()) Z = nullptr;
       struct First {
         const Matrix_traits<S> *a, *rho_a;
         const SlicedMatrix<S> *Y;
         double factor; // of the subspaces x1, x2, x3
       };
       std::vector<First> firsts;
       bool contributes = false;
       for (const auto *t : tuples) {
         const auto &A = t->A;
         const auto factor = algebra.product(x1_label, block.x2, block.x3, transfer(A), pair.t, conjugate_D) * algebra.trace(x1_label, block.x3, conjugate_D);
         if (factor == 0.0) {
           firsts.push_back({nullptr, nullptr, nullptr, 0.0});
           continue;
         }
         contributes = true;
         const auto *Y = duals && k2 ? duals->at({Side::first, A}).find(x1_label, block.x2) : nullptr;
         firsts.push_back({c.op.at(A).find(x1_label, block.x2), c.rho_op.at(A).find(x1_label, block.x2), Y && !Y->empty() ? Y : nullptr, factor});
       }
       if (!contributes) return;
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
                 row[position] += (*f.rho_a)(s, j) * fraction * f.factor;
                 if (!bare.empty()) bare[position] += (*f.a)(s, j) * fraction * f.factor;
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
             if (f.factor != 1.0)
               for (auto &x : y_row) x *= f.factor;
             accumulate(T::transpose, f.Y->range.size(), n21 * range3.size(), k2, y_row.data(), k2, product.data(), n2,
                        with_D[i].at(f.Y->range.begin, range3.begin), with_D[i].eps1.size());
           }
         }
       }
     };
     for (const auto &block : blocks)
       if (!block.data.empty())
         for (const auto &x1_label : algebra.kets(transfer(D), block.x3)) add_block(block, x1_label);
     // eps2 = eps1 + (eps2-eps1): the sum of the two grid points is split over the grid like any energy.
     for (const auto i : range0(tuples.size()))
       for (const auto &[channel, target] : tuples[i]->results) {
         const auto recoupling = algebra.recoupling(transfer(tuples[i]->A), transfer(pair.first), transfer(pair.second), transfer(D), channel, pair.t);
         if (recoupling == 0.0) continue;
         auto &result = *target;
         for (const auto *w : {&with_D[i], &with_Z[i]}) {
           if (w->data.empty()) continue;
           const auto n1 = w->eps1.size();
           for (const auto a : range0(n1))
             for (const auto b : range0(n21)) {
               const auto slice1 = static_cast<std::size_t>(w->eps1.begin) + a;
               const auto sum = grid.energy(w->eps1.begin + static_cast<int>(a)) + grid.energy(range.begin + static_cast<int>(b));
               for (const auto &[slice, fraction] : grid.split(sum))
                 for (const auto e : range0(w->eps3.size()))
                   result[slice1 + width * (static_cast<std::size_t>(w->eps3.begin) + e + width * static_cast<std::size_t>(slice))] +=
                     recoupling * fraction * w->data[a + n1 * (b + n21 * e)];
             }
         }
       }
   }

   // All contributions with F_BC, for 'group' pairs B, C at a time
   void shell_middle(const Current &c, const Duals *duals, const Batch &batch, const std::size_t group, const Composites &F, Composites &next) const {
     for (std::size_t begin = 0; begin < batch.middles.size(); begin += group) {
       const auto end = std::min(begin + group, batch.middles.size());
       struct BlockTask {
         std::size_t pair;
         Invar x2, x3;
         double work;
       };
       std::vector<BlockTask> block_tasks;
       for (auto m = begin; m < end; m++)
         for (const auto p : batch.middles[m].BC)
           for_blocks(c.n, batch.BC[p].t, [&, pair = p](const Invar &x3_label, const Sector &x3, const Sector &x2, const Invar &x2_label) {
             block_tasks.push_back({pair, x2_label, x3_label, double(x2.all * x3.all)});
           });
       ranges::stable_sort(block_tasks, ranges::greater{}, &BlockTask::work);
       std::vector<MiddleBlock> blocks(block_tasks.size());
       MultiPointTimes::measure(times.middle, [&] {
         parallel_tasks(blocks.size(), options.threads, [&](const std::size_t i) {
           const auto &[p, x2, x3, work] = block_tasks[i];
           blocks[i] = middle_block(c, batch.BC[p], x2, x3, c.n ? &F.BC[p] : nullptr, next.BC[p].range);
         });
       });
       std::map<std::size_t, std::vector<MiddleBlock>> by_pair;
       for (const auto i : range0(blocks.size())) {
         const auto p = block_tasks[i].pair;
         if (blocks[i].next) next.BC[p].blocks.emplace(Twoinvar(blocks[i].x2, blocks[i].x3), std::move(*blocks[i].next));
         by_pair[p].push_back(std::move(blocks[i]));
       }
       if (c.n == 0) continue;
       // Each PSF belongs to one task, with all channels of B and C, so that the sum has always the same order.
       struct TupleTask {
         std::size_t middle;
         std::vector<const MiddleTuple *> tuples;
       };
       std::vector<TupleTask> tuple_tasks;
       for (auto m = begin; m < end; m++) {
         std::map<OperatorId, std::vector<const MiddleTuple *>> by_D;
         for (const auto &t : batch.middles[m].tuples) by_D[t.D].push_back(&t);
         for (auto &tuples : by_D | ranges::views::values) tuple_tasks.push_back({m, std::move(tuples)});
       }
       ranges::stable_sort(tuple_tasks, ranges::greater{}, [](const auto &t) { return t.tuples.size(); });
       MultiPointTimes::measure(times.traces, [&] {
         parallel_tasks(tuple_tasks.size(), options.threads, [&](const std::size_t i) {
           const auto &[m, tuples] = tuple_tasks[i];
           for (const auto p : batch.middles[m].BC)
             if (const auto it = by_pair.find(p); it != by_pair.end() && !F.BC[p].range.empty()) shell_middle(c, duals, it->second, F.BC[p].range, batch.BC[p], tuples);
         });
       });
     }
   }

   // PSFs of three operators with the same A and B
   void shell_three(const Current &c, const Duals *duals, const Pair &pair, const std::vector<Tuple> &tuples) const {
     const auto &basis = bases[c.n];
     const auto &A = pair.first, &B = pair.second;
     const auto local = local_ranges(c.n, Side::first, A);
     const auto *Y = duals ? &duals->at({Side::first, A}) : nullptr;
     for_blocks(c.n, algebra.conjugate(pair.t), [&](const Invar &I, const Sector &x1, const Sector &x3_sector, const Invar &x3_label) {
       const auto *x3 = &x3_sector;
       if (!x1.active) return;
       const auto k1 = x1.kept, k3 = x3->kept, d3 = x3->discarded(), d1 = x1.active - k1;
       SlicedMatrix<S> L_D, L_K, L_KK;
       for (const auto &x2_label : algebra.kets(transfer(A), I)) {
         const auto *x2 = find(basis, x2_label);
         const auto factor = x2 ? algebra.product(I, x2_label, x3_label, transfer(A), transfer(B), pair.t) : 0.0;
         if (factor == 0.0) continue;
         const auto *a = c.op.at(A).find(I, x2_label), *rho_a = c.rho_op.at(A).find(I, x2_label), *b = c.op.at(B).find(x2_label, x3_label);
         if (!b) continue; // Y can have blocks in which A vanishes
         const auto k2 = x2->kept, d2 = x2->discarded();
         if (d1 && rho_a) {
           if (L_D.empty()) L_D = SlicedMatrix<S>(d1, x3->all, local.DX);
           add_sliced_product<S>(grid, view<S>(*rho_a).part(k1, d1, 0, x2->all), &x1.E[k1], x2->E.data(), view<S>(*b), L_D, factor);
         }
         if (k1 && d3) {
           if (L_K.empty()) L_K = SlicedMatrix<S>(k1, d3, hull(local.KD, Y ? Y->range : Range{}));
           if (d2 && rho_a)
             add_sliced_product<S>(grid, view<S>(*rho_a).part(0, k1, k2, d2), x1.E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, k3, d3), L_K, factor);
           const auto *y = Y && k2 ? Y->find(I, x2_label) : nullptr;
           if (y && !y->empty())
             for (int k = y->range.begin; k < y->range.end; k++)
               add_product<S>(S(factor), {y->slice(k), k1, k2, k2}, T::none, view<S>(*b).part(0, k2, k3, d3), T::none, {L_K.slice(k), k1, d3, d3});
         }
         if (k1 && k3 && d2 && duals && a) {
           if (L_KK.empty()) L_KK = SlicedMatrix<S>(k1, k3, local.KD);
           add_sliced_product<S>(grid, view<S>(*a).part(0, k1, k2, d2), x1.E.data(), &x2->E[k2], view<S>(*b).part(k2, d2, 0, k3), L_KK, factor);
         }
       }
       const auto trace = algebra.trace(I, x3_label, pair.t);
       for (const auto &t : tuples) {
         const auto &C = t.names.back();
         auto &result = *t.result;
         const auto *op_c = c.op.at(C).find(x3_label, I);
         const auto add = [&](const SlicedMatrix<S> &L, const std::size_t first1, const std::size_t first3) {
           if (L.empty() || !op_c) return;
           for (const auto i : range0(L.rows))
             for (const auto j : range0(L.columns)) {
               const S element = (*op_c)(first3 + j, first1 + i) * trace;
               if (element == S{}) continue;
               for (const auto &[slice, fraction] : grid.split(x3->E[first3 + j] - x1.E[first1 + i])) {
                 S *to = result.data() + width * static_cast<std::size_t>(slice) + static_cast<std::size_t>(L.range.begin);
                 const S factor = element * fraction;
                 const S *from = L.data.data() + i * L.columns + j;
                 for (std::size_t k = 0; k < L.range.size(); k++) to[k] += factor * from[k * L.elements()];
               }
             }
         };
         add(L_D, k1, 0);
         add(L_K, 0, k3);
         const auto *z = duals && !L_KK.empty() ? duals->at({Side::last, C}).find(x3_label, I) : nullptr;
         if (!z || z->empty()) continue;
         SlicedMatrix<S> z_transposed(k1, k3, z->range);
         for (int k = z->range.begin; k < z->range.end; k++)
           for (const auto i : range0(k1))
             for (const auto j : range0(k3)) z_transposed.slice(k)[i * k3 + j] = z->slice(k)[j * k1 + i];
         // Row-major with the row eps2
         add_product<S>(S(trace), {z_transposed.data.data(), z->range.size(), k1 * k3, k1 * k3}, T::none, {L_KK.data.data(), L_KK.range.size(), k1 * k3, k1 * k3},
                        T::transpose, {result.data() + width * static_cast<std::size_t>(z->range.begin) + static_cast<std::size_t>(L_KK.range.begin),
                                       z->range.size(), L_KK.range.size(), width});
       }
     });
   }

   void process(const std::size_t n, const Duals *duals, Batch &batch, const std::size_t group, Composites &F) const {
     std::set<OperatorId> names, firsts;
     for (const auto *list : {&batch.three, &batch.four})
       for (const auto &t : *list) {
         names.insert(t.names.begin(), t.names.end());
         firsts.insert(t.names.front());
       }
     Current c;
    MultiPointTimes::measure(times.load, [&] { c = load(n, names, firsts); });
     std::vector<const typename decltype(batch.three_by_AB)::value_type *> groups;
     for (const auto &item : batch.three_by_AB) groups.push_back(&item);
     MultiPointTimes::measure(times.three, [&] {
      parallel_tasks(groups.size(), options.threads, [&](const std::size_t i) { shell_three(c, duals, groups[i]->first, groups[i]->second); });
    });
     if (batch.four.empty()) return;
     Composites next;
     const auto empty = [&](const std::vector<Pair> &pairs, const Side side) {
       std::vector<SlicedOperator<S>> result;
       for (const auto &p : pairs)
         result.push_back({p.t, operators.at(p.first).fermionic() != operators.at(p.second).fermionic(),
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
     std::map<std::pair<OperatorId, OperatorId>, std::size_t> middle_index;
     for (const auto i : range0(indices.size())) {
       const auto &[names, channel] = requests[indices[i]];
       Tuple t{indices[i], names, channel, results ? &(*results)[i] : nullptr};
       dual(Side::first, names.front());
       dual(Side::last, names.back());
       if (names.size() == 3) {
         batch.three_by_AB[{names[0], names[1], channel}].push_back(t);
         batch.three.push_back(t);
         continue;
       }
       t.left = position(batch.AB, {names[0], names[1], channel});
       t.right = position(batch.CD, {names[2], names[3], algebra.conjugate(channel)});
       const auto [it, inserted] = middle_index.try_emplace({names[1], names[2]}, batch.middles.size());
       if (inserted) {
         auto &middle = batch.middles.emplace_back();
         for (const auto &product : algebra.products(transfer(names[1]), transfer(names[2]))) {
           middle.BC.push_back(batch.BC.size());
           batch.BC.push_back({names[1], names[2], product});
         }
       }
       auto &tuples = batch.middles[it->second].tuples;
       auto tuple = ranges::find_if(tuples, [&A = names[0], &D = names[3]](const auto &x) { return x.A == A && x.D == D; });
       if (tuple == tuples.end()) tuple = tuples.insert(tuples.end(), {names[0], names[3], {}});
       tuple->results.emplace_back(channel, t.result);
       batch.four.push_back(t);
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

   // Operations of SlicedPropagator::forward() for one slice of an operator with the transfer t
   [[nodiscard]] double forward_work(const std::size_t n, const Invar &bra, const Transfer &t, const Invar &ket, const std::size_t rows, const std::size_t columns) const {
     return n ? propagation_work(n, bra, t, ket, &AddedSites::Row::bra, [&](const double a, const double b) {
       return std::pair{product_work<S>(a, b, columns), product_work<S>(rows, a, columns)};
     }) : 0.0;
   }
   [[nodiscard]] double backward_work(const std::size_t n, const Invar &bra, const Transfer &t, const Invar &ket, const std::size_t rows, const std::size_t columns) const {
     return n ? propagation_work(n, bra, t, ket, &AddedSites::Row::ket, [&](const double a, const double b) {
       return std::pair{product_work<S>(a, rows, b), product_work<S>(rows, columns, b)};
     }) : 0.0;
   }
   // Sum over the pairs of ancestors with a and b kept states. work(a, b) = {work for each pair, work for each value of the combination 'group'}
   template<typename Group, typename F>
   [[nodiscard]] double propagation_work(const std::size_t n, const Invar &bra, const Transfer &t, const Invar &ket, const Group group, F &&work) const {
     const auto &shell = sliced.shell_algebra();
     const bool fermionic = t.charge % 2 != 0;
     double sum = 0;
     std::set<std::size_t> groups;
     for (const auto &row : shell.rows(bra, t, ket, fermionic)) {
       const auto *a = find(bases[n - 1], shell.ancestor(bra, row.bra)), *b = find(bases[n - 1], shell.ancestor(ket, row.ket));
       if (!a || !b) continue;
       const auto [each, common] = work(double(a->kept), double(b->kept));
       sum += each + (groups.insert(row.*group).second ? common : 0.0);
     }
     return sum;
   }

   [[nodiscard]] MultiPointEstimate estimate(const std::vector<std::size_t> &indices, const std::size_t stride, const std::size_t group,
                                             BatchWork *parts = nullptr) const {
     const auto batch = make_batch(indices, nullptr);
     const double tasks = double(options.threads);
     MultiPointEstimate e;
     e.stride = stride;
     e.group = group;
     if (parts) {
       *parts = {};
       parts->duals.assign(batch.duals.size(), 0.0);
       parts->AB.assign(batch.AB.size(), 0.0);
       parts->CD.assign(batch.CD.size(), 0.0);
       parts->BC.assign(batch.BC.size(), 0.0);
       for (const auto &middle : batch.middles) parts->traces.emplace_back(middle.tuples.size(), 0.0);
     }
     const auto count = [&e](double *part, const double work) {
       e.work += work;
       if (part) *part += work;
     };
     const double dual_passes = stride < length ? 2 : 1;
     std::vector<double> dual_size(length, 0); // of all Y and Z of a shell
     std::vector<double> dual_step(length, 0); // matrices for the calculation of one Y or Z
     double dual_work = 0;
     for (const auto d : range0(batch.duals.size())) {
       const auto &id = batch.duals[d];
       for (const auto n : range0(length)) {
         double step = 0;
         const double slices = double(dual_range(n, id).size()), previous = n ? double(dual_range(n - 1, id).size()) : 0;
         for_blocks(n, shift(id), [&](const Invar &I, const Sector &x1, const Sector &x2, const Invar &label) {
           dual_size[n] += n + 1 < length ? bytes(slices * double(x1.kept * x2.kept)) : 0;
           step += 1.25 * bytes(previous * double(x1.active * x2.all));
           const auto t = transfer(id.second);
           const double work = previous * (id.first == Side::first ? backward_work(n, I, t, label, x1.active, x2.all) : backward_work(n, label, t, I, x2.all, x1.active));
           dual_work += work;
           if (parts) parts->duals[d] += dual_passes * work;
         });
         dual_step[n] = std::max(dual_step[n], step);
       }
     }
     double results = 0, largest_result = 0, primitives = 0;
     for (const auto i : indices) {
       const auto size = std::pow(double(width), double(requests[i].names.size() - 1));
       results += bytes(size);
       largest_result = std::max(largest_result, size * (sizeof(S) + 2 * sizeof(double) + 3 * sizeof(int))); // conversion to PsfEntry
     }
     for (const auto &list : kept)
       for (const auto &op : list | ranges::views::values)
         for (const auto &m : op.blocks() | ranges::views::values) primitives += bytes(double(m.size()));
     double ends = 0; // duals at the ends of the segments
     if (stride < length)
       for (auto n = stride - 1; n + 1 < length; n += stride) ends += dual_size[n];
     e.work = dual_work * dual_passes;
     // shell_three(): the factors of A and B, where each matrix element of A is added to two slices, and the traces with C. Most of it is
     // loops over single matrix elements, which took three times as long for each operation as the matrix products of the functions of
     // four operators (keep=300, 4 bins per decade, AMD EPYC 7742 with MKL): counted as such, so that the work is a measure of the time.
     const double element_loops = 3.0;
     for (const auto &group_of_AB : batch.three_by_AB) {
       const auto &pair = group_of_AB.first;
       const auto &tuples = group_of_AB.second;
       const auto &A = pair.first, &B = pair.second;
       double *factors = parts ? &parts->three[pair] : nullptr;
       for (const auto n : range0(length)) {
         const auto local = local_ranges(n, Side::first, A);
         const auto Y = dual_range(n, {Side::first, A});
         const double slices_D = double(local.DX.size()), slices_K = double(hull(local.KD, Y).size()), slices_KK = double(local.KD.size());
         std::vector<double> slices_Z;
         for (const auto &t : tuples) slices_Z.push_back(double(dual_range(n, {Side::last, t.names.back()}).size()));
         for_blocks(n, algebra.conjugate(pair.t), [&](const Invar &I, const Sector &x1, const Sector &x3, const Invar &x3_label) {
           if (!x1.active) return;
           const double k1 = double(x1.kept), d1 = double(x1.active - x1.kept), k3 = double(x3.kept), d3 = double(x3.discarded());
           for (const auto &x2_label : algebra.kets(transfer(A), I)) {
             const auto *x2 = find(bases[n], x2_label);
             if (!x2 || algebra.product(I, x2_label, x3_label, transfer(A), transfer(B), pair.t) == 0.0) continue;
             const double k2 = double(x2->kept), d2 = double(x2->discarded());
             count(factors, element_loops * (2 * product_work<S>(d1, double(x2->all), double(x3.all)) + 2 * product_work<S>(k1, d2, d3 + k3)
                                               + double(Y.size()) * product_work<S>(k1, k2, d3)));
           }
           for (const auto i : range0(tuples.size()))
             count(parts ? &parts->own[tuples[i].index] : nullptr,
                   element_loops * (2 * product_work<S>(d1 * double(x3.all), 1, slices_D) + 2 * product_work<S>(k1 * d3, 1, slices_K)
                                    + product_work<S>(slices_Z[i], k1 * k3, slices_KK)));
         });
       }
     }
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
           double *part = parts ? &(side == Side::first ? parts->AB : parts->CD)[sizes.size()] : nullptr;
           const auto &name = side == Side::first ? p.first : p.second;
           const auto local = local_ranges(n, side, name);
           const auto F = n ? composite_range(n - 1, side, name) : Range{}, dual = dual_range(n, {side, name}), next = composite_range(n, side, name);
           if (side == Side::first)
             sizes.push_back({hull(local.DX, F), hull(hull(local.KD, F), dual), hull(local.KD, F)});
           else
             sizes.push_back({hull(local.DX, F), hull(local.KD, F), dual});
           const auto shift3 = side == Side::first ? algebra.conjugate(p.t) : p.t;
           const auto &s = sizes.back();
           for_blocks(n, shift3, [&](const Invar &I, const Sector &x1, const Sector &x3, const Invar &label) {
             const double size_D = bytes(double((x1.active - x1.kept) * x3.all * s.D.size())), size_K1 = bytes(double(x1.kept * x3.discarded() * s.K1.size()));
             largest_factor = std::max({largest_factor, size_D, size_K1});
             by_x1[I] += size_D + size_K1 + bytes(double(x1.kept * x3.discarded() * s.K2.size()))
                + bytes(double(x1.active * x3.all * F.size())) * std::min(1.0, 2 * tasks / double(batch.AB.size() + batch.CD.size()));
             if (n + 1 < length) F_size[n] += bytes(double(x1.kept * x3.kept * next.size()));
             count(part, double(F.size()) * (side == Side::first ? forward_work(n, I, p.t, label, x1.active, x3.all) : forward_work(n, label, p.t, I, x3.all, x1.active)));
             count(part, product_work<S>(double((side == Side::first ? F.size() : 0) + dual.size()) * double(x1.kept), double(x1.kept), double(x3.discarded())));
           });
         };
         for (const auto &p : batch.AB) factors(p, Side::first, left);
         for (const auto &p : batch.CD) factors(p, Side::last, right);
         for (const auto &size : by_x1 | ranges::views::values) pairs = std::max(pairs, size);
         pairs += 2 * largest_factor * tasks;
         for (const auto &t : batch.four) {
           const auto &L = left[t.left], &R = right[t.right];
           double *part = parts ? &parts->own[t.index] : nullptr;
           for_blocks(n, algebra.conjugate(t.channel), [&](const Invar &, const Sector &x1, const Sector &x3) {
             count(part, 2 * product_work<S>(double(L.D.size()), double((x1.active - x1.kept) * x3.all), double(R.D.size()))
                            + 2 * product_work<S>(1, double(x1.kept * x3.discarded()), double(L.K1.size() * R.K1.size() + L.K2.size() * R.K2.size())));
           });
         }
         double current = 0; // of the pairs in memory at the same time
         for (const auto m : range0(batch.middles.size())) {
           if (m % group == 0) current = 0;
           for (const auto b : batch.middles[m].BC) {
             const auto &p = batch.BC[b];
             const auto F = n ? composite_range(n - 1, Side::first, p.first) : Range{}, next = composite_range(n, Side::first, p.first);
             double blocks = 0, largest = 0, scratch = 0;
             for_blocks(n, p.t, [&](const Invar &I, const Sector &x3, const Sector &x2, const Invar &x2_label) {
               const auto size = bytes(double(x2.all * x3.all * F.size()));
               blocks += size;
               largest = std::max(largest, size);
               if (n + 1 < length) F_size[n] += bytes(double(x2.kept * x3.kept * next.size()));
               count(parts ? &parts->BC[b] : nullptr, double(F.size()) * forward_work(n, x2_label, p.t, I, x2.all, x3.all));
             });
             for (const auto j : range0(batch.middles[m].tuples.size())) {
               const auto &t = batch.middles[m].tuples[j];
               double *part = parts ? &parts->traces[m][j] : nullptr;
               const auto local_A = local_ranges(n, Side::first, t.A), local_D = local_ranges(n, Side::last, t.D);
               const auto Y = dual_range(n, {Side::first, t.A}), Z = dual_range(n, {Side::last, t.D});
               scratch += bytes(double(F.size()) * double(hull(local_A.all(), Y).size() * local_D.all().size() + local_A.KD.size() * Z.size()));
               for_blocks(n, algebra.conjugate(transfer(t.A)), [&](const Invar &I, const Sector &x1, const Sector &x2, const Invar &x2_label) {
                 for (const auto &x3_label : algebra.bras(transfer(t.D), I)) {
                   const auto *x3 = find(basis, x3_label);
                   if (!x3 || algebra.product(I, x2_label, x3_label, transfer(t.A), p.t, algebra.conjugate(transfer(t.D))) == 0.0) continue;
                   const double rows = double(x1.kept) * double(F.size());
                   count(part, product_work<S>(rows * double(Y.size()), double(x2.kept), double(local_D.KD.size()))
                                  + product_work<S>(rows * double(local_A.KD.size()), double(x2.discarded()), double(local_D.KD.size()))
                                  + product_work<S>(rows * double(local_A.KD.size()), double(x3->kept), double(Z.size()) + double(x2.discarded()))
                                  + product_work<S>(double((x1.active - x1.kept) * F.size() * local_A.DX.size()), double(x2.all), double(local_D.DX.size())));
                 }
               });
             }
             current += blocks + 2 * largest + scratch;
             middle = std::max(middle, current);
           }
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

   [[nodiscard]] bool has_channel(const OperatorTuple &names, const Transfer &channel) const {
     std::vector<Transfer> transfers;
     for (const auto &name : names) transfers.push_back(transfer(name));
     const auto channels = algebra.channels(transfers);
     return ranges::find(channels, channel) != channels.end();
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
                                            fmt::join(requests[indices.front()].names, " "), e.memory / 1e9, options.memory / 1e9));
     const auto half = indices.begin() + static_cast<std::ptrdiff_t>(indices.size() / 2);
     add_batches(plan, {indices.begin(), half});
     add_batches(plan, {half, indices.end()});
   }

 public:
   // The references must remain valid. All requests have three or four operators. 'seed' is the basis of 'operators_'.
   MultiPoint(const Shells &shells_, const DiagInfo<S> &seed, const OperatorSet<S> &operators_, std::vector<CoupledTuple> requests_,
              const Symmetry<S> &Sym_, SliceGrid grid_, const MultiPointOptions &options_) :
     shells(shells_), operators(operators_), requests(std::move(requests_)), propagate(Sym_), sliced(Sym_), algebra(propagate.algebra()), grid(std::move(grid_)), options(options_),
     length(shells_.last() - shells_.first() + 1), width(static_cast<std::size_t>(grid.size())) {
     for (const auto &names : requests | ranges::views::transform(&CoupledTuple::names)) {
       if (names.size() != 3 && names.size() != 4) throw std::logic_error("mpnrg: MultiPoint calculates functions of three and four operators.");
       for (const auto &name : names) check_basis(operators.at(name), shell_dims(seed), &SectorDims::all);
     }
     MultiPointTimes::measure(times.primitives, [&] { prepare(); });
   }

   // Functions that are known to vanish without a calculation
   [[nodiscard]] bool vanishes(const std::size_t k) const {
     const auto &[names, channel] = requests[k];
     return ranges::any_of(names, [this](const auto &name) { return operators.at(name).empty(); }) || !has_channel(names, channel);
   }

   // Distributes the requests over 'parts' MPI ranks, such that the ranks have about the same work. The work is that of estimate(): the
   // traces of each function, and the composites F_AB, F_BC, F_CD, Y_A and Z_D, which each rank that needs them calculates once for all its
   // functions. The parts are filled one after the other up to a limit, each with the functions that need the least work for new
   // composites, so that functions that share composites stay together; the limit is the smallest one found with which the parts
   // suffice. 'work_of_parts' receives the estimated work of each part. The division decides only about the balance, not about the results.
   [[nodiscard]] std::vector<std::vector<std::size_t>> partition(const std::size_t parts, std::vector<double> *work_of_parts = nullptr) const {
     std::vector<std::vector<std::size_t>> result(parts);
     std::vector<std::size_t> indices;
     for (const auto k : sorted_requests()) (vanishes(k) ? result.front() : indices).push_back(k);
     if (work_of_parts) work_of_parts->assign(parts, 0.0);
     if (indices.empty()) return result;
     const auto batch = make_batch(indices, nullptr);
     BatchWork work;
     (void)estimate(indices, length, 1, &work);
     // The composites, numbered in the order duals, F_AB, F_CD, F_BC of each pair B and C, traces with F_BC, factors of three operators
     std::vector<double> shared = work.duals;
     const auto first_AB = shared.size();
     shared.insert(shared.end(), work.AB.begin(), work.AB.end());
     const auto first_CD = shared.size();
     shared.insert(shared.end(), work.CD.begin(), work.CD.end());
     const auto first_BC = shared.size();
     std::vector<std::size_t> first_traces;
     for (const auto &middle : batch.middles) {
       double sum = 0;
       for (const auto b : middle.BC) sum += work.BC[b];
       shared.push_back(sum);
     }
     for (const auto m : range0(batch.middles.size())) {
       first_traces.push_back(shared.size());
       shared.insert(shared.end(), work.traces[m].begin(), work.traces[m].end());
     }
     std::map<Pair, std::size_t> three;
     for (const auto &pair : batch.three_by_AB | ranges::views::keys) {
       three.emplace(pair, shared.size());
       shared.push_back(work.three.at(pair));
     }
     struct Item {
       std::size_t request;
       double own;
       std::vector<std::size_t> needs;
     };
     std::vector<Item> items;
     const auto item = [&](const Tuple &t) -> Item & {
       const auto dual = [&](const Side side, const OperatorId &name) {
         return static_cast<std::size_t>(ranges::find(batch.duals, DualId{side, name}) - batch.duals.begin());
       };
       const auto own = work.own.find(t.index);
       return items.emplace_back(Item{t.index, own == work.own.end() ? 0.0 : own->second, {dual(Side::first, t.names.front()), dual(Side::last, t.names.back())}});
     };
     for (const auto &t : batch.three) item(t).needs.push_back(three.at({t.names[0], t.names[1], t.channel}));
     std::map<std::pair<OperatorId, OperatorId>, std::size_t> middle_index; // as in make_batch()
     for (const auto &t : batch.four) {
       const auto m = middle_index.try_emplace({t.names[1], t.names[2]}, middle_index.size()).first->second;
       const auto &tuples = batch.middles[m].tuples;
       const auto j = static_cast<std::size_t>(ranges::find_if(tuples, [&t](const auto &x) { return x.A == t.names[0] && x.D == t.names[3]; }) - tuples.begin());
       auto &needs = item(t).needs;
       needs.insert(needs.end(), {first_AB + t.left, first_CD + t.right, first_BC + m, first_traces[m] + j});
     }
     struct Division {
       std::vector<std::vector<std::size_t>> items; // [part]
       std::vector<double> work;                    // [part]
       [[nodiscard]] double largest() const { return *ranges::max_element(work); }
     };
     std::vector<std::vector<std::size_t>> users(shared.size()); // [composite]: the functions that need it
     for (const auto i : range0(items.size()))
       for (const auto id : items[i].needs) users[id].push_back(i);
     // The division for a limit of the work of a part, if the parts suffice for it. A part exceeds the limit if its first function does.
     const auto divide = [&](const double limit) -> std::optional<Division> {
       Division d{std::vector<std::vector<std::size_t>>(parts), std::vector<double>(parts, 0.0)};
       std::vector<bool> assigned(items.size());
       std::size_t left = items.size();
       for (std::size_t part = 0; part < parts && left; part++) {
         std::vector<bool> present(shared.size());
         std::vector<double> new_work(items.size(), 0.0); // for the composites that the part does not have yet
         for (const auto i : range0(items.size()))
           for (const auto id : items[i].needs) new_work[i] += shared[id];
         double load = 0; // with one operation more for each function, so that functions without estimated work are divided by their number
         while (left) {
           std::size_t next = items.size();
           for (const auto i : range0(items.size()))
             if (!assigned[i] && (next == items.size() || new_work[i] < new_work[next])) next = i;
           const double added = items[next].own + new_work[next];
           if (load > 0 && load + 1.0 + added > limit) break;
           assigned[next] = true;
           left--;
           load += 1.0 + added;
           d.work[part] += added;
           d.items[part].push_back(next);
           for (const auto id : items[next].needs) {
             if (present[id]) continue;
             present[id] = true;
             for (const auto i : users[id]) new_work[i] -= shared[id];
           }
         }
       }
       if (left) return std::nullopt;
       return d;
     };
     // Between the work of all functions divided by the number of parts, for which the parts suffice only if they share nothing, and the
     // work of all functions, for which one part suffices
     double high = double(items.size());
     for (const auto x : shared) high += x;
     for (const auto &i : items) high += i.own;
     double low = high / double(parts);
     auto best = divide(high);
     for (int step = 0; step < 40 && high - low > 1e-3 * high; step++) {
       const double limit = 0.5 * (low + high);
       if (auto d = divide(limit)) {
         high = limit;
         if (d->largest() <= best->largest()) best = std::move(d);
       } else
         low = limit;
     }
     // Parts that remained empty take over the end of the part with the most work
     const auto work_of = [&](const auto begin, const auto end) {
       std::vector<bool> present(shared.size());
       double sum = 0;
       for (auto i = begin; i != end; ++i) {
         sum += items[*i].own;
         for (const auto id : items[*i].needs)
           if (!present[id]) {
             present[id] = true;
             sum += shared[id];
           }
       }
       return sum;
     };
     for (const auto empty : range0(parts)) {
       if (!best->items[empty].empty()) continue;
       std::size_t from = parts;
       for (const auto part : range0(parts))
         if (best->items[part].size() > 1 && (from == parts || best->work[part] > best->work[from])) from = part;
       if (from == parts) break;
       auto &list = best->items[from];
       auto cut = list.begin() + 1;
       double larger = std::numeric_limits<double>::infinity();
       for (auto c = list.begin() + 1; c != list.end(); ++c)
         if (const double x = std::max(work_of(list.begin(), c), work_of(c, list.end())); x < larger) {
           larger = x;
           cut = c;
         }
       best->items[empty].assign(cut, list.end());
       list.erase(cut, list.end());
       for (const auto part : {from, empty}) best->work[part] = work_of(best->items[part].begin(), best->items[part].end());
     }
     for (const auto part : range0(parts)) {
       for (const auto i : best->items[part]) result[part].push_back(items[i].request);
       if (work_of_parts) (*work_of_parts)[part] = best->work[part];
     }
     return result;
   }

   // Estimated floating-point operations for the requests listed in 'wanted', as one rank calculates them
   [[nodiscard]] double work(const std::vector<std::size_t> &wanted) const {
     std::vector<std::size_t> indices;
     for (const auto k : wanted)
       if (!vanishes(k)) indices.push_back(k);
     if (indices.empty()) return 0.0;
     sort_requests(indices);
     return estimate(indices, length, 1).work;
   }

   // Calls sink(index, entry) for each request, in an arbitrary order. The entries do not contain the energies of the bins.
   void run(const std::function<void(std::size_t, PsfEntry)> &sink) const {
     std::vector<std::size_t> all(requests.size());
     std::iota(all.begin(), all.end(), std::size_t{0});
     run(all, sink);
   }

   // The same for the requests listed in 'wanted'. The numbers of a function do not depend on the other requests of the run.
   void run(const std::vector<std::size_t> &wanted, const std::function<void(std::size_t, PsfEntry)> &sink) const {
     std::vector<std::size_t> indices;
     for (const auto k : wanted) {
       std::vector<S> none;
       if (vanishes(k))
         sink(k, entry(requests[k].names, none));
       else
         indices.push_back(k);
     }
     if (indices.empty()) return;
     sort_requests(indices);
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
       for (const auto i : range0(batch.size())) results[i].assign(requests[batch[i]].names.size() == 3 ? width * width : width * width * width, S{});
       calculate(batch, e.stride, e.group, results);
       for (const auto i : range0(batch.size())) {
         sink(batch[i], entry(requests[batch[i]].names, results[i]));
         results[i] = std::vector<S>(); // unlike = {}, this releases the memory
       }
     }
     if (options.verbose)
       fmt::print("mpnrg: time in s: primitive operators {:.1f}, shells {:.1f}, Y and Z {:.1f}, three operators {:.1f}, F_AB and F_CD {:.1f}, "
                  "their traces {:.1f}, F_BC {:.1f}, their traces {:.1f}\n",
                  times.primitives, times.load, times.duals, times.three, times.factors, times.contract, times.middle, times.traces);
   }
};

// PSFs of three and four operators with exact energies, for chains without truncation: all states are discarded in the last shell, and
// the PSFs are single traces over its states. Calls sink(index, entry) for each request. 'memory' is the limit in bytes for one PSF.
template<scalar S, typename Shells>
void exact_multi_point(const Shells &shells, const DiagInfo<S> &seed, const OperatorSet<S> &operators, const std::vector<CoupledTuple> &requests,
                       const Symmetry<S> &Sym, const double memory, const std::function<void(std::size_t, PsfEntry)> &sink) {
  OperatorSet<S> needed;
  for (const auto &request : requests)
    for (const auto &name : request.names) needed.try_emplace(name, operators.at(name));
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
    const auto &[names, channel] = requests[k];
    const auto axes = names.size() - 1;
    PsfEntry e;
    e.operators = names;
    e.clamped_weight.assign(axes, 0.0);
    // Subspaces x1, x2, ..., x1 and the blocks between them
    struct Path {
      std::vector<Invar> states;
      std::vector<const Matrix_traits<S> *> blocks;
      double factor = 1;
    };
    std::vector<Path> paths;
    double peaks = 0;
    std::vector<Transfer> t;
    for (const auto &name : names) t.push_back(operators.at(name).transfer());
    const auto &algebra = operators.at(names.front()).algebra();
    if (ranges::contains(algebra.channels(t), channel))
      for (const auto &I : shell.diag.subspaces()) {
        std::vector<Path> partial{Path{{I}, {}, 1.0}};
        for (const auto j : range0(names.size())) {
          const auto &op = replay.at(names[j]);
          for (const auto &p : std::exchange(partial, {}))
            for (const auto &ket : algebra.kets(t[j], p.states.back())) {
              const auto *block = j + 1 < names.size() || ket == I ? op.find(p.states.back(), ket) : nullptr;
              if (!block) continue;
              partial.push_back(p);
              partial.back().states.push_back(ket);
              partial.back().blocks.push_back(block);
            }
        }
        for (auto &p : partial) {
          const auto &x = p.states;
          p.factor = algebra.trace(x[0], x[2], channel) * algebra.product(x[0], x[1], x[2], t[0], t[1], channel);
          if (axes == 3) p.factor *= algebra.product(x[2], x[3], x[4], t[2], t[3], algebra.conjugate(channel));
          if (p.factor == 0.0) continue;
          double size = double(shell.diag.at(I).getnrall());
          for (const auto j : range0(axes)) size *= double(size2(*p.blocks[j]));
          peaks += size;
          paths.push_back(std::move(p));
        }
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
          const S a = p.factor * weights[i] * A(i, j);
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
