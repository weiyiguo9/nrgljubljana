// Partial spectral functions of the canonical operators (registry.hpp), and the requested functions as linear combinations of them.
//
// In QSZ each requested function is a multiple of one function. In QS the operators in a request are components of tensors. Their product
// is a sum over the channels of the coupling, e.g. for d_up ddag_up d_down ddag_down over the singlet and the triplet of the first two
// operators. The functions do not depend on the components, so that those of all spin components follow from the same few functions.

#ifndef _mpnrg_functions_hpp_
#define _mpnrg_functions_hpp_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <range/v3/all.hpp>

#include "algebra.hpp"
#include "operator_names.hpp"
#include "psf_file.hpp"
#include "request.hpp"
#include "types.hpp"

namespace NRG::mpnrg {

// Names of operators in an OperatorSet, and the transfer of the product of the first two, which are coupled first, see
// Algebra::coupling(). It matters only for four operators: otherwise there is one possibility.
struct CoupledTuple {
  OperatorTuple names;
  Transfer channel;
};

// Tr[rho O_1 ... O_l] from the density matrix and the operators in the complete basis of the seed, without any reference to
// the shells: the sum of all weights of the PSF must agree with it up to rounding.
template<scalar S>
[[nodiscard]] S seed_average(const DensMatElements<S> &rho, const std::vector<const TransferOperator<S> *> &ops, const Transfer &channel) {
  const Transfer zero;
  const auto &algebra = ops.front()->algebra();
  std::vector<Transfer> transfers;
  for (const auto *op : ops) transfers.push_back(op->transfer());
  const auto channels = algebra.channels(transfers);
  if (ranges::find(channels, channel) == channels.end()) return S{};
  auto op = *ops.front();
  if (ops.size() == 2) op = product(op, *ops[1], zero);
  if (ops.size() > 2) op = product(product(op, *ops[1], channel), ops.size() == 3 ? *ops[2] : product(*ops[2], *ops[3], algebra.conjugate(channel)), zero);
  S sum{};
  for (const auto &[I, m] : rho)
    if (const auto *matrix = op.find(I, I)) sum += double(algebra.multiplicity(I)) * m.cwiseProduct(matrix->transpose()).sum();
  return sum;
}
// QSZ
template<scalar S>
[[nodiscard]] S seed_average(const DensMatElements<S> &rho, const OperatorSet<S> &operators, const OperatorTuple &names) {
  std::vector<const TransferOperator<S> *> ops;
  for (const auto &name : names) ops.push_back(&operators.at(name));
  return seed_average(rho, ops, names.size() < 3 ? Transfer{} : ops[0]->transfer() + ops[1]->transfer());
}

// O - <O> for each canonical operator with an average, under the name centred_id(). Only bosonic operators that conserve charge and
// spin have one. 'rho' is the density matrix in the basis 'diag' of the operators, as for seed_average().
template<scalar S>
[[nodiscard]] OperatorSet<S> centred_operators(const OperatorSet<S> &canonical, const DensMatElements<S> &rho, const DiagInfo<S> &diag) {
  OperatorSet<S> result;
  for (const auto &[id, op] : canonical) {
    if (op.fermionic() || op.transfer() != Transfer{}) continue;
    const auto one = identity(diag, op.algebra());
    const S average = seed_average(rho, {&op}, Transfer{}) / seed_average(rho, {&one}, Transfer{});
    result.emplace(centred_id(id), op - average * one);
  }
  return result;
}

// Requested functions in terms of the canonical operators. Only identities between operators are used, not relations between different
// functions: S[A,B] = S[B^dag,A^dag]^* is not exact in the sector KD.
struct CanonicalRequests {
  using Factor = std::pair<OperatorId, bool>; // canonical operator, adjoint
  using Tuple = std::vector<Factor>;
  struct Function {
    Tuple factors;
    Transfer channel; // see CoupledTuple
    [[nodiscard]] auto operator<=>(const Function &) const = default;
  };
  struct Term {
    std::size_t function; // index in 'functions'
    double coefficient;
  };
  std::vector<Function> functions;       // the different ones
  std::vector<std::vector<Term>> terms;  // [request]; none if the function vanishes

  // 'transfers' contains the transfers of the canonical operators.
  CanonicalRequests(const std::vector<OperatorTuple> &requests, const CanonicalForms &forms, const std::map<OperatorId, Transfer> &transfers,
                    const Algebra &algebra) {
    std::map<Function, std::size_t> index;
    for (const auto &names : requests) {
      // Products of all terms of the operators
      std::vector<std::pair<std::vector<CanonicalForm>, double>> products{{{}, 1.0}};
      for (const auto &name : names) {
        auto previous = std::exchange(products, {});
        for (const auto &[list, coefficient] : previous)
          for (const auto &form : forms.at(name)) {
            if (form.coefficient == 0) continue;
            products.emplace_back(list, coefficient * form.coefficient);
            products.back().first.push_back(form);
          }
      }
      std::vector<std::pair<Function, double>> sum;
      double scale = 0;
      for (const auto &[list, coefficient] : products) {
        Tuple tuple;
        std::vector<Transfer> t;
        std::vector<int> m;
        for (const auto &form : list) {
          tuple.emplace_back(form.id, form.adjoint);
          t.push_back(form.adjoint ? algebra.conjugate(transfers.at(form.id)) : transfers.at(form.id));
          m.push_back(form.component);
        }
        for (const auto &channel : algebra.channels(t)) {
          const auto c = coefficient * algebra.coupling(t, m, channel);
          if (c == 0) continue;
          scale = std::max(scale, std::abs(c));
          const Function f{tuple, channel};
          const auto it = ranges::find(sum, f, &std::pair<Function, double>::first);
          if (it == sum.end())
            sum.emplace_back(f, c);
          else
            it->second += c;
        }
      }
      auto &list = terms.emplace_back();
      for (const auto &[f, c] : sum) {
        if (std::abs(c) <= 1e-13 * scale) continue; // the terms cancel
        const auto [it, inserted] = index.try_emplace(f, functions.size());
        if (inserted) functions.push_back(f);
        list.push_back({it->second, c});
      }
    }
  }
};

inline void scale(PsfEntry &entry, const double factor) {
  entry.total_weight *= factor;
  for (auto *weights : {&entry.weights, &entry.clamped_weight})
    for (auto &w : *weights) w *= factor;
}

// sum += entry for functions of the same operators. Peaks at the same position are added, and those that cancel exactly are removed. Small
// weights stay until the sum is complete: see drop_small(). The peaks of binned functions stay sorted; exact energies are sorted in the same way.
inline void add_entry(PsfEntry &sum, const PsfEntry &entry, const std::size_t axes) {
  sum.total_weight += entry.total_weight;
  for (std::size_t i = 0; i < sum.clamped_weight.size(); i++) sum.clamped_weight[i] += entry.clamped_weight.at(i);
  if (axes == 0) {
    sum.weights.at(0) += entry.weights.at(0);
    return;
  }
  const auto merge = [&](auto PsfEntry::*positions) {
    const PsfEntry old = std::exchange(sum, PsfEntry{sum.operators, {}, {}, {}, sum.total_weight, sum.clamped_weight, sum.connected});
    struct Peak {
      const PsfEntry *entry;
      std::size_t i;
    };
    const auto at = [&](const Peak &p) { return (p.entry->*positions).begin() + static_cast<std::ptrdiff_t>(p.i * axes); };
    const auto n = static_cast<std::ptrdiff_t>(axes);
    const auto less = [&](const Peak &a, const Peak &b) { return std::lexicographical_compare(at(a), at(a) + n, at(b), at(b) + n); };
    const auto sorted = [&](const PsfEntry &e) {
      std::vector<Peak> peaks;
      peaks.reserve(e.peaks());
      for (std::size_t i = 0; i < e.peaks(); i++) peaks.push_back({&e, i});
      if (!std::is_sorted(peaks.begin(), peaks.end(), less)) std::stable_sort(peaks.begin(), peaks.end(), less);
      return peaks;
    };
    const auto a = sorted(old), b = sorted(entry);
    std::vector<Peak> all(a.size() + b.size());
    std::merge(a.begin(), a.end(), b.begin(), b.end(), all.begin(), less);
    for (std::size_t i = 0; i < all.size();) {
      std::complex<double> w = 0;
      const auto first = all[i];
      for (; i < all.size() && !less(first, all[i]); i++) w += all[i].entry->weights[all[i].i];
      if (w == std::complex<double>{}) continue;
      (sum.*positions).insert((sum.*positions).end(), at(first), at(first) + n);
      sum.weights.push_back(w);
    }
  };
  if (!entry.energies.empty() || !sum.energies.empty())
    merge(&PsfEntry::energies);
  else
    merge(&PsfEntry::bins);
}

} // namespace NRG::mpnrg

#endif
