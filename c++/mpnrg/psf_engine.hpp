// The mpnrg=psf run (docs/docs/mpnrg.md): partial spectral functions (PSFs) of one and two impurity operators from the
// snapshot of an mpnrg=snapshot run, for the tuples listed in the file mpnrg_request, written to mpnrg_output.

#ifndef _mpnrg_psf_engine_hpp_
#define _mpnrg_psf_engine_hpp_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <range/v3/all.hpp>

#include "../traits.hpp"
#include "../flow.hpp" // NRG_PROJECT_VERSION
#include "../operators.hpp"
#include "../params.hpp"
#include "../tasks.hpp"
#include "grid.hpp"
#include "psf_file.hpp"
#include "registry.hpp"
#include "replay.hpp"
#include "request.hpp"
#include "snapshot.hpp"
#include "two_point.hpp"

namespace NRG::mpnrg {

// Deviations from exact sum rules above this value, in units of the operators, end the run.
inline constexpr double sum_rule_tolerance = 1e-8;
// Transition energies below eps_min times this number are those of degenerate states.
inline constexpr double relative_zero_tol = 1e-6;

// Peaks of one PSF of two operators, on the grid or as exact poles.
template<scalar S> class PeakCollector {
 private:
  std::optional<DenseHistogram<S>> histogram;
  PoleList<1, S> poles;
  double zero_tol;
  S total{};

 public:
  PeakCollector(const std::optional<LogGrid> &grid, const double zero_tol_) : zero_tol(zero_tol_) {
    if (grid) histogram.emplace(*grid);
  }
  void operator()(const double energy, const S &weight) {
    if (histogram)
      histogram->add(energy, weight, zero_tol);
    else {
      total += weight;
      poles.add({energy}, weight);
    }
  }
  // Weights weight(i) at eps[i]; 'located' contains the positions of these energies, if there is a grid.
  template<typename F> void add(const std::vector<double> &eps, const LocatedEnergies &located, F &&weight) {
    if (histogram)
      histogram->add(located, weight);
    else
      for (const auto i : range0(eps.size()))
        if (const S w = weight(i); w != S{}) (*this)(eps[i], w);
  }
  [[nodiscard]] S total_weight() const { return histogram ? histogram->total_weight() : total; }
  [[nodiscard]] PsfEntry entry(const OperatorTuple &operators) const {
    PsfEntry e;
    e.operators = operators;
    e.total_weight = total_weight();
    if (histogram) {
      for (const auto &[bin, weight] : histogram->bins()) {
        e.bins.push_back(bin);
        e.weights.push_back(weight);
      }
      e.clamped_weight = {histogram->clamped_weight()};
    } else {
      for (const auto &pole : poles.poles()) {
        e.energies.push_back(pole.energies[0]);
        e.weights.push_back(pole.weight);
      }
      e.clamped_weight = {0.0};
    }
    return e;
  }
};

// Sink of shell_two_point(): the energies are located on the grid once for all functions.
template<scalar S> struct PeakSink {
  const std::optional<LogGrid> &grid;
  double zero_tol;
  std::vector<PeakCollector<S> *> peaks; // [function]
  std::vector<double> eps;
  LocatedEnergies located;

  void energies(const std::vector<double> &e) {
    if (grid)
      located.locate(*grid, e, zero_tol);
    else
      eps = e;
  }
  void weights(const std::size_t k, const S *rho_A, const S *B_adjoint) {
    peaks[k]->add(eps, located, [=](const std::size_t i) -> S { return rho_A[i] * conj_me(B_adjoint[i]); });
  }
};

// Tr[rho O_1 ... O_l] from the density matrix and the operators in the complete basis of the seed, without any reference to
// the shells: the sum of all weights of the PSF must agree with it up to rounding.
template<scalar S>
[[nodiscard]] S seed_average(const DensMatElements<S> &rho, const OperatorSet<S> &operators, const OperatorTuple &names) {
  auto op = operators.at(names.front());
  for (const auto &name : names | ranges::views::drop(1)) op = product(op, operators.at(name));
  S sum{};
  if (op.transfer() != Transfer{}) return sum;
  for (const auto &[I, m] : rho)
    if (const auto *matrix = op.find(I)) sum += m.cwiseProduct(matrix->transpose()).sum();
  return sum;
}

// Requested functions in terms of the canonical operators. Requests with the same canonical tuple are multiples of one function.
// Only identities between operators are used, not relations between different functions: S[A,B] = S[B^dag,A^dag]^* is not exact in
// the sector KD.
struct CanonicalRequests {
  using Factor = std::pair<OperatorId, bool>; // canonical operator, adjoint
  using Tuple = std::vector<Factor>;
  struct Multiple {
    std::optional<std::size_t> function; // index in 'functions'; none if the function vanishes
    double coefficient = 0;
  };
  std::vector<Tuple> functions;    // the different ones
  std::vector<Multiple> multiples; // [request]

  // 'transfers' contains the transfers of the canonical operators.
  CanonicalRequests(const std::vector<OperatorTuple> &requests, const std::map<OperatorId, CanonicalForm> &forms, const std::map<OperatorId, Transfer> &transfers) {
    std::map<Tuple, std::size_t> index;
    for (const auto &names : requests) {
      Tuple tuple;
      double coefficient = 1;
      Transfer sum;
      for (const auto &name : names) {
        const auto &form = forms.at(name);
        const auto transfer = transfers.at(form.id);
        tuple.emplace_back(form.id, form.adjoint);
        coefficient *= form.coefficient;
        sum = sum + (form.adjoint ? -transfer : transfer);
      }
      if (coefficient == 0 || sum != Transfer{}) {
        multiples.emplace_back();
        continue;
      }
      const auto [it, inserted] = index.try_emplace(tuple, functions.size());
      if (inserted) functions.push_back(tuple);
      multiples.push_back({it->second, coefficient});
    }
  }
};

inline void scale(PsfEntry &entry, const double factor) {
  entry.total_weight *= factor;
  for (auto *weights : {&entry.weights, &entry.clamped_weight})
    for (auto &w : *weights) w *= factor;
}

// Different functions of two operators with the same transfer of the first one, which have the same transitions
struct TwoPointGroup {
  std::vector<std::size_t> functions;
  std::vector<CanonicalRequests::Factor> left, right; // A and B^dagger
};

// Contributions of one shell to the functions of a group. The matrices that belong to the group exist only during this call.
template<scalar S>
void add_shell(const ShellData<S> &shell, const OperatorSet<S> &operators, const Transfer transfer, const TwoPointGroup &group,
               const std::optional<LogGrid> &grid, const double zero_tol, std::vector<PeakCollector<S>> &peaks) {
  OperatorSet<S> adjoints;
  const auto op = [&](const CanonicalRequests::Factor &f) -> const TransferOperator<S> & {
    const auto &[id, is_adjoint] = f;
    if (!is_adjoint) return operators.at(id);
    const auto it = adjoints.find(id);
    return it != adjoints.end() ? it->second : adjoints.emplace(id, adjoint(operators.at(id))).first->second;
  };
  std::map<CanonicalRequests::Factor, TransferOperator<S>> rho_A;
  std::vector<TwoPointTerm<S>> terms;
  PeakSink<S> sink{grid, zero_tol, {}, {}, {}};
  for (const auto i : range0(group.functions.size())) {
    const auto &A = group.left[i];
    if (!rho_A.contains(A)) rho_A.emplace(A, density_times(shell, op(A)));
    terms.push_back({&rho_A.at(A), &op(group.right[i])});
    sink.peaks.push_back(&peaks[group.functions[i]]);
  }
  shell_two_point(shell, transfer, terms, sink);
}

template<scalar S>
[[nodiscard]] std::vector<PsfEntry> calculate_psfs(const Snapshot<S> &snapshot, const DiagInfo<S> &diag_seed, const AndersonOperators<S> &anderson,
                                                   const std::vector<OperatorTuple> &requests, const Symmetry<S> &Sym,
                                                   const std::optional<LogGrid> &grid, const double zero_tol, const std::size_t threads) {
  std::map<OperatorId, Transfer> transfers;
  for (const auto &[id, op] : anderson.canonical) transfers.emplace(id, op.transfer());
  const CanonicalRequests canonical(requests, canonical_forms(anderson.U), transfers);
  const auto &functions = canonical.functions;
  std::vector<std::size_t> averages; // functions of one operator
  std::map<Transfer, TwoPointGroup> groups;
  OperatorSet<S> needed;
  for (const auto k : range0(functions.size())) {
    const auto &factors = functions[k];
    if (factors.size() > max_implemented_operators) throw std::logic_error("mpnrg: PSF with more than two operators.");
    for (const auto &id : factors | ranges::views::keys) needed.try_emplace(id, anderson.canonical.at(id));
    const auto &A = factors.front();
    if (factors.size() == 1) {
      averages.push_back(k);
      continue;
    }
    const auto &B = factors.back();
    const auto transfer = transfers.at(A.first);
    auto &group = groups[A.second ? -transfer : transfer];
    group.functions.push_back(k);
    group.left.push_back(A);
    group.right.emplace_back(B.first, !B.second && !is_hermitian(B.first));
  }
  std::vector<S> sums(functions.size(), S{});
  std::vector<PeakCollector<S>> peaks(functions.size(), PeakCollector<S>(grid, zero_tol));

  fmt::print("mpnrg: {} functions, {} different ones of {} operators\n", requests.size(), functions.size(), needed.size());
  std::vector<const std::pair<const Transfer, TwoPointGroup> *> tasks;
  for (const auto &group : groups) tasks.push_back(&group);
  Replay<S> replay(Sym, std::move(needed), diag_seed, threads);
  for (auto N = snapshot.first(); N <= snapshot.last(); N++) {
    const auto shell = snapshot.shell(N); // the only shell in memory
    replay.advance(shell.diag, shell.substruct);
    if (ranges::all_of(shell.diag.eigs(), [](const auto &eig) { return eig.Drange().empty(); })) continue;
    for (const auto k : averages) {
      const auto &[id, is_adjoint] = functions[k].front();
      const S sum = shell_expectation(shell, replay.at(id));
      sums[k] += is_adjoint ? conj_me(sum) : sum;
    }
    // Each function belongs to one group, and thus to one task.
    parallel_tasks(tasks.size(), threads, [&](const std::size_t i) {
      const auto &[transfer, group] = *tasks[i];
      add_shell(shell, replay.operators(), transfer, group, grid, zero_tol, peaks);
    });
  }

  std::vector<PsfEntry> entries;
  for (const auto r : range0(requests.size())) {
    const auto &[k, coefficient] = canonical.multiples[r];
    PsfEntry e;
    if (requests[r].size() == 1) {
      e.weights = {k ? sums[*k] : S{}};
      e.total_weight = e.weights.front();
    } else {
      e = (k ? peaks[*k] : PeakCollector<S>(grid, zero_tol)).entry(requests[r]);
    }
    e.operators = requests[r];
    if (k) scale(e, coefficient);
    entries.push_back(std::move(e));
  }
  return entries;
}

// Comparison of S[A,B] with S[B^dagger,A^dagger]^* at the same energies. The total weights agree up to rounding. The
// distributions agree in the sectors DD and DK, but not in KD: there the energy is relative to the row index of the density
// matrix in one of the two and to the column index in the other.
struct AdjointCheck {
  std::size_t pairs = 0;
  double total = 0;        // largest difference of the total weights
  double distribution = 0; // largest sum of |differences| over the bins, relative to the sum of |weights| (the larger one)
};
[[nodiscard]] inline AdjointCheck check_adjoints(const std::vector<PsfEntry> &entries, const bool binned) {
  const auto adjoint_of = adjoint_names();
  std::map<OperatorTuple, std::size_t> index;
  for (const auto k : range0(entries.size())) index.emplace(entries[k].operators, k);
  AdjointCheck result;
  for (const auto &[operators, k] : index) {
    OperatorTuple partner;
    for (const auto &name : operators | ranges::views::reverse) partner.push_back(adjoint_of.at(name));
    const auto it = index.find(partner);
    if (it == index.end() || it->second < k) continue; // not requested, or already compared
    const auto &a = entries[k], &b = entries[it->second];
    result.pairs++;
    result.total = std::max(result.total, std::abs(a.total_weight - std::conj(b.total_weight)));
    if (!binned || a.axes() != 1) continue;
    std::map<int, std::complex<double>> difference;
    double norm_a = 0, norm_b = 0, sum = 0;
    for (const auto i : range0(a.peaks())) {
      difference[a.bins[i]] += a.weights[i];
      norm_a += std::abs(a.weights[i]);
    }
    for (const auto i : range0(b.peaks())) {
      difference[b.bins[i]] -= std::conj(b.weights[i]);
      norm_b += std::abs(b.weights[i]);
    }
    for (const auto &d : difference | ranges::views::values) sum += std::abs(d);
    if (const auto norm = std::max(norm_a, norm_b); norm > 0) result.distribution = std::max(result.distribution, sum / norm);
  }
  return result;
}

template<scalar S>
void write_psfs(const Snapshot<S> &snapshot, const AndersonOperators<S> &anderson, const std::vector<OperatorTuple> &requests, const Params &P,
                std::vector<PsfEntry> entries, const std::optional<LogGrid> &grid, const double eps_max, const double zero_tol) {
  PsfFile psf;
  psf.generator = fmt::format("nrg {}", NRG_PROJECT_VERSION);
  psf.complex_scalar = is_complex<S>::value;
  psf.interaction = AndersonOperators<S>::interaction;
  psf.T = P.T;
  psf.U = anderson.U;
  psf.Lambda = P.Lambda;
  psf.z = P.z;
  psf.binned = grid.has_value();
  psf.zero_tol = zero_tol;
  if (grid) {
    psf.n_dec = grid->n_dec();
    psf.M = grid->M();
    psf.eps_min = grid->eps_min();
    psf.eps_max = eps_max;
    for (int b = -grid->M(); b <= grid->M(); b++) psf.grid_points.push_back(grid->energy(b));
  }
  for (const auto &tuple : requests)
    for (const auto &name : tuple)
      if (ranges::none_of(psf.operators, [&n = name](const auto &op) { return op.name == n; })) {
        const auto &op = anderson.operators.at(name);
        psf.operators.push_back({name, op.transfer().charge, op.transfer().spin, op.fermionic()});
      }

  double sum_rule = 0;
  fmt::print("mpnrg: partial spectral functions Tr[rho O_1 ... O_l]\n");
  for (const auto k : range0(entries.size())) {
    const auto &e = entries[k];
    const auto exact = std::complex<double>(seed_average(snapshot.seed_density(), anderson.operators, e.operators));
    double unit = 1.0;
    for (const auto &name : e.operators) unit *= std::max(1.0, max_abs(anderson.operators.at(name)));
    const auto residual = std::abs(e.total_weight - exact);
    if (!(residual <= sum_rule_tolerance * unit))
      throw std::runtime_error(fmt::format("mpnrg: the weights of the partial spectral function of {} add up to ({}, {}) instead of ({}, {}).",
                                           fmt::join(e.operators, " "), e.total_weight.real(), e.total_weight.imag(), exact.real(), exact.imag()));
    sum_rule = std::max(sum_rule, residual);
    fmt::print("  {}: weight {:.12g}{}, {} {}, sum rule {:.1e}\n", fmt::join(e.operators, " "), e.total_weight.real(),
               psf.complex_scalar ? fmt::format("{:+.12g}i", e.total_weight.imag()) : "", e.peaks(), grid ? "bins" : "poles", residual);
    for (const auto &clamped : e.clamped_weight)
      if (std::abs(clamped) > 1e-10 * unit)
        fmt::print("WARNING: weight {:.3g} of {} lies beyond mpnrg_emax={} and is assigned to the outermost bins.\n", std::abs(clamped),
                   fmt::join(e.operators, " "), eps_max);
  }
  const auto adjoints = check_adjoints(entries, psf.binned);
  fmt::print("mpnrg: largest deviation from the sum rules {:.1e}\n", sum_rule);
  if (adjoints.pairs) {
    fmt::print("mpnrg: {} pairs of adjoint functions, largest difference of the weights {:.1e}", adjoints.pairs, adjoints.total);
    if (psf.binned) fmt::print(", of the distributions {:.1e} (relative)", adjoints.distribution);
    fmt::print("\n");
  }

  psf.entries = std::move(entries);
  if (psf.binned) set_energies_from_bins(psf);
  psf.numbers = {{"car_residual", anderson.car_residual},
                 {"interaction_residual", anderson.interaction_residual},
                 {"sum_rule_residual", sum_rule},
                 {"adjoint_pairs", double(adjoints.pairs)},
                 {"adjoint_weight_residual", adjoints.total},
                 {"zero_tol", zero_tol},
                 {"max_transition", snapshot.max_transition()},
                 {"GS_energy", snapshot.manifest().GS_energy}};
  if (psf.binned) psf.numbers["adjoint_distribution_residual"] = adjoints.distribution;
  // Files that contain parts of one calculation must agree in the label of the snapshot, made from the hashes of param and data.
  psf.strings = {{"data_fingerprint", fmt::format("{:016x}", snapshot.manifest().data_fingerprint)},
                 {"snapshot", fmt::format("{:016x}{:016x}", snapshot.manifest().param_fingerprint, snapshot.manifest().checkpoint_data_fingerprint)}};
  write_psf_file(P.mpnrg_output.value(), psf);
  fmt::print("mpnrg: {} partial spectral functions written to {}\n", psf.entries.size(), P.mpnrg_output.value());
}

// Called instead of the NRG sweeps. diag_seed, operators_seed: eigenvalues and operators from data.
template<scalar S>
void run_psf(const Params &P, const Symmetry<S> &Sym, const DiagInfo<S> &diag_seed, const Operators<S> &operators_seed) {
  // Errors in the request and in the model are reported before the snapshot is read.
  const auto requests = read_requests(P.mpnrg_request);
  const std::filesystem::path output(P.mpnrg_output.value());
  if (output.has_parent_path() && !std::filesystem::is_directory(output.parent_path()))
    throw std::invalid_argument(fmt::format("The directory of mpnrg_output={} does not exist.", output.string()));
  const auto anderson = make_anderson_operators(operators_seed, diag_seed);
  fmt::print("mpnrg: {} with U={:.15g} (determined from data), residuals {:.1e}, anticommutators {:.1e}\n", AndersonOperators<S>::interaction,
             anderson.U, anderson.interaction_residual, anderson.car_residual);

  const Snapshot<S> snapshot(P.mpnrg_snapshot, diag_seed, P, Sym);
  if (P.mpnrg_verify) {
    snapshot.verify();
    fmt::print("mpnrg: snapshot verified\n");
  }

  std::optional<LogGrid> grid;
  const double eps_min = P.mpnrg_emin > 0.0 ? P.mpnrg_emin.value() : P.T / 20.0;
  const double eps_max = P.mpnrg_emax > 0.0 ? P.mpnrg_emax.value() : std::max(snapshot.max_transition(), eps_min);
  const double zero_tol = relative_zero_tol * eps_min;
  if (P.mpnrg_poles) {
    fmt::print("mpnrg: exact poles\n");
  } else {
    if (eps_max < eps_min) throw std::invalid_argument(fmt::format("mpnrg_emax={} must not be below mpnrg_emin={}.", eps_max, eps_min));
    grid.emplace(P.mpnrg_bins, eps_min, eps_max);
    fmt::print("mpnrg: grid with {} bins per decade from {} to {}, {} points\n", grid->n_dec(), grid->eps_min(), grid->energy(grid->M()), grid->num_bins());
  }
  auto entries = calculate_psfs(snapshot, diag_seed, anderson, requests, Sym, grid, zero_tol, P.task_threads());
  fmt::print("mpnrg: snapshot {} is consistent, shells {} to {}\n", P.mpnrg_snapshot.value(), snapshot.first(), snapshot.last());
  write_psfs(snapshot, anderson, requests, P, std::move(entries), grid, eps_max, zero_tol);
}

} // namespace NRG::mpnrg

#endif
