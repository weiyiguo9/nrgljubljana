// The mpnrg=psf run (docs/docs/mpnrg.md): partial spectral functions (PSFs) of one to four impurity operators from the
// snapshot of an mpnrg=snapshot run, for the tuples listed in the file mpnrg_request, written to mpnrg_output.

#ifndef _mpnrg_psf_engine_hpp_
#define _mpnrg_psf_engine_hpp_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <range/v3/all.hpp>

#include "../traits.hpp"
#include "../flow.hpp" // NRG_PROJECT_VERSION
#include "../operators.hpp"
#include "../params.hpp"
#include "../tasks.hpp"
#include "grid.hpp"
#include "multi_point.hpp"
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

using EntrySink = std::function<void(std::size_t, PsfEntry)>;

// PSFs of one and two operators. Calls sink(k, entry) for each of the selected functions, after the last shell.
template<scalar S>
void calculate_two_point(const Snapshot<S> &snapshot, const DiagInfo<S> &diag_seed, const OperatorSet<S> &operators,
                         const std::vector<CanonicalRequests::Tuple> &functions, const std::vector<std::size_t> &selected, const Symmetry<S> &Sym,
                         const std::optional<LogGrid> &grid, const double zero_tol, const std::size_t threads, const EntrySink &sink) {
  std::vector<std::size_t> averages; // functions of one operator
  std::map<Transfer, TwoPointGroup> groups;
  OperatorSet<S> needed;
  for (const auto k : selected) {
    const auto &factors = functions[k];
    for (const auto &id : factors | ranges::views::keys) needed.try_emplace(id, operators.at(id));
    const auto &A = factors.front();
    if (factors.size() == 1) {
      averages.push_back(k);
      continue;
    }
    const auto &B = factors.back();
    const auto transfer = operators.at(A.first).transfer();
    auto &group = groups[A.second ? -transfer : transfer];
    group.functions.push_back(k);
    group.left.push_back(A);
    group.right.emplace_back(B.first, !B.second && !is_hermitian(B.first));
  }
  std::vector<S> sums(functions.size(), S{});
  std::vector<PeakCollector<S>> peaks(functions.size(), PeakCollector<S>(grid, zero_tol));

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
  for (const auto k : selected) {
    if (functions[k].size() == 1) {
      PsfEntry e;
      e.weights = {sums[k]};
      e.total_weight = sums[k];
      sink(k, std::move(e));
    } else
      sink(k, peaks[k].entry({}));
  }
}

// PSFs of three and four operators. Calls sink(k, entry) for each of the selected functions, in an arbitrary order.
template<scalar S>
void calculate_multi_point(const Snapshot<S> &snapshot, const DiagInfo<S> &diag_seed, const OperatorSet<S> &operators,
                           const std::vector<CanonicalRequests::Tuple> &functions, const std::vector<std::size_t> &selected, const Symmetry<S> &Sym,
                           const std::optional<LogGrid> &grid, const double zero_tol, const std::size_t threads, const double memory, const EntrySink &sink) {
  OperatorSet<S> factors;
  std::vector<OperatorTuple> tuples;
  for (const auto k : selected) {
    auto &names = tuples.emplace_back();
    for (const auto &[id, is_adjoint] : functions[k]) {
      names.push_back(is_adjoint ? id + "^dag" : id);
      if (!factors.contains(names.back())) factors.emplace(names.back(), is_adjoint ? adjoint(operators.at(id)) : operators.at(id));
    }
  }
  const EntrySink selected_sink = [&](const std::size_t i, PsfEntry e) { sink(selected[i], std::move(e)); };
  if (grid)
    MultiPoint<S, Snapshot<S>>(snapshot, diag_seed, factors, tuples, Sym, SliceGrid(*grid, zero_tol), {.threads = threads, .memory = memory}).run(selected_sink);
  else
    exact_multi_point<S>(snapshot, diag_seed, factors, tuples, Sym, memory, selected_sink);
}

// Calls sink(r, entry) for each request r, first for those of one and two operators.
template<scalar S>
void calculate_psfs(const Snapshot<S> &snapshot, const DiagInfo<S> &diag_seed, const AndersonOperators<S> &anderson,
                    const std::vector<OperatorTuple> &requests, const Symmetry<S> &Sym, const std::optional<LogGrid> &grid, const double zero_tol,
                    const std::size_t threads, const double memory, const EntrySink &sink) {
  std::map<OperatorId, Transfer> transfers;
  for (const auto &[id, op] : anderson.canonical) transfers.emplace(id, op.transfer());
  const CanonicalRequests canonical(requests, canonical_forms(anderson.U), transfers);
  const auto &functions = canonical.functions;
  std::vector<std::size_t> small, large;
  std::set<OperatorId> ids;
  for (const auto k : range0(functions.size())) {
    (functions[k].size() <= 2 ? small : large).push_back(k);
    for (const auto &id : functions[k] | ranges::views::keys) ids.insert(id);
  }
  fmt::print("mpnrg: {} functions, {} different ones of {} operators\n", requests.size(), functions.size(), ids.size());

  std::vector<std::vector<std::size_t>> multiples(functions.size()); // requests for each function
  for (const auto r : range0(requests.size()))
    if (const auto &k = canonical.multiples[r].function) multiples[*k].push_back(r);
  const EntrySink all_multiples = [&](const std::size_t k, PsfEntry e) {
    for (const auto r : multiples[k]) {
      auto multiple = r == multiples[k].back() ? std::move(e) : e;
      multiple.operators = requests[r];
      scale(multiple, canonical.multiples[r].coefficient);
      sink(r, std::move(multiple));
    }
  };
  if (!small.empty() || large.empty())
    calculate_two_point(snapshot, diag_seed, anderson.canonical, functions, small, Sym, grid, zero_tol, threads, all_multiples);
  if (!large.empty())
    calculate_multi_point(snapshot, diag_seed, anderson.canonical, functions, large, Sym, grid, zero_tol, threads, memory, all_multiples);
  for (const auto r : range0(requests.size())) {
    if (canonical.multiples[r].function) continue;
    PsfEntry zero;
    zero.operators = requests[r];
    zero.clamped_weight.assign(requests[r].size() - 1, 0.0);
    if (requests[r].size() == 1) zero.weights = {0.0};
    sink(r, std::move(zero));
  }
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

// Checks the entries and writes them to mpnrg_output when they are known, so that only one of them is in memory.
template<scalar S> class PsfOutput {
 private:
   const Snapshot<S> &snapshot;
   const AndersonOperators<S> &anderson;
   std::string filename;
   PsfFile psf; // the entries remain empty
   PsfWriter writer;
   std::vector<PsfEntry> summary; // the peaks only for functions of one and two operators
   double sum_rule = 0;

   [[nodiscard]] static PsfFile header(const Snapshot<S> &snapshot, const AndersonOperators<S> &anderson, const std::vector<OperatorTuple> &requests,
                                       const Params &P, const std::optional<LogGrid> &grid, const double eps_max, const double zero_tol) {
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
     psf.numbers = {{"car_residual", anderson.car_residual},
                    {"interaction_residual", anderson.interaction_residual},
                    {"zero_tol", zero_tol},
                    {"max_transition", snapshot.max_transition()},
                    {"GS_energy", snapshot.manifest().GS_energy}};
     // Files that contain parts of one calculation must agree in the label of the snapshot, made from the hashes of param and data.
     psf.strings = {{"data_fingerprint", fmt::format("{:016x}", snapshot.manifest().data_fingerprint)},
                    {"snapshot", fmt::format("{:016x}{:016x}", snapshot.manifest().param_fingerprint, snapshot.manifest().checkpoint_data_fingerprint)}};
     return psf;
   }

 public:
   PsfOutput(const Snapshot<S> &snapshot_, const AndersonOperators<S> &anderson_, const std::vector<OperatorTuple> &requests, const Params &P,
             const std::optional<LogGrid> &grid, const double eps_max, const double zero_tol) :
     snapshot(snapshot_), anderson(anderson_), filename(P.mpnrg_output.value()), psf(header(snapshot_, anderson_, requests, P, grid, eps_max, zero_tol)),
     writer(filename, psf, requests.size()), summary(requests.size()) {
     fmt::print("mpnrg: partial spectral functions Tr[rho O_1 ... O_l]\n");
   }

   // Entry of request number r. The snapshot has been read.
   void add(const std::size_t r, PsfEntry e) {
     const auto exact = std::complex<double>(seed_average(snapshot.seed_density(), anderson.operators, e.operators));
     double unit = 1.0;
     for (const auto &name : e.operators) unit *= std::max(1.0, max_abs(anderson.operators.at(name)));
     const auto residual = std::abs(e.total_weight - exact);
     if (!(residual <= sum_rule_tolerance * unit))
       throw std::runtime_error(fmt::format("mpnrg: the weights of the partial spectral function of {} add up to ({}, {}) instead of ({}, {}).",
                                            fmt::join(e.operators, " "), e.total_weight.real(), e.total_weight.imag(), exact.real(), exact.imag()));
     sum_rule = std::max(sum_rule, residual);
     fmt::print("  {}: weight {:.12g}{}, {} {}, sum rule {:.1e}\n", fmt::join(e.operators, " "), e.total_weight.real(),
                psf.complex_scalar ? fmt::format("{:+.12g}i", e.total_weight.imag()) : "", e.peaks(), psf.binned ? "bins" : "poles", residual);
     for (const auto &clamped : e.clamped_weight)
       if (std::abs(clamped) > 1e-10 * unit)
         fmt::print("WARNING: weight {:.3g} of {} lies beyond mpnrg_emax={} and is assigned to the outermost bins.\n", std::abs(clamped),
                    fmt::join(e.operators, " "), psf.eps_max);
     check_psf_entry(psf, e, r, !psf.binned);
     writer.write(r, e);
     if (e.axes() > 1) {
       e.bins = std::vector<int>(); // unlike = {}, this releases the memory
       e.energies = std::vector<double>();
       e.weights = std::vector<std::complex<double>>();
     }
     summary[r] = std::move(e);
   }

   // After the last entry
   void finish() {
     const auto adjoints = check_adjoints(summary, psf.binned);
     fmt::print("mpnrg: largest deviation from the sum rules {:.1e}\n", sum_rule);
     if (adjoints.pairs) {
       fmt::print("mpnrg: {} pairs of adjoint functions, largest difference of the weights {:.1e}", adjoints.pairs, adjoints.total);
       if (psf.binned) fmt::print(", of the distributions of two operators {:.1e} (relative)", adjoints.distribution);
       fmt::print("\n");
     }
     psf.numbers["sum_rule_residual"] = sum_rule;
     psf.numbers["adjoint_pairs"] = double(adjoints.pairs);
     psf.numbers["adjoint_weight_residual"] = adjoints.total;
     if (psf.binned) psf.numbers["adjoint_distribution_residual"] = adjoints.distribution;
     writer.finish(psf);
     fmt::print("mpnrg: {} partial spectral functions written to {}\n", summary.size(), filename);
   }
};

// Limit for the matrices in memory, in bytes
[[nodiscard]] inline double memory_limit(const Params &P) {
  if (P.mpnrg_memory > 0.0) return P.mpnrg_memory * 1e9;
  const auto pages = sysconf(_SC_PHYS_PAGES), page_size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0) throw std::runtime_error("mpnrg: the size of the memory is unknown. Set mpnrg_memory.");
  return 0.7 * double(pages) * double(page_size);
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
  // For four operators, one of the energies is a sum of two grid points, each at most one step above the largest transition energy. The
  // other grid points do not depend on eps_max.
  const bool sums = ranges::any_of(requests, [](const auto &names) { return names.size() > 3; });
  const double default_max = snapshot.max_transition() * (sums ? 2.0 * std::pow(10.0, 1.0 / P.mpnrg_bins) : 1.0);
  const double eps_max = P.mpnrg_emax > 0.0 ? P.mpnrg_emax.value() : std::max(default_max, eps_min);
  const double zero_tol = relative_zero_tol * eps_min;
  if (P.mpnrg_poles) {
    fmt::print("mpnrg: exact poles\n");
  } else {
    if (eps_max < eps_min) throw std::invalid_argument(fmt::format("mpnrg_emax={} must not be below mpnrg_emin={}.", eps_max, eps_min));
    grid.emplace(P.mpnrg_bins, eps_min, eps_max);
    fmt::print("mpnrg: grid with {} bins per decade from {} to {}, {} points\n", grid->n_dec(), grid->eps_min(), grid->energy(grid->M()), grid->num_bins());
  }
  PsfOutput<S> psfs(snapshot, anderson, requests, P, grid, eps_max, zero_tol);
  calculate_psfs<S>(snapshot, diag_seed, anderson, requests, Sym, grid, zero_tol, P.task_threads(), memory_limit(P),
                    [&psfs](const std::size_t r, PsfEntry e) { psfs.add(r, std::move(e)); });
  fmt::print("mpnrg: snapshot {} is consistent, shells {} to {}\n", P.mpnrg_snapshot.value(), snapshot.first(), snapshot.last());
  psfs.finish();
}

} // namespace NRG::mpnrg

#endif
