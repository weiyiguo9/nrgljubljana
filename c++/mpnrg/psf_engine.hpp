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
#include "functions.hpp"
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
  void weights(const std::size_t k, const S *rho_A, const S *B_adjoint, const double factor) {
    peaks[k]->add(eps, located, [=](const std::size_t i) -> S { return factor * rho_A[i] * conj_me(B_adjoint[i]); });
  }
};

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

// 'Shells' provides first(), last() and shell(N), like Snapshot.
// PSFs of one and two operators. Calls sink(k, entry) for each of the selected functions, after the last shell.
template<scalar S, typename Shells>
void calculate_two_point(const Shells &snapshot, const DiagInfo<S> &diag_seed, const OperatorSet<S> &operators,
                         const std::vector<CanonicalRequests::Function> &functions, const std::vector<std::size_t> &selected, const Symmetry<S> &Sym,
                         const std::optional<LogGrid> &grid, const double zero_tol, const std::size_t threads, const EntrySink &sink) {
  std::vector<std::size_t> averages; // functions of one operator
  std::map<Transfer, TwoPointGroup> groups;
  OperatorSet<S> needed;
  for (const auto k : selected) {
    const auto &factors = functions[k].factors;
    for (const auto &id : factors | ranges::views::keys) needed.try_emplace(id, operators.at(id));
    const auto &A = factors.front();
    if (factors.size() == 1) {
      averages.push_back(k);
      continue;
    }
    const auto &B = factors.back();
    const auto &op = operators.at(A.first);
    auto &group = groups[A.second ? op.algebra().conjugate(op.transfer()) : op.transfer()];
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
      const auto &[id, is_adjoint] = functions[k].factors.front();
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
    if (functions[k].factors.size() == 1) {
      PsfEntry e;
      e.weights = {sums[k]};
      e.total_weight = sums[k];
      sink(k, std::move(e));
    } else
      sink(k, peaks[k].entry({}));
  }
}

// PSFs of three and four operators. Calls sink(k, entry) for each of the selected functions, in an arbitrary order.
template<scalar S, typename Shells>
void calculate_multi_point(const Shells &snapshot, const DiagInfo<S> &diag_seed, const OperatorSet<S> &operators,
                           const std::vector<CanonicalRequests::Function> &functions, const std::vector<std::size_t> &selected, const Symmetry<S> &Sym,
                           const std::optional<LogGrid> &grid, const double zero_tol, const std::size_t threads, const double memory, const EntrySink &sink) {
  OperatorSet<S> factors;
  std::vector<CoupledTuple> tuples;
  for (const auto k : selected) {
    auto &names = tuples.emplace_back(CoupledTuple{{}, functions[k].channel}).names;
    for (const auto &[id, is_adjoint] : functions[k].factors) {
      names.push_back(is_adjoint ? id + "^dag" : id);
      if (!factors.contains(names.back())) factors.emplace(names.back(), is_adjoint ? adjoint(operators.at(id)) : operators.at(id));
    }
  }
  const EntrySink selected_sink = [&](const std::size_t i, PsfEntry e) { sink(selected[i], std::move(e)); };
  if (grid)
    MultiPoint<S, Shells>(snapshot, diag_seed, factors, tuples, Sym, SliceGrid(*grid, zero_tol), {.threads = threads, .memory = memory}).run(selected_sink);
  else
    exact_multi_point<S>(snapshot, diag_seed, factors, tuples, Sym, memory, selected_sink);
}

// Calls sink(r, entry) for each request r, first for those of one and two operators.
template<scalar S, typename Shells>
void calculate_psfs(const Shells &snapshot, const DiagInfo<S> &diag_seed, const AndersonOperators<S> &anderson,
                    const std::vector<OperatorTuple> &requests, const Symmetry<S> &Sym, const std::optional<LogGrid> &grid, const double zero_tol,
                    const std::size_t threads, const double memory, const EntrySink &sink) {
  std::map<OperatorId, Transfer> transfers;
  for (const auto &[id, op] : anderson.canonical) transfers.emplace(id, op.transfer());
  const CanonicalRequests canonical(requests, anderson.forms, transfers, anderson.canonical.begin()->second.algebra());
  const auto &functions = canonical.functions;
  std::vector<std::size_t> small, large;
  std::set<OperatorId> ids;
  for (const auto k : range0(functions.size())) {
    (functions[k].factors.size() <= 2 ? small : large).push_back(k);
    for (const auto &id : functions[k].factors | ranges::views::keys) ids.insert(id);
  }
  fmt::print("mpnrg: {} functions, {} different ones of {} operators\n", requests.size(), functions.size(), ids.size());

  // Requests that contain each function. A request is passed on when all of its functions are known. The functions that differ only in the
  // channel follow one another, so that few requests wait.
  std::vector<std::vector<std::pair<std::size_t, double>>> users(functions.size());
  std::vector<std::size_t> missing(requests.size());
  for (const auto r : range0(requests.size())) {
    missing[r] = canonical.terms[r].size();
    for (const auto &[k, coefficient] : canonical.terms[r]) users[k].emplace_back(r, coefficient);
  }
  std::map<std::size_t, PsfEntry> sums; // incomplete ones
  const EntrySink all_requests = [&](const std::size_t k, PsfEntry e) {
    for (const auto i : range0(users[k].size())) {
      const auto &[r, coefficient] = users[k][i];
      auto term = i + 1 == users[k].size() ? std::move(e) : e;
      const auto axes = requests[r].size() - 1;
      scale(term, coefficient);
      if (const auto it = sums.find(r); it != sums.end()) {
        add_entry(it->second, term, axes, axes > 1 ? smallest_stored_weight : 0.0);
        term = std::move(it->second);
        sums.erase(it);
      }
      term.operators = requests[r];
      if (--missing[r] > 0)
        sums.emplace(r, std::move(term));
      else
        sink(r, std::move(term));
    }
  };
  if (!small.empty() || large.empty())
    calculate_two_point(snapshot, diag_seed, anderson.canonical, functions, small, Sym, grid, zero_tol, threads, all_requests);
  if (!large.empty())
    calculate_multi_point(snapshot, diag_seed, anderson.canonical, functions, large, Sym, grid, zero_tol, threads, memory, all_requests);
  for (const auto r : range0(requests.size())) {
    if (!canonical.terms[r].empty()) continue;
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

   // Average of a product of requested operators with the density matrix of the seed
   [[nodiscard]] std::complex<double> average(const OperatorTuple &names) const {
     std::map<OperatorId, Transfer> transfers;
     for (const auto &[id, op] : anderson.canonical) transfers.emplace(id, op.transfer());
     const CanonicalRequests canonical({names}, anderson.forms, transfers, anderson.canonical.begin()->second.algebra());
     std::complex<double> sum = 0;
     for (const auto &[k, coefficient] : canonical.terms.front()) {
       const auto &f = canonical.functions[k];
       std::vector<TransferOperator<S>> ops;
       for (const auto &[id, is_adjoint] : f.factors) ops.push_back(is_adjoint ? adjoint(anderson.canonical.at(id)) : anderson.canonical.at(id));
       std::vector<const TransferOperator<S> *> pointers;
       for (const auto &op : ops) pointers.push_back(&op);
       sum += coefficient * std::complex<double>(seed_average(snapshot.seed_density(), pointers, f.channel));
     }
     return sum;
   }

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
     // The functions in the file are those of the components of the operators for all symmetry types. They have the quantum numbers of
     // QSZ, and nrg-mpvertex reads nothing else. symtype in the file therefore remains QSZ.
     const auto transfers = name_transfers();
     for (const auto &tuple : requests)
       for (const auto &name : tuple)
         if (ranges::none_of(psf.operators, [&n = name](const auto &op) { return op.name == n; })) {
           const auto &t = transfers.at(name);
           psf.operators.push_back({name, t.charge, t.spin, t.charge % 2 != 0});
         }
     psf.numbers = {{"car_residual", anderson.car_residual},
                    {"interaction_residual", anderson.interaction_residual},
                    {"zero_tol", zero_tol},
                    {"max_transition", snapshot.max_transition()},
                    {"GS_energy", snapshot.manifest().GS_energy}};
     // Files that contain parts of one calculation must agree in the label of the snapshot, made from the hashes of param and data.
     psf.strings = {{"solver_symtype", P.symtype.value()},
                    {"data_fingerprint", fmt::format("{:016x}", snapshot.manifest().data_fingerprint)},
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
     const auto exact = average(e.operators);
     double unit = 1.0;
     for (const auto &name : e.operators) {
       double largest = 0;
       for (const auto &form : anderson.forms.at(name)) largest += std::abs(form.coefficient) * max_abs(anderson.canonical.at(form.id));
       unit *= std::max(1.0, largest);
     }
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
  const auto anderson = make_anderson_operators(operators_seed, diag_seed, std::nullopt, seed_tolerance, algebra_of(P.symtype.value()));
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
