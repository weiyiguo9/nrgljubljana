// snapshot.hpp - Snapshot of an NRG run for multipoint NRG (docs/docs/mpnrg.md)
//
// The mpnrg=snapshot run is an ordinary NRG run with the FDM backward sweep. It leaves in its checkpoint directory the
// unitaries (unitaryN), the reduced density matrices of the kept states (rhofdmN), the weights of the discarded states
// (rhoddN) and the manifest written here, which identifies the calculation and contains the numbers of each shell. The
// mpnrg=psf run performs no NRG sweep. It reads these files through the read-only class Snapshot. The conventions that a
// user of ShellData must know are documented in docs/docs/mpnrg.md.

#ifndef _mpnrg_snapshot_hpp_
#define _mpnrg_snapshot_hpp_

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "../traits.hpp"
#include "../invar.hpp"
#include "../params.hpp"
#include "../eigen.hpp"
#include "../operators.hpp"
#include "../subspaces.hpp"
#include "../symmetry.hpp"
#include "../stats.hpp"
#include "../dmnrg.hpp"
#include "../numerics.hpp"
#include "../core.hpp" // SubspaceStructure(diagprev, Sym)

namespace NRG::mpnrg {

using namespace std::string_literals;

inline const auto fn_manifest {"mpnrg_manifest"s};
inline constexpr int snapshot_schema_version = 1;

// Numbers of one shell, from Stats and Step of the snapshot run.
struct ShellRecord {
  double scale = 0;        // Step::scale(): unit of the eigenvalues
  double shell_offset = 0; // Stats::shell_offsets: ground energy of the shell relative to that of the last shell
  double wn = 0;           // Stats::wn: total weight of the discarded states, including the environment
  double wnfactor = 0;     // Stats::wnfactor: weight of one state at fdm_min, including the environment
  double fdm_min = 0;      // Stats::fdm_min: lowest abs_zero() of the discarded states; inf without discarded states
  [[nodiscard]] double weight(const double abs_zero, const double T) const {
    return wnfactor != 0.0 ? std::exp(-(abs_zero - fdm_min) / T) * wnfactor : 0.0;
  }
};

// Parameters which must agree between the two runs: those that determine the Hamiltonian, the shells, the truncation and
// the density matrix for a given data file.
inline std::map<std::string, std::string> snapshot_parameters(const Params &P) {
  std::map<std::string, std::string> values{{"Nmax", std::to_string(P.Nmax)}, {"channels", std::to_string(P.channels)}};
  for (const parambase *p : std::initializer_list<const parambase *>{
         &P.symtype, &P.T, &P.Lambda, &P.z, &P.discretization, &P.bandrescale, &P.Ninit, &P.polarized, &P.rungs, &P.absolute,
         &P.data_has_rescaled_energies, &P.keep, &P.keepenergy, &P.keepmin, &P.keepall, &P.safeguard, &P.safeguardmax, &P.fixeps})
    values.emplace(p->getkeyword(), p->value_str());
  return values;
}

// Text file with one record per line: a keyword followed by its values. Doubles are written with full precision.
struct SnapshotManifest {
  bool complex = false;                // type of the matrix elements
  std::uint64_t param_fingerprint = 0; // stored in all checkpoint files of the snapshot
  std::uint64_t checkpoint_data_fingerprint = 0;
  std::uint64_t data_fingerprint = 0;  // of the file data alone
  std::uint64_t chain_fingerprint = 0; // of chain_file; 0 for scalar chains
  double GS_energy = 0;                // total ground-state energy
  double fdm_origin = 0;               // Stats::fdm_origin and Stats::log_ZZG: Z = exp(log_ZZG - fdm_origin/T) relative to GS_energy
  double log_ZZG = 0;
  std::map<std::string, std::string> parameters;
  std::map<size_t, ShellRecord> shells;

  static void remove(const std::string &dir) {
    std::error_code ec;
    std::filesystem::remove(dir + "/" + fn_manifest, ec);
    if (ec) throw std::runtime_error(fmt::format("Can't remove {}/{}: {}", dir, fn_manifest, ec.message()));
  }

  // The file is renamed when it is complete.
  void save(const std::string &dir) const {
    const auto fn = dir + "/" + fn_manifest, tmp_fn = fn + ".tmp";
    auto F = safe_open(tmp_fn);
    F << "# Snapshot for multipoint NRG, docs/docs/mpnrg.md\n"
      << "version " << snapshot_schema_version << '\n'
      << "complex " << complex << '\n'
      << "param_fingerprint " << param_fingerprint << '\n'
      << "checkpoint_data_fingerprint " << checkpoint_data_fingerprint << '\n'
      << "data_fingerprint " << data_fingerprint << '\n'
      << "chain_fingerprint " << chain_fingerprint << '\n'
      << fmt::format("GS_energy {:.17e}\nfdm_origin {:.17e}\nlog_ZZG {:.17e}\n", GS_energy, fdm_origin, log_ZZG);
    for (const auto &[key, value] : parameters) F << "param " << key << ' ' << value << '\n';
    F << "# shell N scale shell_offset wn wnfactor fdm_min\n";
    for (const auto &[N, s] : shells)
      F << fmt::format("shell {} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}\n", N, s.scale, s.shell_offset, s.wn, s.wnfactor, s.fdm_min);
    F << "end\n";
    safe_close(F, tmp_fn);
    std::filesystem::rename(tmp_fn, fn);
  }

  static SnapshotManifest load(const std::string &dir) {
    const auto fn = dir + "/" + fn_manifest;
    std::ifstream F(fn);
    if (!F) throw std::runtime_error(fmt::format("Can't open {}: {} is not a complete snapshot of an mpnrg=snapshot run", fn, dir));
    SnapshotManifest m;
    std::map<std::string, std::string> fields;
    bool complete = false;
    const auto malformed = [&fn](const std::string &line) { return std::runtime_error(fmt::format("Malformed {}: [{}]", fn, line)); };
    for (std::string line; !complete && std::getline(F, line);) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream in(line);
      std::string key;
      in >> key;
      if (key == "end") {
        complete = true;
      } else if (key == "shell") {
        size_t N = 0;
        ShellRecord s;
        if (!(in >> N)) throw malformed(line);
        for (auto *x : {&s.scale, &s.shell_offset, &s.wn, &s.wnfactor, &s.fdm_min})
          if (std::string token; !(in >> token) || !parse_double(token, *x)) throw malformed(line);
        if (!m.shells.emplace(N, s).second) throw malformed(line);
      } else {
        const bool parameter = key == "param";
        if (parameter && !(in >> key)) throw malformed(line);
        std::string value;
        if (in.peek() == ' ') in.get();
        std::getline(in, value);
        if (!(parameter ? m.parameters : fields).emplace(key, value).second) throw malformed(line);
        // Other fields of a different version are not interpreted.
        if (!parameter && key == "version" && value != std::to_string(snapshot_schema_version))
          throw std::runtime_error(fmt::format("Unsupported snapshot version {} in {}, expected {}: repeat the mpnrg=snapshot run with this "
                                               "release", value, fn, snapshot_schema_version));
      }
    }
    if (!complete) throw std::runtime_error(fmt::format("Truncated {}", fn));
    const auto field = [&](const std::string &key, auto &x) {
      const auto it = fields.find(key);
      if (it == fields.end()) throw std::runtime_error(fmt::format("Malformed {}: missing {}", fn, key));
      bool ok = false;
      if constexpr (std::is_same_v<std::decay_t<decltype(x)>, double>) {
        ok = parse_double(it->second, x);
      } else {
        std::istringstream in(it->second);
        ok = bool(in >> x) && (in >> std::ws).eof();
      }
      if (!ok) throw malformed(key + " " + it->second);
    };
    int version = 0;
    field("version", version);
    field("complex", m.complex);
    field("param_fingerprint", m.param_fingerprint);
    field("checkpoint_data_fingerprint", m.checkpoint_data_fingerprint);
    field("data_fingerprint", m.data_fingerprint);
    field("chain_fingerprint", m.chain_fingerprint);
    field("GS_energy", m.GS_energy);
    field("fdm_origin", m.fdm_origin);
    field("log_ZZG", m.log_ZZG);
    return m;
  }

  // Throws unless the snapshot belongs to the inputs described by 'own'.
  void require_same_calculation(const SnapshotManifest &own, const std::string &dir) const {
    if (data_fingerprint != own.data_fingerprint)
      throw std::runtime_error(fmt::format("The snapshot in {} was calculated from a different data file: mpnrg=psf needs the same data", dir));
    if (chain_fingerprint != own.chain_fingerprint)
      throw std::runtime_error(fmt::format("The snapshot in {} was calculated from a different chain_file", dir));
    for (const auto &[key, value] : own.parameters) {
      const auto it = parameters.find(key);
      if (it == parameters.end()) throw std::runtime_error(fmt::format("The snapshot in {} does not contain the parameter {}", dir, key));
      if (it->second != value)
        throw std::runtime_error(fmt::format("{} is [{}] in the snapshot in {} and [{}] in this run: mpnrg=psf needs the parameters of the "
                                             "mpnrg=snapshot run", key, it->second, dir, value));
    }
    if (complex != own.complex) throw std::runtime_error(fmt::format("The snapshot in {} has another type of matrix elements (real or complex)", dir));
  }

 private:
  static bool parse_double(const std::string &token, double &x) { // also inf, which operator>> does not read
    char *end = nullptr;
    x = std::strtod(token.c_str(), &end);
    return !token.empty() && *end == '\0' && !std::isnan(x);
  }
};

// The part of the manifest known from the input files.
template<scalar S> SnapshotManifest describe_inputs(const Params &P) {
  SnapshotManifest m;
  m.complex = is_complex<S>::value;
  m.data_fingerprint = checkpoint_file_fingerprint("data");
  if (P.matrix_chain_requested()) m.chain_fingerprint = checkpoint_file_fingerprint(P.chain_file.value());
  m.parameters = snapshot_parameters(P);
  return m;
}

// Called in the snapshot run after calc_ZnD().
template<scalar S> SnapshotManifest make_manifest(const Params &P, const Stats<S> &stats) {
  auto m = describe_inputs<S>(P);
  m.param_fingerprint = P.checkpoint_param_fingerprint;
  m.checkpoint_data_fingerprint = P.checkpoint_data_fingerprint;
  m.GS_energy = stats.GS_energy;
  m.fdm_origin = stats.fdm_origin;
  m.log_ZZG = stats.log_ZZG;
  for (Step step(P); !step.end(); step.next()) {
    const auto N = step.ndx();
    m.shells[N] = {step.scale(), stats.shell_offsets[N], stats.wn[N], stats.wnfactor[N], stats.fdm_min[N]};
  }
  return m;
}

// Everything known about shell N. diag contains all computed states with the eigenvector blocks, so that diag and
// substruct can be passed to Symmetry::recalc_*() together with operators in the kept basis of the previous shell.
template<scalar S> struct ShellData {
  size_t N = 0;
  bool last = false;
  ShellRecord record;
  DiagInfo<S> diag;            // all states; Krange()/Drange() are the kept/discarded states in the sense of the FDM
  SubspaceStructure substruct; // ancestor subspaces
  DensMatElements<S> rho;      // not last: reduced density matrix of the later shells, on the kept states;
                               // last: weights of all states (diagonal matrix)
  DensMatDiagonal discarded;   // not last: weights of the discarded states, indexed by state (0 for the kept ones);
                               // last: empty, the weights are in rho
};

template<typename MF> double trace(const DensMatDiagonal &w, MF mult) {
  double sum = 0;
  for (const auto &[I, v] : w)
    for (const auto x : v) sum += mult(I) * x;
  return sum;
}

// The weights are fractions of 1, so that values below the absolute tolerance do not matter.
inline bool weights_agree(const double a, const double b) { return std::abs(a - b) <= 1e-8 * std::abs(b) + 1e-14; }

// Consistency of one shell: blocks of the eigenvectors against the ancestor layout, ranges of kept and discarded states,
// dimensions, traces and Boltzmann factors of the density matrices. 'later' is the weight of all later shells.
template<scalar S>
void check_shell(const ShellData<S> &shell, const double later, const Symmetry<S> &Sym, const double T) {
  const auto require = [&shell](const bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(fmt::format("Inconsistent snapshot, shell {}: {}", shell.N, what));
  };
  size_t sectors = 0;
  for (const auto &[I, layout] : shell.substruct)
    if (layout.total()) {
      sectors++;
      require(shell.diag.contains(I), fmt::format("missing subspace {}", I.str()));
    }
  require(shell.diag.size() == sectors, "subspaces that do not follow from the previous shell");
  require(shell.rho.size() == sectors, "wrong number of subspaces in the density matrix");
  require(shell.discarded.size() == (shell.last ? 0 : sectors), "wrong number of subspaces in the weights of the discarded states");
  for (const auto &[I, eig] : shell.diag) {
    const auto in = " in subspace " + I.str();
    const auto &layout = shell.substruct.at(I);
    const size_t all = eig.getnrall(), kept = eig.getnrkept();
    require(all == layout.total() && eig.getdim() == all, "the number of states is not the dimension given by the ancestors" + in);
    require(eig.getnrstored() == all, "truncated eigenvectors" + in);
    require(eig.U.size() == layout.combs(), "wrong number of eigenvector blocks" + in);
    for (const auto i : range0(layout.combs()))
      require(size1(eig.U.get(i)) == all && size2(eig.U.get(i)) == layout.rmax(i), fmt::format("wrong dimensions of eigenvector block {}{}", i, in));
    require(kept <= all && (!shell.last || kept == all), "wrong number of kept states" + in);
    const size_t boundary = eig.Krange().size();
    require(boundary == (shell.last ? 0 : kept) && size_t(eig.Drange().size()) == all - boundary, "wrong marker of the last shell" + in);

    const auto rho = shell.rho.find(I);
    const auto dim = shell.last ? all : kept;
    require(rho != shell.rho.end() && size_t(size1(rho->second)) == dim && size_t(size2(rho->second)) == dim, "wrong dimensions of the density matrix" + in);
    if (!shell.last) {
      const auto w = shell.discarded.find(I);
      require(w != shell.discarded.end() && w->second.size() == all, "wrong number of discarded-state weights" + in);
    }
    for (const auto i : range0(all)) {
      const auto w = shell.last ? std::real(rho->second(i, i)) : shell.discarded.at(I)[i];
      const auto expected = i < boundary ? 0.0 : shell.record.weight(eig.values.abs_zero(i), T);
      require(weights_agree(w, expected), fmt::format("weight {} of state {}{}, expected {} from its energy", w, i, in, expected));
    }
  }
  const auto mult = Sym.multfnc();
  const auto tr = shell.rho.trace(mult);
  const auto expected = shell.last ? shell.record.wn : later;
  require(weights_agree(tr, expected), fmt::format("trace {} of the density matrix, expected {}", tr, expected));
  if (!shell.last) {
    const auto tr_D = trace(shell.discarded, mult);
    require(weights_agree(tr_D, shell.record.wn), fmt::format("weight {} of the discarded states, expected {}", tr_D, shell.record.wn));
  }
}

// One step of the backward sweep, from both density matrices of 'shell' to that of the states from which it is built (the kept
// states of the previous shell, or the seed), whose numbers are given by 'previous':
//   rho(N-1)_A = sum_{I, i: ancestor(I,i)=A} mult(I)/mult(A) U_I(i)^dagger [rho(N) + weights(N)]_I U_I(i).
template<scalar S>
[[nodiscard]] DensMatElements<S> reduced_density_matrix(const ShellData<S> &shell, const DiagInfo<S> &previous, const Symmetry<S> &Sym) {
  DensMatElements<S> reduced;
  for (const auto &[A, eig] : previous) reduced[A] = Matrix_traits<S>::Zero(eig.getnrkept(), eig.getnrkept());
  for (const auto &[I, eig] : shell.diag) {
    const auto &layout = shell.substruct.at(I);
    const auto &rho = shell.rho.at(I);
    Matrix_traits<S> full = Matrix_traits<S>::Zero(eig.getnrall(), eig.getnrall());
    if (rho.size()) full.topLeftCorner(rho.rows(), rho.cols()) = rho;
    if (!shell.last)
      for (const auto i : eig.Drange()) full(i, i) = shell.discarded.at(I)[i];
    for (const auto i : range0(layout.combs())) {
      if (!layout.exists(i)) continue;
      const auto A = layout.ancestor(i);
      const auto &U = eig.U.get(i);
      const Matrix_traits<S> rhoU = full * U;
      reduced.at(A).noalias() += (double(Sym.mult(I)) / double(Sym.mult(A))) * (U.adjoint() * rhoU);
    }
  }
  return reduced;
}

// Compares the density matrix of the kept states of the previous shell with the reduction of 'shell'. This connects the
// orientation and the order of the blocks U, the ancestors and the density matrices.
template<scalar S>
void check_reduction(const ShellData<S> &shell, const DensMatElements<S> &previous, const DiagInfo<S> &basis, const Symmetry<S> &Sym) {
  const auto reduced = reduced_density_matrix(shell, basis, Sym);
  for (const auto &[A, m] : previous) {
    const auto difference = (m - reduced.at(A)).norm();
    if (!(difference <= 1e-10 * m.norm() + 1e-14))
      throw std::runtime_error(fmt::format("Inconsistent snapshot: the density matrix of shell {} in subspace {} does not follow from shell {}: "
                                           "difference {}", shell.N - 1, A.str(), shell.N, difference));
  }
}

// Read-only view of the snapshot. The constructor reads all shells once, one at a time, and checks them. Afterwards only
// the energies of the shells and the numbers of kept states are in memory; shell(N) reads the matrices again. The const
// member functions can be called from several threads.
template<scalar S> class Snapshot {
 private:
  const Params &P;
  const Symmetry<S> &Sym;
  std::string dir;
  SnapshotManifest manifest_;
  DensMatElements<S> seed_density_;
  double max_transition_ = 0;
  std::vector<DiagInfo<S>> kept_; // seed, then the kept states of each shell; without eigenvectors

  [[nodiscard]] size_t index(const size_t N) const {
    if (N < first() || N > last()) throw std::out_of_range(fmt::format("Snapshot: shell {} is outside {} to {}", N, first(), last()));
    return N - first();
  }

  // Largest excitation energy between two states of a shell of which at least one is discarded.
  static double max_transition(const DiagInfo<S> &diag) {
    double highest = 0;
    bool discarded = false;
    for (const auto &eig : diag.eigs()) {
      discarded = discarded || eig.Drange().size() > 0;
      for (const auto i : range0(eig.getnrall())) highest = std::max(highest, double(eig.values.abs_zero(i)));
    }
    return discarded ? highest : 0.0;
  }

  void check_manifest() const {
    manifest_.require_same_calculation(describe_inputs<S>(P), dir);
    double total = 0;
    bool complete = manifest_.shells.size() == P.Nmax - P.first_iteration();
    for (Step step(P); complete && !step.end(); step.next()) {
      const auto it = manifest_.shells.find(step.ndx());
      complete = it != manifest_.shells.end() && std::abs(it->second.scale - step.scale()) <= 1e-12 * step.scale();
      if (complete) total += it->second.wn;
    }
    if (!complete) throw std::runtime_error(fmt::format("The shells listed in {}/{} are not those of this run", dir, fn_manifest));
    if (!(std::abs(total - 1.0) <= 1e-10)) throw std::runtime_error(fmt::format("Inconsistent snapshot: the weights of the shells add up to {}", total));
  }

 public:
  // seed: eigenvalues from data; P: parameters of the present run
  Snapshot(const std::string &dir_, const DiagInfo<S> &seed, const Params &P_, const Symmetry<S> &Sym_)
    : P(P_), Sym(Sym_), dir(dir_), manifest_(SnapshotManifest::load(dir_)) {
    check_manifest();
    kept_.reserve(last() - first() + 2);
    kept_.push_back(seed);
    DensMatElements<S> previous; // density matrix of the preceding shell
    for (size_t N = first(); N <= last(); N++) {
      auto current = shell(N);
      double later = 0;
      for (size_t n = N + 1; n <= last(); n++) later += record(n).wn;
      check_shell(current, later, Sym, P.T);
      if (N > first()) check_reduction(current, previous, previous_basis(N), Sym);
      if (N == first()) seed_density_ = reduced_density_matrix(current, seed, Sym);
      max_transition_ = std::max(max_transition_, max_transition(current.diag));
      previous.swap(current.rho);
      current.diag.truncate_perform();
      current.diag.clear_eigenvectors();
      kept_.push_back(std::move(current.diag));
    }
  }
  Snapshot(const Snapshot &) = delete;
  Snapshot &operator=(const Snapshot &) = delete;

  [[nodiscard]] size_t first() const noexcept { return P.first_iteration(); }
  [[nodiscard]] size_t last() const noexcept { return P.Nmax - 1; }
  [[nodiscard]] const SnapshotManifest &manifest() const noexcept { return manifest_; }
  [[nodiscard]] const ShellRecord &record(const size_t N) const { return manifest_.shells.at(N); }

  // Basis from which shell N is built: the kept states of shell N-1, or the seed for the first shell. No eigenvectors.
  [[nodiscard]] const DiagInfo<S> &previous_basis(const size_t N) const { return kept_.at(index(N)); }
  // Kept states of shell N without eigenvectors, for MatrixElements::trim(). All states for the last shell.
  [[nodiscard]] const DiagInfo<S> &kept_basis(const size_t N) const { return kept_.at(index(N) + 1); }

  // Full density matrix, traced over all sites added to the seed. Gives the exact expectation values of all operators of the seed.
  [[nodiscard]] const DensMatElements<S> &seed_density() const noexcept { return seed_density_; }
  // Bound for the absolute values of the energies in all partial spectral functions.
  [[nodiscard]] double max_transition() const noexcept { return max_transition_; }

  // Reads shell N from the disk.
  [[nodiscard]] ShellData<S> shell(const size_t N) const {
    ShellData<S> s;
    s.substruct = SubspaceStructure{previous_basis(N), Sym};
    s.N = N;
    s.last = N == last();
    s.record = record(N);
    ForeignCheckpoint source{dir, manifest_.param_fingerprint, manifest_.checkpoint_data_fingerprint, true};
    s.diag.load_foreign(N, P, source);
    for (auto &eig : s.diag.eigs()) eig.values.set_shell_offset(s.record.shell_offset); // for abs_G(), not in the file
    s.rho.load_foreign(N, P, fn_rhoFDM, source);
    if (!s.last) {
      DensMatElements<S> weights;
      weights.load_foreign(N, P, fn_rhoDD, source);
      for (const auto &[I, m] : weights) {
        auto &w = s.discarded[I];
        for (const auto i : range0(size1(m))) w.push_back(std::real(m(i, i)));
      }
    }
    return s;
  }
};

} // namespace NRG::mpnrg

#endif
