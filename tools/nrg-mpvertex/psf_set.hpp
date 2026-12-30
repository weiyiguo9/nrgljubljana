// psf_set.hpp - merges PSF files of several twists z and several requests, and checks that they belong together

#ifndef _nrg_mpvertex_psf_set_hpp_
#define _nrg_mpvertex_psf_set_hpp_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <mpnrg/psf_file.hpp>

#include "correlators.hpp"

namespace NRG::Mpvertex {

using Complex = std::complex<double>;
using mpnrg::PsfEntry;
using mpnrg::PsfFile;

inline constexpr double same_z = 1e-9; // twists closer than this are the same

// What is kept of a PSF with three or four operators. Its peaks are read when they are evaluated.
struct LargePsf {
  Complex total_weight    = 0.0;
  double clamped_fraction = 0.0; // see detail::clamped_fraction()
  std::string file;
  std::size_t position = 0; // in the file
  bool connected       = false; // without its disconnected part
};

// All PSFs of one twist.
struct Twist {
  double z = 0;
  std::string snapshot; // fingerprint of the calculation, if the files have one
  std::map<OperatorNames, PsfEntry> entries;         // one and two operators
  std::map<OperatorNames, LargePsf> large_entries;   // three and four operators

  [[nodiscard]] const PsfEntry &at(const OperatorNames &names) const {
    const auto it = entries.find(names);
    if (it == entries.end()) throw std::runtime_error(fmt::format("The PSF of ({}) is missing for z={}.", fmt::join(names, " "), z));
    return it->second;
  }
  [[nodiscard]] Complex expectation_value(const std::string &name) const { return at({name}).weights.front(); }
  [[nodiscard]] bool contains(const OperatorNames &names) const { return entries.contains(names) || large_entries.contains(names); }
};

struct PsfSet {
  PsfFile header; // parameters and grid common to all files, without operators and entries
  std::vector<Twist> twists; // in increasing order of z
};

struct NamedPsfFile {
  std::string name;
  PsfFile file;
};

namespace detail {

template<typename T>
void require_equal(const T &value, const T &reference, const std::string &what, const std::string &name, const std::string &reference_name) {
  if (!(value == reference))
    throw std::runtime_error(fmt::format("{} is {} in {} and {} in {}.", what, value, name, reference, reference_name));
}

// Rounding in the last digits, e.g. after a conversion of units, is not a difference.
inline void require_close(const double value, const double reference, const std::string &what, const std::string &name,
                          const std::string &reference_name) {
  if (!(std::abs(value - reference) <= 1e-12 * std::max(std::abs(value), std::abs(reference))))
    throw std::runtime_error(fmt::format("{} is {:.17g} in {} and {:.17g} in {}.", what, value, name, reference, reference_name));
}

inline void check_sum(const PsfEntry &entry, const std::string &name) {
  // For two operators the convention for total_weight depends on what was subtracted. For three, it is the sum of the remaining weights.
  if (entry.connected && entry.operators.size() < 3) return;
  Complex sum = 0.0;
  double scale = std::abs(entry.total_weight);
  for (const auto &w : entry.weights) {
    if (!std::isfinite(w.real()) || !std::isfinite(w.imag()))
      throw std::runtime_error(fmt::format("{}: a weight of ({}) is not finite.", name, fmt::join(entry.operators, " ")));
    sum += w;
    scale += std::abs(w);
  }
  if (!(std::abs(sum - entry.total_weight) <= 1e-9 * scale))
    throw std::runtime_error(fmt::format("{}: the weights of ({}) do not add up to the total weight.", name, fmt::join(entry.operators, " ")));
}

// Largest weight of an axis outside the grid, relative to the sum of the absolute weights.
[[nodiscard]] inline double clamped_fraction(const std::vector<Complex> &clamped_weight, const double absolute_weight) {
  double largest = 0.0;
  for (const auto &w : clamped_weight)
    if (std::abs(w) > 0.0) largest = std::max(largest, std::abs(w) / absolute_weight);
  return largest;
}
[[nodiscard]] inline double clamped_fraction(const PsfEntry &entry) {
  return clamped_fraction(entry.clamped_weight, mpnrg::absolute_weight(entry.weights));
}

} // namespace detail

// Merges files that contain parts of one calculation. Of PSFs with more than two operators, only the total weight and the weight beyond the
// grid are kept. The peaks of these PSFs are not read from the files, see read_large_entry().
class PsfMerger {
 public:
  void add(const std::string &name, const mpnrg::PsfReader &file) {
    auto &twist = add_header(name, file.header());
    for (std::size_t k = 0; k < file.size(); k++) {
      const auto names = file.operators(k);
      check_new(name, twist, names);
      if (names.size() <= 2) {
        add_small(name, twist, file.entry(k));
      } else {
        const auto s = file.summary(k);
        twist.large_entries.emplace(
           names, LargePsf{s.total_weight, detail::clamped_fraction(s.clamped_weight, s.absolute_weight), name, k, s.connected});
      }
    }
  }

  // The same for a file in memory
  void add(const std::string &name, PsfFile file) {
    auto entries = std::move(file.entries);
    file.entries.clear();
    auto &twist = add_header(name, file);
    for (std::size_t k = 0; k < entries.size(); k++) {
      auto &entry = entries[k];
      check_new(name, twist, entry.operators);
      if (entry.operators.size() <= 2) {
        add_small(name, twist, std::move(entry));
      } else {
        detail::check_sum(entry, name);
        twist.large_entries.emplace(entry.operators, LargePsf{entry.total_weight, detail::clamped_fraction(entry), name, k, entry.connected});
      }
    }
  }

  // The merged files, with the twists in the order of z.
  [[nodiscard]] PsfSet finish() {
    if (set_.twists.empty()) throw std::runtime_error("No PSF files.");
    std::sort(set_.twists.begin(), set_.twists.end(), [](const Twist &a, const Twist &b) { return a.z < b.z; });
    return std::move(set_);
  }

 private:
  static void check_new(const std::string &name, const Twist &twist, const OperatorNames &names) {
    if (twist.contains(names))
      throw std::runtime_error(fmt::format("{}: the PSF of ({}) for z={} is present more than once.", name, fmt::join(names, " "), twist.z));
  }
  static void add_small(const std::string &name, Twist &twist, PsfEntry entry) {
    detail::check_sum(entry, name);
    const auto names = entry.operators;
    twist.entries.emplace(names, std::move(entry));
  }

  // Returns the twist to which the file belongs.
  Twist &add_header(const std::string &name, const PsfFile &file) {
    if (set_.twists.empty()) start(name, file);
    const auto &first = set_.header;
    const auto equal = [&name, &reference_name = first_name_](const auto &a, const auto &b, const std::string &what) {
      detail::require_equal(a, b, what, name, reference_name);
    };
    const auto close = [&name, &reference_name = first_name_](const double a, const double b, const std::string &what) {
      detail::require_close(a, b, what, name, reference_name);
    };
    equal(file.symtype, first.symtype, "The symmetry type");
    equal(file.interaction, first.interaction, "The interaction");
    equal(file.complex_scalar, first.complex_scalar, "The use of complex matrices");
    equal(file.binned, first.binned, "The use of bins");
    close(file.T, first.T, "T");
    close(file.U, first.U, "U");
    close(file.Lambda, first.Lambda, "Lambda");
    if (file.binned) {
      // The grids may end at different energies: by default the last point follows from the largest transition energy, which depends on z.
      equal(file.n_dec, first.n_dec, "The number of grid points per decade");
      const int common = std::min(file.M, first.M);
      for (int b = -common; b <= common; b++)
        close(file.grid_points.at(static_cast<std::size_t>(b + file.M)), first.grid_points.at(static_cast<std::size_t>(b + first.M)), "A grid point");
    }
    for (const auto &op : file.operators) {
      const auto [it, inserted] = operators_.try_emplace(op.name, op, name);
      if (!inserted && !(it->second.first == op))
        throw std::runtime_error(fmt::format("The quantum numbers of {} differ in {} and {}.", op.name, name, it->second.second));
    }

    auto twist = std::find_if(set_.twists.begin(), set_.twists.end(), [z = file.z](const Twist &t) { return std::abs(t.z - z) <= same_z; });
    if (twist == set_.twists.end()) twist = set_.twists.insert(set_.twists.end(), Twist{file.z, "", {}, {}});
    if (const auto it = file.strings.find("snapshot"); it != file.strings.end()) {
      if (!twist->snapshot.empty() && twist->snapshot != it->second)
        throw std::runtime_error(fmt::format("{} belongs to another calculation (snapshot) than the other files with z={}.", name, file.z));
      twist->snapshot = it->second;
    }
    return *twist;
  }

  void start(const std::string &name, const PsfFile &file) {
    if (file.symtype != "QSZ") throw std::runtime_error(fmt::format("{}: symmetry type {}, only QSZ is supported.", name, file.symtype));
    if (file.interaction != supported_interaction)
      throw std::runtime_error(fmt::format("{}: the operators q are defined with '{}', expected '{}'.", name, file.interaction, supported_interaction));
    if (!(file.T > 0.0)) throw std::runtime_error(fmt::format("{}: T={} is not positive.", name, file.T));
    first_name_ = name;
    set_.header = file;
    set_.header.operators.clear();
  }

  PsfSet set_;
  std::string first_name_;
  std::map<std::string, std::pair<mpnrg::PsfOperator, std::string>> operators_; // each with the file that defines it
};

// Reads a PSF with more than two operators, with its peaks.
[[nodiscard]] inline PsfEntry read_large_entry(const mpnrg::PsfReader &file, const LargePsf &psf) {
  auto entry = file.entry(psf.position);
  detail::check_sum(entry, psf.file);
  entry.bins = std::vector<int>(); // The energies are sufficient, and each entry can be large. Unlike = {}, this releases the memory.
  return entry;
}

[[nodiscard]] inline PsfSet merge_psf_files(std::vector<NamedPsfFile> files) {
  PsfMerger merger;
  for (auto &[name, file] : files) merger.add(name, std::move(file));
  return merger.finish();
}

// Number of operators in the largest PSF.
[[nodiscard]] inline int rank(const PsfSet &set) {
  std::size_t largest = 0;
  for (const auto &twist : set.twists) {
    for (const auto &item : twist.entries) largest = std::max(largest, item.first.size());
    for (const auto &item : twist.large_entries) largest = std::max(largest, item.first.size());
  }
  return static_cast<int>(largest);
}

// Throws an exception that lists all missing PSFs.
inline void require_psfs(const PsfSet &set, const std::vector<OperatorNames> &required) {
  std::string missing;
  for (const auto &twist : set.twists)
    for (const auto &names : required)
      if (!twist.contains(names)) missing += fmt::format("\n  z={}: {}", twist.z, fmt::join(names, " "));
  if (!missing.empty())
    throw std::runtime_error(
       "PSFs are missing (nrg-mpvertex --request writes the list of all that are needed, with the same --operators and "
       "--spins; a smaller number of --operators evaluates only a part of the vertex):"
       + missing);
}

// Twists that are equally weighted in the average must be equally spaced, modulo 1.
[[nodiscard]] inline bool equally_spaced(const std::vector<Twist> &twists) {
  const auto count = static_cast<double>(twists.size());
  for (std::size_t i = 0; i < twists.size(); i++) {
    const double next = i + 1 < twists.size() ? twists[i + 1].z : twists.front().z + 1.0;
    if (std::abs(next - twists[i].z - 1.0 / count) > 1e-6) return false;
  }
  return true;
}

// The anticommutator {d_s, d^dag_s} = 1 at the beginning of a trace: the total weights of S[d_s, d^dag_s, R] and S[d^dag_s, d_s, R] add up
// to that of S[R], if all three are present. It tests the normalization of the PSFs with three and four operators, in units of U^n for n
// operators q in R. PSFs of three operators that are marked as connected contain R - <R>: their weights add up to zero.
[[nodiscard]] inline double large_sum_rule_residual(const Twist &twist, const double U) {
  double residual = 0.0;
  for (const auto &[names, summary] : twist.large_entries)
    for (const auto spin : both_spins) {
      const auto d = d_id({spin, false}), ddag = d_id({spin, true});
      if (names[0] != d || names[1] != ddag) continue;
      const OperatorNames rest(names.begin() + 2, names.end());
      OperatorNames exchanged = names;
      std::swap(exchanged[0], exchanged[1]);
      const auto other     = twist.large_entries.find(exchanged);
      const auto remainder = twist.entries.find(rest);
      if (other == twist.large_entries.end() || remainder == twist.entries.end()) continue;
      if (summary.connected != other->second.connected) continue; // an error that FourPointTargets::begin_psf() reports
      const Complex expected = summary.connected ? Complex(0.0) : remainder->second.total_weight;
      const double deviation = std::abs(summary.total_weight + other->second.total_weight - expected);
      const auto composite   = std::count_if(rest.begin(), rest.end(), [](const std::string &name) { return !name.starts_with("d"); });
      const double scale     = std::pow(std::abs(U), static_cast<double>(composite));
      if (deviation > 0.0) residual = std::max(residual, scale > 0.0 ? deviation / scale : deviation);
    }
  return residual;
}

// Largest deviation from the equal-time anticommutators {d,d^dag} = 1, {q,d^dag}, {d,q^dag} = contact, {q,q^dag} = U^2 n = U contact,
// each in units of the natural scale 1, U or U^2. It tests normalization, signs and completeness of the fermionic PSFs.
[[nodiscard]] inline double sum_rule_residual(const Twist &twist, const double U) {
  double residual = 0.0;
  const auto compare = [&residual, &twist](const Correlator &correlator, const Complex expected, const double scale) {
    Complex sum = 0.0;
    for (const auto &ordering : orderings(correlator))
      for (const auto &w : twist.at(ordering.operators).weights) sum += w;
    const double deviation = std::abs(sum - expected);
    if (deviation > 0.0) residual = std::max(residual, scale > 0.0 ? deviation / scale : deviation);
  };
  for (const auto spin : both_spins) {
    const auto c       = self_energy_correlators(spin);
    const auto hartree = twist.expectation_value(c.hartree);
    compare(c.G, 1.0, 1.0);
    compare(c.F_L, hartree, std::abs(U));
    compare(c.F_R, std::conj(hartree), std::abs(U));
    compare(c.I, U * hartree, U * U);
  }
  return std::max(residual, large_sum_rule_residual(twist, U));
}

} // namespace NRG::Mpvertex

#endif
