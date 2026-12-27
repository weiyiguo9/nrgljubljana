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

// What is kept of a PSF with three or four operators. Its peaks are read again when they are evaluated.
struct PsfSummary {
  Complex total_weight    = 0.0;
  double clamped_fraction = 0.0; // see detail::clamped_fraction()
  std::string file;
};

// All PSFs of one twist.
struct Twist {
  double z = 0;
  std::string snapshot; // fingerprint of the calculation, if the files have one
  std::map<OperatorNames, PsfEntry> entries;         // one and two operators
  std::map<OperatorNames, PsfSummary> large_entries; // three and four operators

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
  if (entry.connected) return; // the convention for total_weight then depends on what was subtracted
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
[[nodiscard]] inline double clamped_fraction(const PsfEntry &entry) {
  double total = 0.0, largest = 0.0;
  for (const auto &w : entry.weights) total += std::abs(w);
  for (const auto &w : entry.clamped_weight)
    if (std::abs(w) > 0.0) largest = std::max(largest, std::abs(w) / total);
  return largest;
}

} // namespace detail

// Merges the files one after the other, so that only one of them has to be in memory besides the result. The peaks are moved, not copied.
// Of PSFs with more than two operators only a summary is kept.
class PsfMerger {
 public:
  void add(const std::string &name, PsfFile file) {
    auto entries = std::move(file.entries);
    file.entries.clear();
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
    for (auto &entry : entries) {
      detail::check_sum(entry, name);
      const auto names = entry.operators;
      if (twist->contains(names))
        throw std::runtime_error(fmt::format("{}: the PSF of ({}) for z={} is present more than once.", name, fmt::join(names, " "), file.z));
      if (names.size() <= 2)
        twist->entries.emplace(names, std::move(entry));
      else
        twist->large_entries.emplace(names, PsfSummary{entry.total_weight, detail::clamped_fraction(entry), name});
    }
  }

  // The merged files, with the twists in the order of z.
  [[nodiscard]] PsfSet finish() {
    if (set_.twists.empty()) throw std::runtime_error("No PSF files.");
    std::sort(set_.twists.begin(), set_.twists.end(), [](const Twist &a, const Twist &b) { return a.z < b.z; });
    return std::move(set_);
  }

 private:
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
// operators q in R.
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
      const double deviation = std::abs(summary.total_weight + other->second.total_weight - remainder->second.total_weight);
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
