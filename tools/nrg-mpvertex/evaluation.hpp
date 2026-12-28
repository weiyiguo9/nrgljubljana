// evaluation.hpp - evaluates all quantities that need PSFs of one and two operators only, and adds up the vertex. See four_point.hpp for the
// classes with three and four operators.

#ifndef _nrg_mpvertex_evaluation_hpp_
#define _nrg_mpvertex_evaluation_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "estimators.hpp"
#include "psf_set.hpp"
#include "two_point.hpp"

namespace NRG::Mpvertex {

enum class Merge {
  averaged, // average the correlators over z, then estimate the self-energy
  per_z     // estimate the self-energy for each z, then average it
};

struct VertexMesh {
  Channel channel = Channel::t;    // parametrization, Eq. (138)
  std::vector<int> fermionic;       // nu in lattice units
  std::vector<int> fermionic_prime; // nu'
  std::vector<int> transfer;        // omega
  double unit = 0.0;                // energy of one lattice unit
};

struct SpinResult {
  Complex hartree = 0.0;
  std::vector<Block> G, F_L, F_R, I, symmetric, left, right; // [frequency]
  std::vector<double> condition_G, condition_symmetric;      // the largest over z for Merge::per_z
};

// Values of a class of the vertex and, for each of them, the sum of the absolute values of all contributions.
struct ClassTable {
  ::Eigen::MatrixXcd value; // on Matsubara frequencies
  ::Eigen::MatrixXd magnitude;
  // In the Keldysh formalism, instead of 'value': the components of the correlator, with the bits k-1 of the Keldysh indices of its operators
  // (contact, two legs or four legs) in the position, the first of them highest. 'magnitude' then adds up the norms of these vectors.
  std::vector<::Eigen::MatrixXcd> components{};
};

struct FormalismResult {
  bool keldysh = false;
  Components components;                             // spin components of the vertex; the others are absent from all maps below
  std::vector<double> fermionic, bosonic;            // frequencies omega_n (not i omega_n) or real frequencies
  std::array<SpinResult, 2> spins;                   // up, down
  // K_1^r(omega_r) of Eq. (138) for the bosonic frequencies: sign * G[contact, contact](-omega_r), Keldysh indices of the contacts
  std::map<std::pair<Channel, std::size_t>, std::vector<Block>> k1; // [channel, position in spin_configurations][frequency]
  double U = 0.0;

  // The vertex in factorized form: each class at all values of its arguments that occur for the points (nu, nu', omega) of the mesh.
  // VertexSlice adds up the terms. Empty if the mesh is empty.
  VertexMesh mesh;
  std::array<std::vector<int>, 3> transfer; // [channel] -> omega_r in lattice units, in increasing order
  std::map<std::pair<Channel, std::size_t>, std::vector<Block>> vertex_k1; // [channel, position in spin_configurations][position in 'transfer']

  // Classes from PSFs of more than two operators, see four_point.hpp and four_point_keldysh.hpp
  int rank = 2; // largest number of operators in the PSFs, the same for all components: 3 with K_2 and K_2', 4 also with the core
  std::array<std::vector<int>, 3> nu_prime;                                // [channel] -> nu'_r in lattice units, in increasing order
  std::map<std::pair<Channel, std::size_t>, std::array<ClassTable, 2>> k2; // K_2^r and K_2'^r, rows nu or nu'_r, columns omega_r
  std::vector<std::map<std::size_t, ClassTable>> core;                     // [position in mesh.transfer][component], rows nu, columns nu'
  double condition_G = 1.0;                                                // the largest at the frequencies of the legs of these classes

  [[nodiscard]] bool has_vertex() const { return !mesh.fermionic.empty() && !mesh.fermionic_prime.empty() && !mesh.transfer.empty(); }
};

// All sums of an element of a and one of b, in increasing order and without repetitions.
[[nodiscard]] inline std::vector<int> distinct_sums(const std::vector<int> &a, const std::vector<int> &b) {
  if (a.empty() || b.empty()) return {};
  const auto [a_min, a_max] = std::minmax_element(a.begin(), a.end());
  const auto [b_min, b_max] = std::minmax_element(b.begin(), b.end());
  const int smallest        = *a_min + *b_min;
  std::vector<char> present(static_cast<std::size_t>(*a_max + *b_max - smallest) + 1, 0);
  for (const int x : a)
    for (const int y : b) present[static_cast<std::size_t>(x + y - smallest)] = 1;
  std::vector<int> result;
  for (std::size_t i = 0; i < present.size(); i++)
    if (present[i] != 0) result.push_back(smallest + static_cast<int>(i));
  return result;
}

// The values of a linear function of nu, nu' and omega at all points of the mesh.
template <typename F> [[nodiscard]] std::vector<int> values_on_mesh(const VertexMesh &mesh, F &&function) {
  const auto scaled = [](std::vector<int> values, const int factor) {
    for (auto &value : values) value *= factor;
    return values;
  };
  return distinct_sums(distinct_sums(scaled(mesh.fermionic, function(1, 0, 0)), scaled(mesh.fermionic_prime, function(0, 1, 0))),
                       scaled(mesh.transfer, function(0, 0, 1)));
}

// The frequencies omega_r and nu'_r of the channel r at all points of the mesh. nu_r is nu in all channels.
[[nodiscard]] inline std::vector<int> transfer_frequencies(const Channel r, const VertexMesh &mesh) {
  return values_on_mesh(mesh, [r, &mesh](const int nu, const int nu_prime, const int omega) {
    return transfer_frequency(r, leg_frequencies(mesh.channel, nu, nu_prime, omega));
  });
}
[[nodiscard]] inline std::vector<int> nu_prime_frequencies(const Channel r, const VertexMesh &mesh) {
  return values_on_mesh(mesh, [r, &mesh](const int nu, const int nu_prime, const int omega) {
    return nu_prime_frequency(r, leg_frequencies(mesh.channel, nu, nu_prime, omega));
  });
}

// The vertex at one transfer frequency of the mesh, the sum of the classes that the result contains, Eq. (140):
//   Gamma = Gamma_bare + sum_r [K_1^r(omega_r) + K_2^r(nu_r, omega_r) + K_2'^r(nu'_r, omega_r)] + core.
class VertexSlice {
 public:
  using Table = ::Eigen::MatrixXcd; // rows nu, columns nu'

  VertexSlice(const FormalismResult &result, const std::size_t transfer) : result_(result), transfer_(transfer) {
    const auto &mesh = result.mesh;
    const int omega  = mesh.transfer.at(transfer);
    for (const auto r : all_channels) {
      const auto index           = static_cast<std::size_t>(r);
      transfer_positions_[index] = positions(result.transfer[index], omega, [r](const LegFrequencies &legs) { return transfer_frequency(r, legs); });
      if (result.rank >= 3)
        nu_prime_positions_[index] =
           positions(result.nu_prime[index], omega, [r](const LegFrequencies &legs) { return nu_prime_frequency(r, legs); });
    }
  }

  // One spin configuration and one Keldysh component, or the only component {0, 0, 0, 0} in the Matsubara formalism.
  [[nodiscard]] Table operator()(const std::size_t configuration, const LegIndices &k) const {
    Table sum = constant(configuration, k);
    add_k1(configuration, k, [&sum](const ::Eigen::Index i, const Complex value) { sum(i) += value; });
    if (!result_.keldysh) {
      for_each_class(configuration, [&sum](const ::Eigen::Index i, const ClassTable &table, const ::Eigen::Index position, const K2Correlator *) {
        sum(i) += table.value(position);
      });
      return sum;
    }
    for_each_class(configuration, [&sum, &k](const ::Eigen::Index i, const ClassTable &table, const ::Eigen::Index position, const K2Correlator *k2) {
      if (k2 != nullptr)
        sum(i) += contact_factor * table.components[k2_component(*k2, k)](position);
      else
        sum(i) += table.components[core_component(k)](position);
    });
    return sum;
  }

  // Sum of the absolute values of all contributions divided by the absolute value of the vertex. Contributions are the bare vertex, K_1^r and, for
  // the other classes, each product of a PSF, evaluated at the frequencies, and the factors of its amputation. In the Keldysh formalism the
  // absolute value is the norm of the vector of the 16 components, and the sums over the retarded kernels are included in a contribution.
  [[nodiscard]] ::Eigen::MatrixXd condition(const std::size_t configuration) const {
    ::Eigen::MatrixXd vertex    = ::Eigen::MatrixXd::Zero(transfer_positions_[0].rows(), transfer_positions_[0].cols());
    ::Eigen::MatrixXd magnitude = vertex, bare = vertex;
    for (const auto &k : vertex_components(result_.keldysh)) {
      vertex += (*this)(configuration, k).cwiseAbs2();
      bare += constant(configuration, k).cwiseAbs2();
    }
    vertex    = vertex.cwiseSqrt();
    magnitude = bare.cwiseSqrt();
    for (const auto r : all_channels) {
      const auto it = result_.vertex_k1.find({r, configuration});
      if (it == result_.vertex_k1.end()) continue;
      const auto &table = transfer_positions_[static_cast<std::size_t>(r)];
      // Each element of a block occurs in 4 components, with the factor 1/2, so that the norm is that of the block.
      for (::Eigen::Index i = 0; i < table.size(); i++) magnitude(i) += it->second[static_cast<std::size_t>(table(i))].norm();
    }
    // Similarly for K_2: twice, with the factor 1/sqrt(2)
    for_each_class(configuration, [&magnitude](const ::Eigen::Index i, const ClassTable &table, const ::Eigen::Index position, const K2Correlator *) {
      magnitude(i) += table.magnitude(position);
    });
    for (::Eigen::Index i = 0; i < magnitude.size(); i++) magnitude(i) = amplification(magnitude(i), vertex(i));
    return magnitude;
  }

  private:
  // For each nu and nu', the position of a function of the leg frequencies in a list of its values.
  template <typename F> [[nodiscard]] ::Eigen::MatrixXi positions(const std::vector<int> &values, const int omega, F &&function) const {
    const auto &mesh   = result_.mesh;
    const int smallest = values.front();
    std::vector<int> position(static_cast<std::size_t>(values.back() - smallest) + 1, -1);
    for (std::size_t i = 0; i < values.size(); i++) position[static_cast<std::size_t>(values[i] - smallest)] = static_cast<int>(i);
    ::Eigen::MatrixXi table(static_cast<::Eigen::Index>(mesh.fermionic.size()), static_cast<::Eigen::Index>(mesh.fermionic_prime.size()));
    for (::Eigen::Index j = 0; j < table.cols(); j++)
      for (::Eigen::Index i = 0; i < table.rows(); i++) {
        const auto legs =
           leg_frequencies(mesh.channel, mesh.fermionic[static_cast<std::size_t>(i)], mesh.fermionic_prime[static_cast<std::size_t>(j)], omega);
        table(i, j) = position[static_cast<std::size_t>(function(legs) - smallest)];
      }
    return table;
  }

  [[nodiscard]] Table constant(const std::size_t configuration, const LegIndices &k) const {
    if (std::find(result_.components.begin(), result_.components.end(), configuration) == result_.components.end())
      throw std::invalid_argument("This spin component of the vertex has not been calculated.");
    return Table::Constant(transfer_positions_[0].rows(), transfer_positions_[0].cols(),
                           bare_vertex_component(spin_configurations.at(configuration), result_.U, result_.keldysh, k));
  }

  template <typename F> void add_k1(const std::size_t configuration, const LegIndices &k, F &&add) const {
    for (const auto r : all_channels) {
      const auto it = result_.vertex_k1.find({r, configuration});
      if (it == result_.vertex_k1.end()) continue; // vanishes for these spins
      std::vector<Complex> values;
      for (const auto &block : it->second) values.push_back(k1_component(block, r, k));
      const auto &table = transfer_positions_[static_cast<std::size_t>(r)];
      for (::Eigen::Index i = 0; i < table.size(); i++) add(i, values[static_cast<std::size_t>(table(i))]);
    }
  }

  // Calls f(point, table, position in the table, legs) for K_2, K_2' and the core. The last argument is a null pointer for the core.
  template <typename F> void for_each_class(const std::size_t configuration, F &&f) const {
    for (const auto r : all_channels) {
      const auto it = result_.k2.find({r, configuration});
      if (it == result_.k2.end()) continue;
      const auto &columns = transfer_positions_[static_cast<std::size_t>(r)], &rows = nu_prime_positions_[static_cast<std::size_t>(r)];
      const auto &[k2, k2_prime] = it->second;
      const auto legs = k2_correlator(r, false), legs_prime = k2_correlator(r, true);
      for (::Eigen::Index i = 0; i < columns.size(); i++) {
        f(i, k2, i % columns.rows() + k2.magnitude.rows() * columns(i), &legs);
        f(i, k2_prime, rows(i) + k2_prime.magnitude.rows() * columns(i), &legs_prime);
      }
    }
    if (result_.core.empty()) return;
    const auto &core = result_.core[transfer_].at(configuration);
    for (::Eigen::Index i = 0; i < core.magnitude.size(); i++) f(i, core, i, nullptr);
  }

  const FormalismResult &result_;
  std::size_t transfer_;
  std::array<::Eigen::MatrixXi, 3> transfer_positions_, nu_prime_positions_; // [channel] -> positions in result.transfer and result.nu_prime
};

struct Diagnostics {
  double sum_rule_residual = 0.0;         // see sum_rule_residual()
  double detailed_balance_residual = 0.0; // the largest over the correlators and z
  double clamped_weight = 0.0;            // largest weight outside the grid relative to the sum of absolute weights of its PSF
  double negative_static_weight = 0.0;    // see below; positive if a connected zero-energy weight is negative
};

struct Options {
  Merge merge = Merge::averaged;
  std::size_t jobs = 1;
  double sum_rule_tolerance = 1e-6;
  Components components = all_components; // spin components of the vertex
};

// Connected spectra of all correlators, one per z, or their average.
class Spectra {
 public:
  Spectra(const PsfSet &set, const Options &options) : T_(set.header.T), U_(set.header.U), options_(options) {
    require_psfs(set, required_psfs(smallest_rank, options.components));
    for (const auto &twist : set.twists) {
      const double residual = Mpvertex::sum_rule_residual(twist, U_);
      if (!(residual <= options.sum_rule_tolerance))
        throw std::runtime_error(fmt::format("The PSFs for z={} violate the equal-time anticommutators of d and q by {:.3g} (tolerance {:.3g}).",
                                             twist.z, residual, options.sum_rule_tolerance));
      diagnostics_.sum_rule_residual = std::max(diagnostics_.sum_rule_residual, residual);
      for (const auto &item : twist.entries)
        diagnostics_.clamped_weight = std::max(diagnostics_.clamped_weight, detail::clamped_fraction(item.second));
      for (const auto &item : twist.large_entries) diagnostics_.clamped_weight = std::max(diagnostics_.clamped_weight, item.second.clamped_fraction);
    }
    for (std::size_t s = 0; s < both_spins.size(); s++) {
      const auto c = self_energy_correlators(both_spins[s]);
      for (const auto &correlator : {c.G, c.F_L, c.F_R, c.I}) fermionic_.push_back(per_twist(set, correlator));
      std::vector<Complex> values;
      for (const auto &twist : set.twists) values.push_back(twist.expectation_value(c.hartree));
      if (options.merge == Merge::averaged) {
        Complex sum = 0.0;
        for (const auto &value : values) sum += value;
        values = {sum / static_cast<double>(values.size())};
      }
      hartree_[s] = values;
    }
    for (const auto channel : all_channels)
      for (const auto c : options.components)
        if (const auto correlator = k1_operators(channel, spin_configurations[c]); !correlator.empty())
          bosonic_.emplace_back(std::pair{channel, c}, average(per_twist(set, correlator, false)));
  }

  [[nodiscard]] double T() const { return T_; }
  [[nodiscard]] double U() const { return U_; }
  [[nodiscard]] const Options &options() const { return options_; }
  [[nodiscard]] const Diagnostics &diagnostics() const { return diagnostics_; }
  [[nodiscard]] std::size_t estimates() const { return hartree_[0].size(); } // number of self-energies to average
  [[nodiscard]] Complex hartree(const std::size_t spin, const std::size_t estimate) const { return hartree_[spin][estimate]; }
  // Correlators G, F_L, F_R, I (kind = 0..3)
  [[nodiscard]] const TwoPointSpectrum &fermionic(const std::size_t spin, const std::size_t kind, const std::size_t estimate) const {
    return fermionic_[4 * spin + kind][estimate];
  }
  // Correlators of the contacts, without the sign of K_1. They enter linearly, so the averages over z are sufficient.
  [[nodiscard]] const auto &bosonic() const { return bosonic_; }

 private:
  std::vector<TwoPointSpectrum> per_twist(const PsfSet &set, const Correlator &correlator, const bool merge = true) {
    std::vector<TwoPointSpectrum> spectra;
    for (const auto &twist : set.twists) {
      spectra.push_back(two_point_spectrum(twist, correlator));
      diagnostics_.detailed_balance_residual = std::max(diagnostics_.detailed_balance_residual, detailed_balance_residual(spectra.back(), T_));
      check_static_weight(twist, correlator, spectra.back());
    }
    if (merge && options_.merge == Merge::averaged) return {average(spectra)};
    return spectra;
  }

  // <O O> - <O>^2 restricted to transitions without change of energy is a variance for a hermitian O. A negative value shows that the
  // disconnected part is not concentrated at zero energy, as in PSFs from a density matrix that is not diagonal.
  void check_static_weight(const Twist &twist, const Correlator &correlator, const TwoPointSpectrum &spectrum) {
    if (correlator[0].name != correlator[1].name || !has_expectation_value(correlator[0].name)) return;
    const double disconnected = std::norm(twist.expectation_value(correlator[0].name));
    for (const auto &w : spectrum.weights)
      if (w.energy == 0.0 && disconnected > 0.0)
        diagnostics_.negative_static_weight = std::max(diagnostics_.negative_static_weight, -w.first.real() / disconnected);
  }

  double T_, U_;
  Options options_;
  Diagnostics diagnostics_;
  std::vector<std::vector<TwoPointSpectrum>> fermionic_; // [4 spin + kind][estimate]
  std::array<std::vector<Complex>, 2> hartree_;          // [spin][estimate]
  std::vector<std::pair<std::pair<Channel, std::size_t>, TwoPointSpectrum>> bosonic_;
};

// Evaluates several spectra of the same statistics at the given frequencies: [spectrum][frequency].
using Evaluator = std::function<std::vector<std::vector<Sample>>(const SpectrumList &, const std::vector<double> &)>;

[[nodiscard]] inline Evaluator matsubara_evaluator(const Spectra &spectra) {
  return [T = spectra.T(), jobs = spectra.options().jobs](const SpectrumList &input, const std::vector<double> &omega) {
    return matsubara_values(input, omega, T, jobs);
  };
}

[[nodiscard]] inline Evaluator keldysh_evaluator(const Spectra &spectra, const Broadening &broadening) {
  return [broadening, jobs = spectra.options().jobs](const SpectrumList &input, const std::vector<double> &omega) {
    return keldysh_values(input, omega, broadening, jobs);
  };
}

// An empty mesh.fermionic or mesh.transfer omits the vertex.
[[nodiscard]] inline FormalismResult evaluate(const Spectra &spectra, const Evaluator &evaluator, const bool keldysh, std::vector<double> fermionic,
                                              std::vector<double> bosonic, VertexMesh mesh = {}) {
  FormalismResult result;
  result.keldysh   = keldysh;
  result.fermionic = std::move(fermionic);
  result.bosonic   = std::move(bosonic);
  result.mesh      = std::move(mesh);
  result.U         = spectra.U();
  result.components = spectra.options().components;
  const ::Eigen::Index size = keldysh ? 2 : 1;

  const auto estimates = spectra.estimates();
  const auto weight    = 1.0 / static_cast<double>(estimates);
  SpectrumList input;
  for (std::size_t s = 0; s < 2; s++)
    for (std::size_t kind = 0; kind < 4; kind++)
      for (std::size_t e = 0; e < estimates; e++) input.push_back(&spectra.fermionic(s, kind, e));
  const auto samples = evaluator(input, result.fermionic);
  for (std::size_t s = 0; s < 2; s++) {
    auto &spin = result.spins[s];
    const std::vector<Block> zero(result.fermionic.size(), Block::Zero(size, size));
    for (auto *values : {&spin.G, &spin.F_L, &spin.F_R, &spin.I, &spin.symmetric, &spin.left, &spin.right}) *values = zero;
    spin.condition_G.assign(result.fermionic.size(), 0.0);
    spin.condition_symmetric = spin.condition_G;
    for (std::size_t e = 0; e < estimates; e++) {
      const auto at = [&samples, s, e, estimates](const std::size_t kind) -> const auto & { return samples[(4 * s + kind) * estimates + e]; };
      const auto H = spectra.hartree(s, e);
      spin.hartree += weight * H;
      for (std::size_t i = 0; i < result.fermionic.size(); i++) {
        const auto &G = at(0)[i], &F_L = at(1)[i], &F_R = at(2)[i], &I = at(3)[i];
        const auto sigma = estimate_self_energy(G.value, F_L.value, F_R.value, I.value, H);
        spin.G[i] += weight * G.value;
        spin.F_L[i] += weight * F_L.value;
        spin.F_R[i] += weight * F_R.value;
        spin.I[i] += weight * I.value;
        spin.symmetric[i] += weight * sigma.symmetric;
        spin.left[i] += weight * sigma.left;
        spin.right[i] += weight * sigma.right;
        spin.condition_G[i]         = std::max(spin.condition_G[i], G.condition);
        spin.condition_symmetric[i] = std::max(spin.condition_symmetric[i], sigma.condition);
      }
    }
  }

  // K_1 on the bosonic mesh, and at all transfer frequencies that the vertex needs. Both have the argument -omega_r. The channels are
  // evaluated together, because the response to a peak is the same.
  std::vector<int> lattice;
  if (result.has_vertex())
    for (const auto channel : all_channels) {
      auto &transfer = result.transfer[static_cast<std::size_t>(channel)];
      transfer       = transfer_frequencies(channel, result.mesh);
      std::vector<int> all;
      std::set_union(lattice.begin(), lattice.end(), transfer.begin(), transfer.end(), std::back_inserter(all));
      lattice = std::move(all);
    }
  std::vector<double> arguments;
  for (const double omega : result.bosonic) arguments.push_back(0.0 - omega);
  for (const int n : lattice) arguments.push_back(-n * result.mesh.unit);
  input.clear();
  for (const auto &item : spectra.bosonic()) input.push_back(&item.second);
  const auto values = evaluator(input, arguments);
  for (std::size_t b = 0; b < input.size(); b++) {
    const auto key    = spectra.bosonic()[b].first;
    const double sign = k1_correlator(key.first).sign;
    auto &target      = result.k1[key];
    for (std::size_t i = 0; i < result.bosonic.size(); i++) target.push_back(sign * values[b][i].value);
    if (!result.has_vertex()) continue;
    auto &vertex = result.vertex_k1[key];
    for (const int n : result.transfer[static_cast<std::size_t>(key.first)]) {
      const auto position = std::lower_bound(lattice.begin(), lattice.end(), n) - lattice.begin();
      vertex.push_back(sign * values[b][result.bosonic.size() + static_cast<std::size_t>(position)].value);
    }
  }
  return result;
}

// Frequencies of the vertex: nu = (2n+1) pi T, nu' = (2n'+1) pi T and omega = 2 m pi T, given by the integers n, n' and m.
[[nodiscard]] inline VertexMesh matsubara_vertex_mesh(const double T, const std::vector<int> &n, const std::vector<int> &n_prime,
                                                      const std::vector<int> &transfer, const Channel channel = Channel::t) {
  VertexMesh mesh{channel, {}, {}, {}, std::numbers::pi * T};
  for (const int i : n) mesh.fermionic.push_back(2 * i + 1);
  for (const int i : n_prime) mesh.fermionic_prime.push_back(2 * i + 1);
  for (const int m : transfer) mesh.transfer.push_back(2 * m);
  return mesh;
}

// The integers -points...points-1, which give the frequencies symmetric about zero.
[[nodiscard]] inline std::vector<int> symmetric_range(const int points) {
  std::vector<int> n;
  for (int i = -points; i < points; i++) n.push_back(i);
  return n;
}

// Matsubara frequencies omega_n = (2n+1) pi T, n = -points...points-1, and 2 m pi T, m = -points...points.
[[nodiscard]] inline FormalismResult evaluate_matsubara(const Spectra &spectra, const int points, VertexMesh mesh) {
  if (points < 1) throw std::invalid_argument("The number of Matsubara frequencies must be positive.");
  const double unit = std::numbers::pi * spectra.T();
  std::vector<double> fermionic, bosonic;
  for (const int n : symmetric_range(points)) fermionic.push_back((2 * n + 1) * unit);
  for (int m = -points; m <= points; m++) bosonic.push_back(2 * m * unit);
  return evaluate(spectra, matsubara_evaluator(spectra), false, std::move(fermionic), std::move(bosonic), std::move(mesh));
}

// The same with n and n' = -vertex_points...vertex_points-1 for the vertex.
[[nodiscard]] inline FormalismResult evaluate_matsubara(const Spectra &spectra, const int points, const int vertex_points = 0,
                                                        const std::vector<int> &transfer = {0}, const Channel channel = Channel::t) {
  if (vertex_points < 0) throw std::invalid_argument("The number of Matsubara frequencies must be positive.");
  const auto n = symmetric_range(vertex_points);
  return evaluate_matsubara(spectra, points, matsubara_vertex_mesh(spectra.T(), n, n, transfer, channel));
}

// Real frequencies. The vertex has nu and nu' = -vertex_points...vertex_points times 'spacing' and the given multiples of it as transfer.
[[nodiscard]] inline FormalismResult evaluate_keldysh(const Spectra &spectra, const std::vector<double> &omega, const Broadening &broadening,
                                                      const int vertex_points = 0, const double spacing = 0.0, const std::vector<int> &transfer = {0},
                                                      const Channel channel = Channel::t) {
  if (omega.empty()) throw std::invalid_argument("The mesh of real frequencies is empty.");
  VertexMesh mesh{channel, {}, {}, {}, spacing};
  if (vertex_points > 0) {
    if (!(spacing > 0.0)) throw std::invalid_argument("The mesh of the vertex must have a positive spacing.");
    for (int n = -vertex_points; n <= vertex_points; n++) mesh.fermionic.push_back(n);
    mesh.fermionic_prime = mesh.fermionic;
    mesh.transfer        = transfer;
  }
  return evaluate(spectra, keldysh_evaluator(spectra, broadening), true, omega, omega, std::move(mesh));
}

// Largest violation of Sigma^K = tanh(omega/2T) (Sigma^R - Sigma^A) by Sigma_S, relative to the largest |Sigma^R - Sigma^A|. Broadening
// after the thermal factors causes it, so it measures the width of the kernel compared with T.
[[nodiscard]] inline double fluctuation_dissipation_residual(const FormalismResult &result, const double T) {
  double violation = 0.0, scale = 0.0;
  if (!result.keldysh) return 0.0;
  for (const auto &spin : result.spins)
    for (std::size_t i = 0; i < result.fermionic.size(); i++) {
      const auto &sigma     = spin.symmetric[i];
      const auto difference = sigma(0, 1) - sigma(1, 0);
      violation = std::max(violation, std::abs(sigma(0, 0) - std::tanh(result.fermionic[i] / (2.0 * T)) * difference));
      scale     = std::max(scale, std::abs(difference));
    }
  return scale > 0.0 ? violation / scale : 0.0;
}

// Symmetric logarithmic mesh -max ... -min, 0, min ... max.
[[nodiscard]] inline std::vector<double> logarithmic_mesh(const double min, const double max, const int per_decade) {
  if (!(min > 0.0 && max > min && per_decade > 0)) throw std::invalid_argument("The real-frequency mesh needs 0 < min < max.");
  const int intervals = std::max(1, static_cast<int>(std::ceil(std::log10(max / min) * per_decade - 1e-9)));
  std::vector<double> mesh{0.0};
  for (int i = 0; i <= intervals; i++) {
    const double omega = i == intervals ? max : min * std::pow(max / min, static_cast<double>(i) / intervals);
    mesh.push_back(omega);
    mesh.push_back(-omega);
  }
  std::sort(mesh.begin(), mesh.end());
  return mesh;
}

} // namespace NRG::Mpvertex

#endif
