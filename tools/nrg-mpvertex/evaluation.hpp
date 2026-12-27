// evaluation.hpp - evaluates all quantities of the two-point level from a set of PSFs

#ifndef _nrg_mpvertex_evaluation_hpp_
#define _nrg_mpvertex_evaluation_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <map>
#include <numbers>
#include <set>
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
  std::vector<int> fermionic;      // nu and nu' in lattice units
  std::vector<int> transfer;       // omega in lattice units
  double unit = 0.0;               // energy of one lattice unit
};

struct SpinResult {
  Complex hartree = 0.0;
  std::vector<Block> G, F_L, F_R, I, symmetric, left, right; // [frequency]
  std::vector<double> condition_G, condition_symmetric;      // the largest over z for Merge::per_z
};

struct FormalismResult {
  bool keldysh = false;
  std::vector<double> fermionic, bosonic;            // frequencies omega_n (not i omega_n) or real frequencies
  std::array<SpinResult, 2> spins;                   // up, down
  // K_1^r(omega_r) of Eq. (138) for the bosonic frequencies: sign * G[contact, contact](-omega_r), Keldysh indices of the contacts
  std::map<std::pair<Channel, std::size_t>, std::vector<Block>> k1; // [channel, position in spin_configurations][frequency]
  VertexMesh mesh;
  // [position in mesh.transfer][spin configuration][Keldysh component] -> matrix with the rows nu and the columns nu'
  std::vector<std::vector<std::vector<::Eigen::MatrixXcd>>> vertex;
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
};

// Connected spectra of all correlators, one per z, or their average.
class Spectra {
 public:
  Spectra(const PsfSet &set, const Options &options) : T_(set.header.T), U_(set.header.U), options_(options) {
    require_psfs(set, required_psfs());
    for (const auto &twist : set.twists) {
      const double residual = Mpvertex::sum_rule_residual(twist, U_);
      if (!(residual <= options.sum_rule_tolerance))
        throw std::runtime_error(fmt::format("The PSFs for z={} violate the equal-time anticommutators of d and q by {:.3g} (tolerance {:.3g}).",
                                             twist.z, residual, options.sum_rule_tolerance));
      diagnostics_.sum_rule_residual = std::max(diagnostics_.sum_rule_residual, residual);
      for (const auto &[names, entry] : twist.entries) {
        double total = 0.0;
        for (const auto &w : entry.weights) total += std::abs(w);
        for (const auto &w : entry.clamped_weight)
          if (std::abs(w) > 0.0) diagnostics_.clamped_weight = std::max(diagnostics_.clamped_weight, std::abs(w) / total);
      }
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
      for (std::size_t c = 0; c < spin_configurations.size(); c++)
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
using Evaluator = std::function<std::vector<std::vector<Sample>>(const std::vector<TwoPointSpectrum> &, const std::vector<double> &)>;

[[nodiscard]] inline Evaluator matsubara_evaluator(const Spectra &spectra) {
  return [T = spectra.T()](const std::vector<TwoPointSpectrum> &input, const std::vector<double> &omega) {
    std::vector<std::vector<Sample>> result;
    for (const auto &spectrum : input) {
      auto &values = result.emplace_back();
      for (const double w : omega) values.push_back(matsubara_value(spectrum, w, T));
    }
    return result;
  };
}

[[nodiscard]] inline Evaluator keldysh_evaluator(const Spectra &spectra, const Broadening &broadening) {
  return [broadening, jobs = spectra.options().jobs](const std::vector<TwoPointSpectrum> &input, const std::vector<double> &omega) {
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
  const ::Eigen::Index size = keldysh ? 2 : 1;

  const auto estimates = spectra.estimates();
  const auto weight    = 1.0 / static_cast<double>(estimates);
  std::vector<TwoPointSpectrum> input;
  for (std::size_t s = 0; s < 2; s++)
    for (std::size_t kind = 0; kind < 4; kind++)
      for (std::size_t e = 0; e < estimates; e++) input.push_back(spectra.fermionic(s, kind, e));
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

  // K_1 on the bosonic mesh, and at all transfer frequencies that the vertex needs. Both have the argument -omega_r.
  std::set<int> lattice;
  const auto &m = result.mesh;
  for (const int omega : m.transfer)
    for (const int nu : m.fermionic)
      for (const int nu_prime : m.fermionic)
        for (const auto channel : all_channels) lattice.insert(transfer_frequency(channel, leg_frequencies(m.channel, nu, nu_prime, omega)));
  std::vector<double> arguments;
  for (const double omega : result.bosonic) arguments.push_back(0.0 - omega);
  for (const int n : lattice) arguments.push_back(-n * m.unit);
  input.clear();
  for (const auto &item : spectra.bosonic()) input.push_back(item.second);
  const auto values = evaluator(input, arguments);
  std::vector<K1Lattice> k1(spin_configurations.size());
  for (std::size_t b = 0; b < input.size(); b++) {
    const auto [channel, configuration] = spectra.bosonic()[b].first;
    const double sign = k1_correlator(channel).sign;
    auto &target      = result.k1[{channel, configuration}];
    for (std::size_t i = 0; i < result.bosonic.size(); i++) target.push_back(sign * values[b][i].value);
    auto i = result.bosonic.size();
    for (const int n : lattice) k1[configuration].channels[static_cast<std::size_t>(channel)][n] = sign * values[b][i++].value;
  }

  const auto components = vertex_components(keldysh);
  const auto points     = static_cast<::Eigen::Index>(m.fermionic.size());
  if (points == 0) return result;
  for (const int omega : m.transfer) {
    auto &by_configuration = result.vertex.emplace_back();
    for (std::size_t c = 0; c < spin_configurations.size(); c++) {
      auto &by_component = by_configuration.emplace_back();
      for (const auto &k : components) {
        ::Eigen::MatrixXcd values_k(points, points);
        for (::Eigen::Index i = 0; i < points; i++)
          for (::Eigen::Index j = 0; j < points; j++)
            values_k(i, j) = two_point_vertex(
              k1[c], spin_configurations[c], spectra.U(), keldysh,
              leg_frequencies(m.channel, m.fermionic[static_cast<std::size_t>(i)], m.fermionic[static_cast<std::size_t>(j)], omega), k);
        by_component.push_back(std::move(values_k));
      }
    }
  }
  return result;
}

// Matsubara frequencies omega_n = (2n+1) pi T, n = -points...points-1, and 2 m pi T, m = -points...points. The vertex has nu and nu' with
// n = -vertex_points...vertex_points-1 and the transfer frequencies 2 m pi T for the given m.
[[nodiscard]] inline FormalismResult evaluate_matsubara(const Spectra &spectra, const int points, const int vertex_points = 0,
                                                        const std::vector<int> &transfer = {0}, const Channel channel = Channel::t) {
  if (points < 1 || vertex_points < 0) throw std::invalid_argument("The number of Matsubara frequencies must be positive.");
  const double unit = std::numbers::pi * spectra.T();
  std::vector<double> fermionic, bosonic;
  for (int n = -points; n < points; n++) fermionic.push_back((2 * n + 1) * unit);
  for (int m = -points; m <= points; m++) bosonic.push_back(2 * m * unit);
  VertexMesh mesh{channel, {}, {}, unit};
  for (int n = -vertex_points; n < vertex_points; n++) mesh.fermionic.push_back(2 * n + 1);
  for (const int m : transfer) mesh.transfer.push_back(2 * m);
  return evaluate(spectra, matsubara_evaluator(spectra), false, std::move(fermionic), std::move(bosonic), std::move(mesh));
}

// Real frequencies. The vertex has nu and nu' = -vertex_points...vertex_points times 'spacing' and the given multiples of it as transfer.
[[nodiscard]] inline FormalismResult evaluate_keldysh(const Spectra &spectra, const std::vector<double> &omega, const Broadening &broadening,
                                                      const int vertex_points = 0, const double spacing = 0.0, const std::vector<int> &transfer = {0},
                                                      const Channel channel = Channel::t) {
  if (omega.empty()) throw std::invalid_argument("The mesh of real frequencies is empty.");
  VertexMesh mesh{channel, {}, {}, spacing};
  if (vertex_points > 0) {
    if (!(spacing > 0.0)) throw std::invalid_argument("The mesh of the vertex must have a positive spacing.");
    for (int n = -vertex_points; n <= vertex_points; n++) mesh.fermionic.push_back(n);
    mesh.transfer = transfer;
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
