// Broadening and Keldysh components of nrg-mpvertex.

#include <gtest/gtest.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <vector>

#include <broadening.hpp>

#include "../../../tools/nrg-mpvertex/estimators.hpp"
#include "../../../tools/nrg-mpvertex/evaluation.hpp"

namespace {
using namespace NRG::Mpvertex;
constexpr double pi = std::numbers::pi;

double fermi_kernel(const double x, const double gamma) { return 0.5 / (gamma * (1.0 + std::cosh(x / gamma))); }

TEST(Kernel, Trigamma) {
  EXPECT_NEAR(trigamma(1.0).real(), pi * pi / 6, 1e-14);
  EXPECT_NEAR(trigamma(0.5).real(), pi * pi / 2, 1e-14);
  for (const double y : {0.01, 0.3, 1.0, 2.0, 3.7}) { // reflection formula
    const auto value = trigamma({0.5, y});
    EXPECT_NEAR(value.real(), pi * pi / (2.0 * std::pow(std::cosh(pi * y), 2)), 1e-14);
    EXPECT_LT(std::abs(trigamma({1.5, y}) - (value - 1.0 / std::pow(Complex(0.5, y), 2))), 1e-14);
  }
}

TEST(Kernel, FermiResolvent) {
  const double gamma = 0.7;
  for (const double u : {-3.0, -0.2, 0.0, 0.5, 2.0, 9.0}) {
    // Principal value: integral of (delta(u - s) - delta(u + s))/s over s > 0
    double real = 0.0;
    const double step = 1e-3;
    for (double s = 0.5 * step; s < 60.0; s += step) real += step * (fermi_kernel(u - s, gamma) - fermi_kernel(u + s, gamma)) / s;
    const auto value = fermi_resolvent(u, gamma);
    EXPECT_NEAR(value.real(), real, 1e-6);
    EXPECT_NEAR(value.imag(), -pi * fermi_kernel(u, gamma), 1e-14);
  }
}

// Eq. (E4). The symmetric log-Gaussian is the kernel of the solver.
double log_gaussian(const double output, const double peak, const double sigma, const int zeta) {
  if (zeta == -1) return NRG::Broadening::log_gaussian(output, peak, sigma);
  if (!(output * peak > 0.0)) return 0.0;
  return std::exp(-std::pow(std::log(std::abs(peak / output)) / sigma, 2) - sigma * sigma / 4) / (std::sqrt(pi) * sigma * std::abs(peak));
}

TEST(Kernel, ConvolutionOfLogGaussianAndFermi) {
  for (const int zeta : {-1, 1})
    for (const double gamma : {0.3, 0.02})
      for (const double peak : {0.5, -0.04})
        for (const double omega : {-0.7, -0.05, 0.0, 0.03, 0.4, 0.55, 3.0}) {
          Complex expected = 0.0;
          double norm      = 0.0;
          const double step = 1e-4; // in ln|e|
          for (double x = -3.5; x < 3.5; x += step) {
            const double e = peak * std::exp(x), w = step * std::abs(e) * log_gaussian(e, peak, 0.3, zeta);
            expected += w * fermi_resolvent(omega - e, gamma);
            norm += w;
          }
          EXPECT_NEAR(norm, 1.0, 1e-10);
          const auto value = BroadenedResolvent(zeta, {Broadening::Kernel::log_gaussian, 0.3, gamma})(omega, peak);
          EXPECT_LT(std::abs(value - expected), 1e-9 * std::abs(expected) + 1e-10) << zeta << ' ' << gamma << ' ' << peak << ' ' << omega;
        }
}

// gamma much smaller than the energy: the log-Gaussian alone, on the scale of the peak as well as at tiny energies.
TEST(Kernel, WidelySeparatedScales) {
  const double gamma = 1e-9;
  for (const double peak : {1.0, 1e-3})
    for (const double ratio : {0.5, 0.9, 1.0, 1.3, 2.0}) {
      const auto value = BroadenedResolvent(-1, {Broadening::Kernel::log_gaussian, 0.3, gamma})(ratio * peak, peak);
      EXPECT_NEAR(-value.imag() / pi / log_gaussian(ratio * peak, peak, 0.3, -1), 1.0, 1e-7);
    }
  // An energy much smaller than gamma is equivalent to zero.
  const BroadenedResolvent resolvent(1, {Broadening::Kernel::log_gaussian, 0.3, 0.1});
  EXPECT_LT(std::abs(resolvent(0.2, 1e-15) - resolvent(0.2, 0.0)), 1e-11);
}

// The sum over equidistant nodes and the integral with refined panels agree wherever the sum is used.
TEST(Kernel, EquidistantNodes) {
  double largest = 0.0;
  for (const int zeta : {-1, 1})
    for (const double sigma : {0.02, 0.1, 0.3, 0.7, 1.5})
      for (const double gamma : {1e-7, 1e-3, 0.3}) {
        const BroadenedResolvent resolvent(zeta, {Broadening::Kernel::log_gaussian, sigma, gamma});
        for (double logarithm = -8.0; logarithm < 1.0; logarithm += 0.037)
          for (const double energy : {1.0, -1.0, 3e-4})
            for (const double sign : {-1.0, 1.0}) {
              const double omega = sign * std::pow(10.0, logarithm);
              const auto expected = resolvent.refined(omega, energy);
              largest             = std::max(largest, std::abs(resolvent(omega, energy) - expected) / std::abs(expected));
            }
      }
  EXPECT_LT(largest, 1e-12);
  RecordProperty("relative_difference", fmt::format("{:.2g}", largest));
}

TEST(Kernel, MirrorRelation) {
  for (const auto kernel : {Broadening::Kernel::log_gaussian, Broadening::Kernel::lorentzian})
    for (const int zeta : {-1, 1}) {
      const BroadenedResolvent resolvent(zeta, {kernel, 0.3, 0.01});
      for (const double omega : {0.0, 1e-3, 0.2, 0.9})
        for (const double energy : {-0.7, -0.2, 0.0, 3e-3, 0.25}) EXPECT_EQ(resolvent(-omega, -energy), -std::conj(resolvent(omega, energy)));
    }
}

// Frequencies and energies of which only some have an opposite one, in an arbitrary order, and a repeated frequency.
TEST(Keldysh, MirrorWithoutSymmetricMesh) {
  const std::vector<double> omega{0.3, -0.1, 0.0, 0.1, -0.3, 0.25, 0.1, -0.7};
  const std::vector<double> energies{-0.6, -0.2, 0.0, 0.05, 0.2, 0.4};
  for (const auto kernel : {Broadening::Kernel::log_gaussian, Broadening::Kernel::lorentzian})
    for (const int zeta : {-1, 1}) {
      const Broadening broadening{kernel, 0.3, 0.02};
      const BroadenedResolvent resolvent(zeta, broadening);
      TwoPointSpectrum first{zeta, {}}, second{zeta, {}};
      for (std::size_t k = 0; k < energies.size(); k++)
        (k % 3 == 1 ? first : second).weights.push_back({energies[k], {0.1 + 0.2 * static_cast<double>(k), 0.3}, {-0.4, 0.07 * static_cast<double>(k)}});
      const auto values = keldysh_values({&first, &second}, omega, broadening, 3);
      for (std::size_t s = 0; s < 2; s++)
        for (std::size_t i = 0; i < omega.size(); i++) {
          Complex retarded = 0.0, keldysh = 0.0;
          for (const auto &w : (s == 0 ? first : second).weights) {
            retarded += (w.first - static_cast<double>(zeta) * w.second) * resolvent(omega[i], w.energy);
            keldysh += (w.first + static_cast<double>(zeta) * w.second) * Complex(0.0, 2.0 * resolvent(omega[i], w.energy).imag());
          }
          EXPECT_LT(std::abs(values[s][i].value(1, 0) - retarded), 1e-14 * std::abs(retarded));
          EXPECT_LT(std::abs(values[s][i].value(1, 1) - keldysh), 1e-14 * std::abs(keldysh) + 1e-15);
        }
    }
}

// Keldysh components against the kernel of Lee, Kugler and von Delft, PRX 11, 041007, Eqs. (9) and (10), for l = 2.
TEST(Keldysh, KernelOfPartialSpectralFunctions) {
  const double gamma = 0.13;
  for (const int zeta : {-1, 1}) {
    const TwoPointSpectrum spectrum{zeta, {{-0.4, {0.1, 0.2}, {0.5, 0.1}}, {0.0, 0.3, {0.3, -0.4}}, {0.9, {0.7, -0.1}, 0.05}}};
    const std::vector<double> frequencies{-0.8, 0.0, 0.35};
    const auto values = keldysh_values({&spectrum}, frequencies, {Broadening::Kernel::lorentzian, 0.0, gamma});
    for (std::size_t i = 0; i < frequencies.size(); i++)
      for (const int k1 : {1, 2})
        for (const int k2 : {1, 2}) {
          const auto kernel = [gamma](const int first, const int second, const double omega, const double energy) {
            const Complex xi_1(-omega + energy, gamma), xi_2(omega - energy, gamma); // omega_2 = -omega_1
            const auto sign = [](const int k) { return k % 2 == 0 ? 1.0 : -1.0; };
            return 0.5 * (1.0 + sign(first)) / xi_2 + sign(first) * 0.5 * (1.0 + sign(second)) / xi_1;
          };
          Complex expected = 0.0;
          for (const auto &w : spectrum.weights) {
            expected += w.first * kernel(k1, k2, frequencies[i], w.energy);
            expected += static_cast<double>(zeta) * w.second * kernel(k2, k1, -frequencies[i], -w.energy);
          }
          EXPECT_LT(std::abs(values[0][i].value(k1 - 1, k2 - 1) - expected), 1e-14) << zeta << ' ' << k1 << k2;
        }
  }
}

// A quadratic model with a known self-energy: the "interaction" couples d to a hidden level with its own bath, and shifts d by H. Then
// q = [d, H_int] = H d + lambda h, and Sigma(z) = H + lambda^2/(z - e_h - Delta_h(z)). With two dense baths the discrete spectrum
// represents a continuum, so this tests the whole path from discrete weights to Keldysh self-energies with broadening.
TEST(Keldysh, SelfEnergyOfAContinuum) {
  const double T = 0.01, H = 0.07, lambda = 0.15, level = -0.05, hidden_level = 0.08, width_d = 0.05, width_h = 0.06;
  // Logarithmic intervals for both baths, hybridization functions constant for |omega| < 1.
  std::vector<std::pair<double, double>> intervals; // representative energy, length
  const double smallest = 1e-4;
  const int count = 150;
  for (const int sign : {-1, 1}) {
    double upper = 1.0;
    for (int i = 0; i < count; i++) {
      const double lower = std::pow(smallest, static_cast<double>(i + 1) / count);
      intervals.emplace_back(sign * 0.5 * (upper + lower), upper - lower);
      upper = lower;
    }
    intervals.emplace_back(sign * 0.5 * upper, upper);
  }
  const auto n = static_cast<Eigen::Index>(intervals.size());
  Eigen::MatrixXd h = Eigen::MatrixXd::Zero(2 + 2 * n, 2 + 2 * n);
  h(0, 0) = level + H;
  h(1, 1) = hidden_level;
  h(0, 1) = h(1, 0) = lambda;
  for (Eigen::Index i = 0; i < n; i++) {
    const auto [energy, length] = intervals[static_cast<std::size_t>(i)];
    h(2 + i, 2 + i) = h(2 + n + i, 2 + n + i) = energy;
    h(0, 2 + i) = h(2 + i, 0) = std::sqrt(width_d * length / pi);
    h(1, 2 + n + i) = h(2 + n + i, 1) = std::sqrt(width_h * length / pi);
  }
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(h);
  std::vector<TwoPointSpectrum> spectra(4, TwoPointSpectrum{-1, {}}); // G, F_L, F_R, I
  for (Eigen::Index k = 0; k < h.rows(); k++) {
    const double e = solver.eigenvalues()(k), d = solver.eigenvectors()(0, k), q = H * d + lambda * solver.eigenvectors()(1, k);
    const double f = 0.5 * (1.0 - std::tanh(e / (2.0 * T)));
    const std::array<double, 4> weights{d * d, q * d, d * q, q * q};
    for (std::size_t s = 0; s < 4; s++) spectra[s].weights.push_back({e, weights[s] * (1.0 - f), weights[s] * f});
  }
  const std::vector<double> omega{-0.3, -0.1, -0.03, -0.01, 0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3};
  double scale = 0.0, error = 0.0, dissipation_error = 0.0, lorentzian_error = 0.0;
  for (const auto kernel : {Broadening::Kernel::log_gaussian, Broadening::Kernel::lorentzian}) {
    const auto values = keldysh_values(list_of(spectra), omega, {kernel, 0.06, 0.3 * T});
    for (std::size_t i = 0; i < omega.size(); i++) {
      const auto sigma = estimate_self_energy(values[0][i].value, values[1][i].value, values[2][i].value, values[3][i].value, H).symmetric;
      const Complex z(omega[i], 1e-12);
      const auto delta    = width_h / pi * (std::log(z + 1.0) - std::log(z - 1.0));
      const auto expected = H + lambda * lambda / (z - hidden_level - delta);
      scale               = std::max(scale, std::abs(expected - H));
      if (kernel == Broadening::Kernel::lorentzian) {
        lorentzian_error = std::max(lorentzian_error, std::abs(sigma(0, 1) - expected));
        continue;
      }
      error = std::max(error, std::abs(sigma(0, 1) - expected));
      const auto keldysh = std::tanh(omega[i] / (2.0 * T)) * 2.0 * Complex(0.0, expected.imag());
      dissipation_error  = std::max(dissipation_error, std::abs(sigma(0, 0) - keldysh));
    }
  }
  EXPECT_LT(error, 0.02 * scale) << error / scale;
  EXPECT_LT(dissipation_error, 0.05 * scale) << dissipation_error / scale;
  EXPECT_GT(lorentzian_error, error); // the reason for the default
  RecordProperty("relative_error", std::to_string(error / scale));
  RecordProperty("relative_error_keldysh", std::to_string(dissipation_error / scale));
  RecordProperty("relative_error_lorentzian", std::to_string(lorentzian_error / scale));
}

TEST(Keldysh, LogarithmicMesh) {
  const auto mesh = logarithmic_mesh(1e-3, 2.0, 7);
  EXPECT_EQ(mesh.size() % 2, 1u);
  EXPECT_EQ(mesh.back(), 2.0);
  EXPECT_EQ(mesh[mesh.size() / 2], 0.0);
  EXPECT_NEAR(mesh[mesh.size() / 2 + 1], 1e-3, 1e-15);
  for (std::size_t i = 0; i < mesh.size(); i++) EXPECT_EQ(mesh[i], -mesh[mesh.size() - 1 - i]);
}

} // namespace
