// two_point.hpp - two-point correlators from partial spectral functions, in the Matsubara and Keldysh formalisms
//
// For G[O_1, O_2] with zeta = -1 if both operators are fermionic and +1 otherwise, define at each energy
//   first(e)  = S[O_1, O_2](e),   second(e) = S[O_2, O_1](-e).
// Exact PSFs obey detailed balance, first(e) = exp(e/T) second(e). The correlator at the frequency omega of O_1 is
//   G(z) = sum_e (first - zeta second)/(z - e),
// which is the Matsubara correlator for z = i omega, except for the zero bosonic frequency, see static_value(). In the Keldysh basis
//   G^21 = G^R = G(omega + i0),  G^12 = G^A = G(omega - i0),  G^11 = 0,
//   G^22 = G^K = -2 pi i sum_e (first + zeta second) delta(omega - e).
// Conventions of Lee, Kugler and von Delft, PRX 11, 041007 (2021), Eqs. (5), (7)-(10); prefactor (-i)^(l-1) or (-1)^(l-1).

#ifndef _nrg_mpvertex_two_point_hpp_
#define _nrg_mpvertex_two_point_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include <boost/math/quadrature/gauss.hpp>
#include <Eigen/Dense>

#include "../common/parallel.hpp"
#include "psf_set.hpp"

namespace NRG::Mpvertex {

struct SpectralWeight {
  double energy;
  Complex first, second;
};

struct TwoPointSpectrum {
  int zeta = -1;
  std::vector<SpectralWeight> weights; // increasing energies, without repetitions
};

// Sorts the weights and adds those with equal energies, in the order in which they are given.
[[nodiscard]] inline std::vector<SpectralWeight> combined(std::vector<SpectralWeight> weights) {
  std::stable_sort(weights.begin(), weights.end(), [](const auto &a, const auto &b) { return a.energy < b.energy; });
  std::size_t size = 0;
  for (std::size_t k = 0; k < weights.size(); k++) {
    if (size > 0 && weights[size - 1].energy == weights[k].energy) {
      weights[size - 1].first += weights[k].first;
      weights[size - 1].second += weights[k].second;
    } else {
      weights[size++] = weights[k];
    }
  }
  weights.resize(size);
  weights.shrink_to_fit();
  return weights;
}

// Connected spectrum of G[O_1, O_2] for one twist. Unless the PSF is marked as connected, <O_1><O_2> is subtracted at zero energy.
[[nodiscard]] inline TwoPointSpectrum two_point_spectrum(const Twist &twist, const Correlator &correlator) {
  if (correlator.size() != 2) throw std::invalid_argument("A two-point spectrum has two operators.");
  const auto both = orderings(correlator);
  Complex product = 0.0;
  const auto &first = twist.at(both[0].operators), &second = twist.at(both[1].operators);
  const bool neutral = has_expectation_value(correlator[0].name) && has_expectation_value(correlator[1].name);
  if (neutral && !(first.connected && second.connected))
    product = twist.expectation_value(correlator[0].name) * twist.expectation_value(correlator[1].name);
  std::vector<SpectralWeight> weights;
  weights.reserve(first.peaks() + second.peaks() + 1);
  for (std::size_t k = 0; k < first.peaks(); k++) weights.push_back({first.energies[k], first.weights[k], 0.0});
  for (std::size_t k = 0; k < second.peaks(); k++) weights.push_back({-second.energies[k], 0.0, second.weights[k]});
  if (neutral && !(first.connected && second.connected)) weights.push_back({0.0, first.connected ? 0.0 : -product, second.connected ? 0.0 : -product});
  return {both[1].sign, combined(std::move(weights))};
}

// Average with equal weights.
[[nodiscard]] inline TwoPointSpectrum average(const std::vector<TwoPointSpectrum> &spectra) {
  if (spectra.empty()) throw std::invalid_argument("No spectra to average.");
  std::vector<SpectralWeight> weights;
  const auto count = static_cast<double>(spectra.size());
  for (const auto &spectrum : spectra) {
    if (spectrum.zeta != spectra.front().zeta) throw std::invalid_argument("Spectra with different statistics.");
    for (const auto &w : spectrum.weights) weights.push_back({w.energy, w.first / count, w.second / count});
  }
  return {spectra.front().zeta, combined(std::move(weights))};
}

// Violation of detailed balance relative to the total weight. For binned PSFs it includes the displacement of the peaks.
[[nodiscard]] inline double detailed_balance_residual(const TwoPointSpectrum &spectrum, const double T) {
  double violation = 0.0, total = 0.0;
  for (const auto &w : spectrum.weights) {
    const double p = 0.5 * (1.0 + std::tanh(w.energy / (2.0 * T))); // first/(first + second)
    violation += std::abs(w.first * (1.0 - p) - w.second * p);
    total += std::abs(w.first) + std::abs(w.second);
  }
  return total > 0.0 ? violation / total : 0.0;
}

// Value of a correlator: 1x1 in the Matsubara formalism, 2x2 with the Keldysh indices k = 1, 2 in the Keldysh formalism.
using Block = ::Eigen::Matrix<Complex, ::Eigen::Dynamic, ::Eigen::Dynamic, ::Eigen::ColMajor, 2, 2>;

// 'condition' is the sum of the absolute values of all terms divided by the absolute value of the (retarded) correlator: the
// factor by which relative errors of the spectral weights are amplified. It diverges at a zero of the correlator.
struct Sample {
  Block value;
  double condition;
};

[[nodiscard]] inline double amplification(const double sum_of_terms, const double result) {
  if (sum_of_terms == 0.0) return 1.0;
  return sum_of_terms / result; // infinite at a zero
}

// G(z) for one complex frequency.
[[nodiscard]] inline Sample evaluate_at(const TwoPointSpectrum &spectrum, const Complex z) {
  Complex sum      = 0.0;
  double magnitude = 0.0;
  for (const auto &w : spectrum.weights) {
    const auto term = (w.first - static_cast<double>(spectrum.zeta) * w.second) / (z - w.energy);
    sum += term;
    magnitude += std::abs(term);
  }
  return {Block::Constant(1, 1, sum), amplification(magnitude, std::abs(sum))};
}

// Bosonic correlator at zero Matsubara frequency. By detailed balance
//   -(first - second)/e = -(first + second) tanh(e/2T)/e,
// and the right-hand side has the limit -(first + second)/(2T) at e = 0, the anomalous term of Eq. (8). It is used for |e| <= T: it needs
// no tolerance to decide which energies are zero, and it is correct also for the weight of small energies that a binned file has moved
// to the first grid points. For larger energies the left-hand side does not rely on detailed balance.
[[nodiscard]] inline Sample static_value(const TwoPointSpectrum &spectrum, const double T) {
  if (spectrum.zeta != 1) throw std::invalid_argument("Fermionic correlators have no value at zero Matsubara frequency.");
  Complex sum      = 0.0;
  double magnitude = 0.0;
  for (const auto &w : spectrum.weights) {
    const double x = w.energy / (2.0 * T);
    const auto term =
      std::abs(w.energy) <= T ? -(w.first + w.second) / (2.0 * T) * (std::abs(x) < 1e-8 ? 1.0 : std::tanh(x) / x) : -(w.first - w.second) / w.energy;
    sum += term;
    magnitude += std::abs(term);
  }
  return {Block::Constant(1, 1, sum), amplification(magnitude, std::abs(sum))};
}

// Several spectra, which stay where they are.
using SpectrumList = std::vector<const TwoPointSpectrum *>;

[[nodiscard]] inline SpectrumList list_of(const std::vector<TwoPointSpectrum> &spectra) {
  SpectrumList list;
  for (const auto &spectrum : spectra) list.push_back(&spectrum);
  return list;
}

// Values at the Matsubara frequencies omega (without the factor i): result[spectrum][frequency]. The frequencies are divided into blocks, and
// the loops over the frequencies of a block are vectorized. The sum over the energies has the same order for each frequency, so the
// result does not depend on the number of threads.
[[nodiscard]] inline std::vector<std::vector<Sample>> matsubara_values(const SpectrumList &spectra, const std::vector<double> &omega, const double T,
                                                                       const std::size_t jobs = 1) {
  constexpr std::size_t block = 16;
  constexpr double smallest_task = 1e5; // terms per thread that are worth its start
  std::vector<std::vector<Sample>> result;
  for (const auto *spectrum : spectra) {
    struct Term {
      double energy, re, im, magnitude; // weight (first - zeta second) of the resolvent, and its absolute value
    };
    std::vector<Term> terms;
    terms.reserve(spectrum->weights.size());
    for (const auto &w : spectrum->weights) {
      const auto c = w.first - static_cast<double>(spectrum->zeta) * w.second;
      terms.push_back({w.energy, c.real(), c.imag(), std::abs(c)});
    }
    auto &values = result.emplace_back(omega.size());
    const auto evaluate_block = [&](const std::size_t b) {
      const auto begin = b * block, count = std::min(block, omega.size() - begin);
      std::array<double, block> x{}, re{}, im{}, magnitude{};
      std::copy_n(omega.begin() + static_cast<std::ptrdiff_t>(begin), count, x.begin());
      for (const auto &term : terms) // c/(i x - e) = -c (e + i x)/(e^2 + x^2)
        for (std::size_t f = 0; f < block; f++) {
          const double norm = 1.0 / (term.energy * term.energy + x[f] * x[f]);
          re[f] += (term.im * x[f] - term.re * term.energy) * norm;
          im[f] -= (term.re * x[f] + term.im * term.energy) * norm;
          magnitude[f] += term.magnitude * std::sqrt(norm);
        }
      for (std::size_t f = 0; f < count; f++) {
        const Complex sum(re[f], im[f]);
        values[begin + f] = x[f] == 0.0 ? static_value(*spectrum, T) : Sample{Block::Constant(1, 1, sum), amplification(magnitude[f], std::abs(sum))};
      }
    };
    const auto useful = static_cast<std::size_t>(static_cast<double>(terms.size()) * static_cast<double>(omega.size()) / smallest_task);
    Tools::for_each_index((omega.size() + block - 1) / block, std::clamp<std::size_t>(useful, 1, jobs), evaluate_block);
  }
  return result;
}

// Broadening for real frequencies, Lihm et al., Eqs. (E4) and (E5). 'gamma' is an energy.
struct Broadening {
  enum class Kernel { log_gaussian, lorentzian };
  Kernel kernel = Kernel::log_gaussian;
  double sigma  = 0.3;
  double gamma  = 0.0;
};

// Trigamma function for Re z > 0.
[[nodiscard]] inline Complex trigamma(Complex z) {
  // 1/w without the treatment of infinite values in the division of complex numbers, which takes most of the time of the broadening.
  const auto reciprocal = [](const Complex w) { return std::conj(w) / std::norm(w); };
  Complex sum = 0.0;
  while (std::norm(z) < 144.0) {
    sum += reciprocal(z * z);
    z += 1.0;
  }
  const Complex inverse = reciprocal(z), y = inverse * inverse;
  // Bernoulli numbers B_2, B_4, ...
  const Complex series = y * (1.0 / 6 + y * (-1.0 / 30 + y * (1.0 / 42 + y * (-1.0 / 30 + y * (5.0 / 66 + y * (-691.0 / 2730 + y * (7.0 / 6)))))));
  return sum + inverse * (1.0 + 0.5 * inverse + series);
}

// Integral of delta_F(e, 0)/(u - e + i0) over e, with delta_F the derivative of the Fermi function of width gamma.
// The imaginary part is -pi delta_F(u).
[[nodiscard]] inline Complex fermi_resolvent(const double u, const double gamma) {
  const double width = 2.0 * std::numbers::pi * gamma;
  const Complex value = trigamma({0.5, -u / width}); // argument 1/2 + u/(i width)
  return Complex(value.imag(), -value.real()) / width; // value/(i width)
}

// Retarded response 1/(omega - e + i0) of a peak at 'energy' after broadening.
//
// The log-Gaussian kernel is a Gaussian in x = ln(e'/energy), centered at sigma^2/4 (symmetric kernel, fermions) or sigma^2/2 (centered
// kernel, bosons). Its convolution with the resolvent of the Fermi kernel is integrated directly, without a frequency mesh for the
// spectral function and without a Kramers-Kronig transformation of a table. With t = (x - center)/sigma the integrand is exp(-t^2) times
// a function whose singularities are the poles of the resolvent, at e' = omega + i pi gamma (2n + 1), n = 0, 1, ...
//
// - If the poles are far from the real axis of t, or at large |t|, the sum over equidistant t converges exponentially. Its nodes and weights
//   do not depend on omega and energy and are tabulated for several distances h.
// - Otherwise the panels of a Gauss rule are refined towards the nearest pole, so the result is accurate also for gamma much smaller than
//   |omega|.
//
// The response fulfils R(-omega, -energy) = -R(omega, energy)^*, also in floating-point numbers.
class BroadenedResolvent {
 public:
  BroadenedResolvent(const int zeta, const Broadening &broadening)
     : broadening_(broadening), center_(broadening.sigma * broadening.sigma * (zeta == 1 ? 0.5 : 0.25)) {
    if (broadening.kernel == Broadening::Kernel::lorentzian || broadening.sigma == 0.0) return;
    smallest_ = std::exp(center_ - range * broadening.sigma);
    largest_  = std::exp(center_ + range * broadening.sigma);
    for (int k = 0; k <= 6; k++) {
      Rule rule{0.5 * std::pow(2.0, -0.5 * k), {}, {}};
      const int count = static_cast<int>(range / rule.h);
      for (int n = -count; n <= count; n++) {
        const double t = n * rule.h;
        rule.ratios.push_back(std::exp(center_ + broadening.sigma * t));
        rule.weights.push_back(rule.h * std::exp(-t * t) / std::sqrt(std::numbers::pi));
      }
      rules_.push_back(std::move(rule));
    }
  }

  [[nodiscard]] Complex operator()(const double omega, const double energy) const {
    if (broadening_.kernel == Broadening::Kernel::lorentzian)
      return 1.0 / Complex(omega - energy, broadening_.sigma * std::abs(energy) + broadening_.gamma);
    if (energy == 0.0 || broadening_.sigma == 0.0) return fermi_resolvent(omega - energy, broadening_.gamma);
    const double h = largest_distance(omega, energy);
    for (const auto &rule : rules_)
      if (rule.h <= h) {
        Complex sum = 0.0;
        for (std::size_t k = 0; k < rule.ratios.size(); k++) sum += rule.weights[k] * fermi_resolvent(omega - energy * rule.ratios[k], broadening_.gamma);
        return sum;
      }
    return refined(omega, energy);
  }

  // The integral with refined panels, for all arguments with a nonzero energy.
  [[nodiscard]] Complex refined(const double omega, const double energy) const {
    using Gauss        = boost::math::quadrature::gauss<double, 20>;
    const double sigma = broadening_.sigma, lower = center_ - range * sigma, upper = center_ + range * sigma;
    constexpr int regular_panels = 8;
    std::vector<double> points;
    for (int i = 0; i <= regular_panels; i++) points.push_back(lower + (upper - lower) * i / regular_panels);
    const Complex pole    = Complex(omega, std::numbers::pi * broadening_.gamma) / energy;
    const double nearest  = std::log(std::abs(pole));
    const double distance = std::abs(std::arg(pole));
    const double reach    = std::max(std::abs(nearest - lower), std::abs(nearest - upper));
    for (double step = distance; step < reach; step *= 2.0)
      for (const double x : {nearest - step, nearest + step})
        if (x > lower && x < upper) points.push_back(x);
    std::sort(points.begin(), points.end());
    const auto integrand = [&](const double x) {
      const double t = (x - center_) / sigma;
      return std::exp(-t * t) * fermi_resolvent(omega - energy * std::exp(x), broadening_.gamma);
    };
    Complex sum = 0.0;
    for (std::size_t i = 0; i + 1 < points.size(); i++) {
      const double middle = 0.5 * (points[i] + points[i + 1]), half = 0.5 * (points[i + 1] - points[i]);
      if (half == 0.0) continue;
      Complex panel = 0.0;
      for (std::size_t k = 0; k < Gauss::abscissa().size(); k++)
        panel += Gauss::weights()[k] * (integrand(middle - half * Gauss::abscissa()[k]) + integrand(middle + half * Gauss::abscissa()[k]));
      sum += half * panel;
    }
    return sum / (std::sqrt(std::numbers::pi) * sigma);
  }

 private:
  static constexpr double range = 6.5; // of |t|; the Gaussian is 4e-19 there

  struct Rule {
    double h;
    std::vector<double> ratios, weights; // e'/energy and the weight of each node
  };

  // Largest distance h of equidistant t for full accuracy, 0 if a pole is close. A pole at t changes the sum by a relative amount of the order
  // exp(-Re(t)^2 + Im(t)^2 - 2 pi |Im(t)|/h), and the Gaussian alone by exp(-(pi/h)^2). Poles with |Re(t)| > range do not contribute.
  // The imaginary part of the others is at least that of the smallest angle that the poles, which are on a line parallel to the imaginary
  // axis of e'/energy, have in the annulus smallest_ < |e'/energy| < largest_.
  [[nodiscard]] double largest_distance(const double omega, const double energy) const {
    constexpr double exponent = 38.0; // exp(-38) = 3e-17
    const double real = omega / energy, imag = std::numbers::pi * broadening_.gamma / std::abs(energy), nearest = std::hypot(real, imag);
    if (nearest >= largest_) return rules_.front().h;
    double angle = 0.5 * std::numbers::pi;
    if (real > 0.0) angle = nearest >= smallest_ ? std::atan2(imag, real) : std::acos(real / smallest_);
    const double distance = std::min(angle / broadening_.sigma, std::sqrt(exponent));
    return 2.0 * std::numbers::pi * distance / (exponent + distance * distance);
  }

  Broadening broadening_;
  double center_, smallest_ = 0.0, largest_ = 0.0;
  std::vector<Rule> rules_; // decreasing h
};

// Responses R(omega_i, energy_k) in the rows i of a table that is calculated in pairs of rows. Pairs of opposite frequencies and pairs of
// opposite energies are recognized, and each value that follows from R(-omega, -energy) = -R(omega, energy)^* is not calculated again.
// Neither the frequencies nor the energies have to be symmetric.
class MirroredResponse {
 public:
  // 'energies' in increasing order, without repetitions
  MirroredResponse(const std::vector<double> &omega, std::vector<double> energies, const int zeta, const Broadening &broadening)
     : energies_(std::move(energies)), mirror_(energies_.size(), none), resolvent_(zeta, broadening) {
    for (std::size_t k = 0; k < energies_.size(); k++) {
      const auto it = std::lower_bound(energies_.begin(), energies_.end(), -energies_[k]);
      if (it != energies_.end() && *it == -energies_[k]) mirror_[k] = static_cast<std::size_t>(it - energies_.begin());
    }
    std::vector<std::size_t> order(omega.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::sort(order.begin(), order.end(), [&omega](const std::size_t a, const std::size_t b) {
      return std::pair{std::abs(omega[a]), omega[a]} < std::pair{std::abs(omega[b]), omega[b]};
    });
    for (std::size_t i = 0; i < order.size(); i++) {
      const bool paired = i + 1 < order.size() && omega[order[i]] == -omega[order[i + 1]] && omega[order[i]] != 0.0;
      groups_.push_back({omega[order[i]], order[i], paired ? order[i + 1] : none});
      if (paired) i++;
    }
  }

  [[nodiscard]] std::size_t groups() const { return groups_.size(); }

  // Calls f(i, response) for one or two frequencies omega_i; response[k] belongs to the energy k.
  template<typename F> void visit(const std::size_t group, F &&f) const {
    const auto &[omega, first, second] = groups_[group];
    std::vector<Complex> response(energies_.size());
    for (std::size_t k = 0; k < energies_.size(); k++) {
      const bool known = omega == 0.0 && mirror_[k] < k;
      response[k]      = known ? -std::conj(response[mirror_[k]]) : resolvent_(omega, energies_[k]);
    }
    f(first, response);
    if (second == none) return;
    std::vector<Complex> opposite(energies_.size());
    for (std::size_t k = 0; k < energies_.size(); k++)
      opposite[k] = mirror_[k] != none ? -std::conj(response[mirror_[k]]) : resolvent_(-omega, energies_[k]);
    f(second, opposite);
  }

 private:
  static constexpr std::size_t none = std::numeric_limits<std::size_t>::max();
  struct Group {
    double omega;              // of 'first'
    std::size_t first, second; // positions of omega and, unless 'none', of -omega
  };
  std::vector<double> energies_;
  std::vector<std::size_t> mirror_; // position of the opposite energy, or 'none'
  BroadenedResolvent resolvent_;
  std::vector<Group> groups_;
};

// Keldysh components of several spectra with the same statistics: result[spectrum][frequency].
[[nodiscard]] inline std::vector<std::vector<Sample>> keldysh_values(const SpectrumList &spectra, const std::vector<double> &omega,
                                                                     const Broadening &broadening, const std::size_t jobs = 1) {
  if (!(broadening.gamma > 0.0) || !(broadening.sigma >= 0.0) || !std::isfinite(broadening.gamma) || !std::isfinite(broadening.sigma))
    throw std::invalid_argument("The broadening needs gamma > 0 and sigma >= 0.");
  std::vector<std::vector<Sample>> result(spectra.size(), std::vector<Sample>(omega.size()));
  if (spectra.empty()) return result;
  const int zeta = spectra.front()->zeta;
  std::vector<double> energies;
  for (const auto *spectrum : spectra) {
    if (spectrum->zeta != zeta) throw std::invalid_argument("Spectra with different statistics.");
    for (const auto &w : spectrum->weights) energies.push_back(w.energy);
  }
  std::sort(energies.begin(), energies.end());
  energies.erase(std::unique(energies.begin(), energies.end()), energies.end());
  std::vector<std::vector<std::size_t>> positions(spectra.size());
  for (std::size_t s = 0; s < spectra.size(); s++)
    for (const auto &w : spectra[s]->weights)
      positions[s].push_back(static_cast<std::size_t>(std::lower_bound(energies.begin(), energies.end(), w.energy) - energies.begin()));
  const MirroredResponse responses(omega, std::move(energies), zeta, broadening);
  const auto convolve = [&](const std::size_t i, const std::vector<Complex> &response) {
    for (std::size_t s = 0; s < spectra.size(); s++) {
      Complex retarded = 0.0, advanced = 0.0, keldysh = 0.0;
      double magnitude = 0.0;
      for (std::size_t k = 0; k < positions[s].size(); k++) {
        const auto &w         = spectra[s]->weights[k];
        const auto r          = response[positions[s][k]];
        const auto commutator = w.first - static_cast<double>(zeta) * w.second;
        retarded += commutator * r;
        advanced += commutator * std::conj(r);
        keldysh += (w.first + static_cast<double>(zeta) * w.second) * Complex(0.0, 2.0 * r.imag()); // -2 pi i delta = 2i Im r
        magnitude += std::abs(commutator * r);
      }
      Block value(2, 2);
      value << 0.0, advanced, retarded, keldysh;
      result[s][i] = {value, amplification(magnitude, std::abs(retarded))};
    }
  };
  Tools::for_each_index(responses.groups(), jobs, [&](const std::size_t group) { responses.visit(group, convolve); });
  return result;
}

} // namespace NRG::Mpvertex

#endif
