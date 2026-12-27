// multipoint.hpp - Matsubara correlators of three and four operators from partial spectral functions
//
// Kugler, Lee and von Delft, arXiv:2101.00707, Eqs. (39), (43) and (45): the correlator is the sum over all orderings of
//   sign * sum_peaks S K,   K = 1/(Omega_1 ... Omega_(l-1)),   Omega_j = i(omega_p1 + ... + omega_pj) - eps_j.
// This file calculates the term of one ordering for many frequencies at once.
//
// A bosonic partial sum j of the frequencies can be zero. The ordering that begins with the operator j+1 (cyclically) contains the same
// states with the weight exp(-eps_j/T) S, and its denominators are Omega_i + eps_j. The sum of both terms is finite at eps_j = 0. With
// f = prod_(i != j) 1/Omega_i and f' = prod_(i != j) 1/(Omega_i + eps_j) it is divided between the two orderings as
//   K = -(1/2) [(f - f')/eps_j + (f + f') tanh(eps_j/2T)/eps_j],
// which is a smooth function of eps_j. Its limit at eps_j = 0 is the anomalous kernel, Eq. (46), so no energy has to be classified as
// zero. The difference (f - f')/eps_j is written without a division by eps_j.

#ifndef _nrg_mpvertex_multipoint_hpp_
#define _nrg_mpvertex_multipoint_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../common/parallel.hpp"
#include "psf_set.hpp"

namespace NRG::Mpvertex {

  // Partial sums of the frequencies in the order of the PSF, in units of pi T: odd for fermions, even for bosons. For three operators the
  // last element is not used.
  using PartialSums = std::array<int, 3>;

  namespace detail {

    // tanh(e/2T)/e
    [[nodiscard]] inline double thermal_factor(const double e, const double T) {
      const double x = e / (2.0 * T);
      return (std::abs(x) < 1e-8 ? 1.0 : std::tanh(x) / x) / (2.0 * T);
    }

    // 1/(i omega - e)
    [[nodiscard]] inline Complex resolvent(const double omega, const double e) {
      const double norm = omega * omega + e * e;
      return {-e / norm, -omega / norm};
    }

    // Without the treatment of infinite values in the product of complex numbers.
    [[nodiscard]] inline Complex product(const Complex a, const Complex b) {
      return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
    }

    // Sums for a list of frequencies, with separate real and imaginary parts so that the loops over the frequencies are vectorized.
    class FrequencySums {
      public:
      explicit FrequencySums(const std::size_t size) : re_(size), im_(size) {}
      void clear() {
        std::fill(re_.begin(), re_.end(), 0.0);
        std::fill(im_.begin(), im_.end(), 0.0);
      }
      // Adds w/(i omega - e) for all frequencies.
      void add(const std::vector<double> &omega, const double e, const Complex w) {
        const double a = w.real(), b = w.imag(), square = e * e;
        double *re = re_.data(), *im = im_.data();
        const double *x = omega.data();
        for (std::size_t f = 0; f < omega.size(); f++) {
          const double norm = 1.0 / (x[f] * x[f] + square);
          re[f] += (b * x[f] - a * e) * norm;
          im[f] -= (a * x[f] + b * e) * norm;
        }
      }
      // Adds w/((i omega - e)(i omega - e2)) for all frequencies.
      void add(const std::vector<double> &omega, const double e, const double e2, const Complex w) {
        const double a = w.real(), b = w.imag(), square = e * e, square2 = e2 * e2, both = e * e2, sum = e + e2;
        double *re = re_.data(), *im = im_.data();
        const double *x = omega.data();
        for (std::size_t f = 0; f < omega.size(); f++) {
          const double y = x[f] * x[f], norm = 1.0 / ((y + square) * (y + square2)), p = both - y, q = x[f] * sum;
          re[f] += (a * p - b * q) * norm;
          im[f] += (a * q + b * p) * norm;
        }
      }
      [[nodiscard]] Complex operator[](const std::size_t f) const { return {re_[f], im_[f]}; }

      private:
      std::vector<double> re_, im_;
    };

    // Different numbers in increasing order, each with its position.
    class Positions {
      public:
      void insert(const int n) { positions_.try_emplace(n, 0); }
      // Returns the frequencies n * unit.
      std::vector<double> number(const double unit) {
        std::vector<double> omega;
        for (auto &item : positions_) {
          item.second = omega.size();
          omega.push_back(item.first * unit);
        }
        return omega;
      }
      [[nodiscard]] std::size_t at(const int n) const { return positions_.at(n); }

      private:
      std::map<int, std::size_t> positions_;
    };

    // The three stages of the contraction for S[O_1, O_2, O_3, O_4]: the sum over eps_3 for each (eps_1, eps_2), then over eps_2, then eps_1.
    class FourOperatorSum {
      public:
      FourOperatorSum(const std::vector<PartialSums> &sums, const double T) : T_(T), results_(sums.size()) {
        const double unit = std::numbers::pi * T;
        Positions first, third, third_static;
        for (const auto &n : sums) {
          if (n[0] % 2 == 0 || n[1] % 2 != 0 || n[2] % 2 == 0) throw std::invalid_argument("A correlator of four fermionic operators is required.");
          first.insert(n[0]);
          (n[1] == 0 ? third_static : third).insert(n[2]);
        }
        first_        = first.number(unit);
        third_        = third.number(unit);
        third_static_ = third_static.number(unit);
        std::map<std::pair<int, int>, std::size_t> pairs;
        for (std::size_t i = 0; i < sums.size(); i++) {
          const auto &n = sums[i];
          if (n[1] == 0) {
            static_points_.push_back({i, first.at(n[0]), third_static.at(n[2])});
          } else {
            const auto [it, inserted] = pairs.try_emplace(std::pair{n[1], n[2]}, pairs_.size());
            if (inserted) pairs_.push_back({n[1] * unit, third.at(n[2])});
            points_.push_back({i, first.at(n[0]), it->second});
          }
        }
      }

      // Peaks begin...end-1 of the entry. Consecutive peaks with equal energies eps_1, eps_2 share the outer stages.
      [[nodiscard]] std::vector<Complex> operator()(const PsfEntry &entry, const std::size_t begin, const std::size_t end) const {
        std::vector<Complex> result(results_), outer(pairs_.size()), a(first_.size()), a_shifted(first_.size());
        FrequencySums inner(third_.size()), plain(third_static_.size()), shifted(third_static_.size()), both(third_static_.size());
        const double *energies = entry.energies.data();
        for (std::size_t k = begin; k < end;) {
          const double e1 = energies[3 * k];
          for (std::size_t f = 0; f < first_.size(); f++) a[f] = resolvent(first_[f], e1);
          std::fill(outer.begin(), outer.end(), 0.0);
          while (k < end && energies[3 * k] == e1) {
            const double e2 = energies[3 * k + 1];
            inner.clear();
            plain.clear();
            shifted.clear();
            both.clear();
            for (; k < end && energies[3 * k] == e1 && energies[3 * k + 1] == e2; k++) {
              const double e3 = energies[3 * k + 2];
              const auto w    = entry.weights[k];
              inner.add(third_, e3, w);
              plain.add(third_static_, e3, w);
              shifted.add(third_static_, e3 - e2, w);
              both.add(third_static_, e3, e3 - e2, w);
            }
            for (std::size_t p = 0; p < pairs_.size(); p++) outer[p] += product(inner[pairs_[p].third], resolvent(pairs_[p].omega, e2));
            if (static_points_.empty()) continue;
            const double t = thermal_factor(e2, T_);
            for (std::size_t f = 0; f < first_.size(); f++) a_shifted[f] = resolvent(first_[f], e1 - e2);
            for (const auto &point : static_points_) {
              // f = A B and f' = A' B': (f - f')/eps = A B B' + A A' B'
              const auto A = a[point.first], A_shifted = a_shifted[point.first], B_shifted = shifted[point.last];
              result[point.index] -= 0.5
                 * (product(A, both[point.last]) + product(product(A, A_shifted), B_shifted)
                    + t * (product(A, plain[point.last]) + product(A_shifted, B_shifted)));
            }
          }
          for (const auto &point : points_) result[point.index] += product(a[point.first], outer[point.last]);
        }
        return result;
      }

      private:
      struct Point {
        std::size_t index, first, last; // position in the result, of the first frequency, and in pairs_ or third_static_
      };
      struct Pair {
        double omega; // of the second denominator
        std::size_t third;
      };
      double T_;
      std::size_t results_;
      std::vector<double> first_, third_, third_static_;
      std::vector<Pair> pairs_;
      std::vector<Point> points_, static_points_;
    };

    // The same for three operators, one of which is bosonic. One of the two partial sums can be bosonic, or none.
    class ThreeOperatorSum {
      public:
      ThreeOperatorSum(const std::vector<PartialSums> &sums, const double T) : T_(T), results_(sums.size()) {
        const double unit = std::numbers::pi * T;
        Positions first, second;
        for (const auto &n : sums) {
          if (n[0] % 2 == 0 && n[1] % 2 == 0) throw std::invalid_argument("A correlator with two fermionic operators is required.");
          if (n[0] == 0 || n[1] == 0) continue;
          first.insert(n[0]);
          second.insert(n[1]);
        }
        first_  = first.number(unit);
        second_ = second.number(unit);
        for (std::size_t i = 0; i < sums.size(); i++) {
          const auto &n = sums[i];
          if (n[0] == 0 || n[1] == 0)
            static_points_.push_back({i, n[0] == 0, (n[0] + n[1]) * unit});
          else
            points_.push_back({i, first.at(n[0]), second.at(n[1])});
        }
      }

      [[nodiscard]] std::vector<Complex> operator()(const PsfEntry &entry, const std::size_t begin, const std::size_t end) const {
        std::vector<Complex> result(results_), a(first_.size());
        FrequencySums inner(second_.size());
        const double *energies = entry.energies.data();
        for (std::size_t k = begin; k < end;) {
          const double e1 = energies[2 * k];
          inner.clear();
          for (; k < end && energies[2 * k] == e1; k++) {
            const double e2 = energies[2 * k + 1];
            const auto w    = entry.weights[k];
            inner.add(second_, e2, w);
            if (static_points_.empty()) continue;
            const std::array<double, 2> t{thermal_factor(e1, T_), thermal_factor(e2, T_)};
            for (const auto &point : static_points_) {
              const double bosonic = point.first_is_bosonic ? e1 : e2, fermionic = point.first_is_bosonic ? e2 : e1;
              const auto f = resolvent(point.omega, fermionic), f_shifted = resolvent(point.omega, fermionic - bosonic);
              result[point.index] -= 0.5 * product(w, product(f, f_shifted) + t[point.first_is_bosonic ? 0 : 1] * (f + f_shifted));
            }
          }
          for (std::size_t f = 0; f < first_.size(); f++) a[f] = resolvent(first_[f], e1);
          for (const auto &point : points_) result[point.index] += product(a[point.first], inner[point.second]);
        }
        return result;
      }

      private:
      struct Point {
        std::size_t index, first, second;
      };
      struct StaticPoint {
        std::size_t index;
        bool first_is_bosonic;
        double omega; // the fermionic partial sum
      };
      double T_;
      std::size_t results_;
      std::vector<double> first_, second_;
      std::vector<Point> points_;
      std::vector<StaticPoint> static_points_;
    };

  } // namespace detail

  // sum_peaks S K for each element of 'sums', without the sign of the ordering. The result does not depend on the number of threads.
  //
  // Time for four operators: peaks * F_3 + P_12 * (F_23 + F_static) + P_1 * F, with the numbers P_12 and P_1 of different (eps_1, eps_2) and
  // eps_1, and the numbers F, F_23, F_3 of different elements of 'sums' and of their last two and last members. It relies on peaks sorted by
  // (eps_1, eps_2), as the solver writes them; for another order the result is the same, but the evaluation is slower.
  [[nodiscard]] inline std::vector<Complex> matsubara_terms(const PsfEntry &entry, const std::vector<PartialSums> &sums, const double T,
                                                            const std::size_t jobs = 1) {
    const auto axes = entry.axes(), peaks = entry.peaks();
    if (axes != 2 && axes != 3) throw std::invalid_argument("matsubara_terms needs a PSF of three or four operators.");
    if (entry.energies.size() != axes * peaks) throw std::invalid_argument("A PSF has a wrong number of energies.");
    // Parts of about equal size, without dividing peaks with the same eps_1.
    constexpr std::size_t smallest_part = 20000, most_parts = 64;
    const auto parts = std::clamp<std::size_t>(peaks / smallest_part, 1, most_parts);
    std::vector<std::size_t> bounds{0};
    for (std::size_t p = 1; p < parts; p++) {
      auto k = std::max(p * peaks / parts, bounds.back());
      while (k > bounds.back() && k < peaks && entry.energies[axes * k] == entry.energies[axes * (k - 1)]) k++;
      if (k > bounds.back() && k < peaks) bounds.push_back(k);
    }
    bounds.push_back(peaks);
    std::vector<std::vector<Complex>> partial(bounds.size() - 1);
    const auto evaluate = [&](const auto &sum) {
      Tools::for_each_index(partial.size(), jobs, [&](const std::size_t p) { partial[p] = sum(entry, bounds[p], bounds[p + 1]); });
    };
    if (axes == 3)
      evaluate(detail::FourOperatorSum(sums, T));
    else
      evaluate(detail::ThreeOperatorSum(sums, T));
    auto result = std::move(partial.front());
    for (std::size_t p = 1; p < partial.size(); p++)
      for (std::size_t i = 0; i < result.size(); i++) result[i] += partial[p][i];
    return result;
  }

} // namespace NRG::Mpvertex

#endif
