// multipoint_keldysh.hpp - Keldysh correlators of two, three and four operators from partial spectral functions
//
// Kugler, Lee and von Delft, arXiv:2101.00707, Eqs. (52), (63) and (67). The term of one ordering p of l operators in G^(k_1...k_l) is a combination of the
// l retarded kernels
//   K^[s] = prod_(j < s) 1/(Omega_j - i0 - eps_j) prod_(j >= s) 1/(Omega_j + i0 - eps_j),   Omega_j = omega_p1 + ... + omega_pj,   j = 1...l-1:
//   K^(k_p1...k_pl) = sum over the slots s with k_ps = 2 of (+-1) K^[s], with alternating signs beginning with +1.
// The correlator is the sum over the orderings, times 2/2^(l/2). For l = 2 this gives G^21 = G^R, G^12 = G^A, G^22 = G^K and G^11 = 0.
//
// The l sums over the peaks of a PSF are calculated together for many frequencies. Each denominator is replaced by the response to a broadened
// peak, so that the kernels are products of tables, one for each energy axis.

#ifndef _nrg_mpvertex_multipoint_keldysh_hpp_
#define _nrg_mpvertex_multipoint_keldysh_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../common/parallel.hpp"
#include "multipoint.hpp"
#include "psf_set.hpp"
#include "two_point.hpp"

namespace NRG::Mpvertex {

  // The factors of the retarded kernels. Frequencies are integers whose meaning is that of the implementation.
  class KeldyshResponse {
    public:
    KeldyshResponse()                                   = default;
    KeldyshResponse(const KeldyshResponse &)            = delete;
    KeldyshResponse &operator=(const KeldyshResponse &) = delete;
    virtual ~KeldyshResponse()                          = default;

    // The j-th denominator (from 1) of a kernel of l operators. It is odd if the first j operators change the fermion parity.
    struct Denominator {
      std::size_t j, l;
      bool odd;
    };
    // Called with all energies of an axis before row() is used for them.
    virtual void prepare(const Denominator &, const std::vector<double> & /*energies*/, std::size_t /*jobs*/) {}
    // 1/(Omega + i0 - e) and 1/(Omega - i0 - e) for the given frequencies
    virtual void row(const Denominator &denominator, double energy, const std::vector<int> &frequencies, Complex *plus, Complex *minus) const = 0;
    // The two responses are complex conjugates of each other.
    [[nodiscard]] virtual bool conjugate() const = 0;
  };

  // Broadened peaks, each axis on its own as in Lihm et al., Eq. (E3), with the kernels of the correlators of two operators. The frequencies are
  // multiples of 'unit', and all that can occur have to be given. The responses are kept, because all PSFs on a grid have the same energies.
  class BroadenedResponse : public KeldyshResponse {
    public:
    BroadenedResponse(const Broadening &broadening, const double unit, const std::set<int> &odd_frequencies, const std::set<int> &even_frequencies)
       : unit_(unit), axes_{Axis{BroadenedResolvent(1, broadening), {}, {}, {}}, Axis{BroadenedResolvent(-1, broadening), {}, {}, {}}} {
      if (!(broadening.gamma > 0.0) || !(broadening.sigma >= 0.0)) throw std::invalid_argument("The broadening needs gamma > 0 and sigma >= 0.");
      axes_[0].set_frequencies(even_frequencies);
      axes_[1].set_frequencies(odd_frequencies);
    }

    void prepare(const Denominator &denominator, const std::vector<double> &energies, const std::size_t jobs) override {
      auto &axis = axes_[denominator.odd ? 1 : 0];
      std::vector<std::pair<double, std::vector<Complex> *>> missing;
      for (const double e : energies)
        if (const auto [it, inserted] = axis.responses.try_emplace(e); inserted) missing.emplace_back(e, &it->second);
      Tools::for_each_index(missing.size(), jobs, [&](const std::size_t i) {
        for (const int n : axis.frequencies) missing[i].second->push_back(axis.resolvent(n * unit_, missing[i].first));
      });
    }

    void row(const Denominator &denominator, const double energy, const std::vector<int> &frequencies, Complex *plus, Complex *minus) const override {
      const auto &axis   = axes_[denominator.odd ? 1 : 0];
      const auto &values = axis.responses.at(energy);
      for (std::size_t f = 0; f < frequencies.size(); f++) {
        plus[f]  = values[axis.positions.at(frequencies[f])];
        minus[f] = std::conj(plus[f]);
      }
    }
    [[nodiscard]] bool conjugate() const override { return true; }

    private:
    struct Axis {
      BroadenedResolvent resolvent;
      std::vector<int> frequencies;
      std::map<int, std::size_t> positions;
      std::map<double, std::vector<Complex>> responses; // [energy][frequency]

      void set_frequencies(const std::set<int> &all) {
        for (const int n : all) {
          positions[n] = frequencies.size();
          frequencies.push_back(n);
        }
      }
    };
    double unit_;
    std::array<Axis, 2> axes_; // even, odd
  };

  // Unbroadened peaks with finite imaginary parts of the frequencies. In a retarded kernel the frequency of the operator with the largest time is
  // shifted by i (l-1) gamma and each other one by -i gamma (Eq. (49) with equal gamma), so that the denominators of all orderings have the shifts
  // -i j gamma and i (l-j) gamma. For comparisons with other calculations. The integers are positions in a list of frequencies.
  class ShiftedPoles : public KeldyshResponse {
    public:
    ShiftedPoles(std::vector<double> frequencies, const double gamma) : frequencies_(std::move(frequencies)), gamma_(gamma) {}
    void row(const Denominator &denominator, const double energy, const std::vector<int> &frequencies, Complex *plus, Complex *minus) const override {
      const auto above = static_cast<double>(denominator.l - denominator.j) * gamma_, below = static_cast<double>(denominator.j) * gamma_;
      for (std::size_t f = 0; f < frequencies.size(); f++) {
        const double x = frequencies_.at(static_cast<std::size_t>(frequencies[f])) - energy;
        plus[f]        = 1.0 / Complex(x, above);
        minus[f]       = 1.0 / Complex(x, -below);
      }
    }
    [[nodiscard]] bool conjugate() const override { return false; }

    private:
    std::vector<double> frequencies_;
    double gamma_;
  };

  // sum_peaks S K^[s] for the slots s = 1...l: [s-1][position of the frequencies]
  using RetardedTerms = std::vector<std::vector<Complex>>;

  namespace detail {

    // out += factor * row, without the treatment of infinite values in the product of complex numbers
    inline void add_multiple(Complex *out, const Complex factor, const Complex *row, const std::size_t size) {
      const double a = factor.real(), b = factor.imag();
      auto *y       = reinterpret_cast<double *>(out);       // NOLINT: the layout of std::complex is guaranteed
      const auto *x = reinterpret_cast<const double *>(row); // NOLINT
      if (b == 0.0) {
        for (std::size_t i = 0; i < 2 * size; i++) y[i] += a * x[i];
        return;
      }
      for (std::size_t i = 0; i < size; i++) {
        const double re = x[2 * i], im = x[2 * i + 1];
        y[2 * i] += a * re - b * im;
        y[2 * i + 1] += a * im + b * re;
      }
    }

    // Positions of the energies of all peaks in the lists of different energies of each axis
    struct IndexedPeaks {
      explicit IndexedPeaks(const PsfEntry &entry) : axes(entry.axes()), energies(axes), index(entry.energies.size()) {
        for (std::size_t j = 0; j < axes; j++) {
          std::vector<double> &list = energies[j];
          for (std::size_t k = 0; k < entry.peaks(); k++)
            if (k == 0 || entry.energies[axes * k + j] != entry.energies[axes * (k - 1) + j]) list.push_back(entry.energies[axes * k + j]);
          std::sort(list.begin(), list.end());
          list.erase(std::unique(list.begin(), list.end()), list.end());
          for (std::size_t k = 0; k < entry.peaks(); k++) {
            const double e      = entry.energies[axes * k + j];
            index[axes * k + j] = k > 0 && e == entry.energies[axes * (k - 1) + j] ? index[axes * (k - 1) + j] :
                                                                                     std::lower_bound(list.begin(), list.end(), e) - list.begin();
          }
        }
      }
      std::size_t axes;
      std::vector<std::vector<double>> energies; // [axis], in increasing order
      std::vector<std::ptrdiff_t> index;         // [peak * axes + axis]
    };

    // The nested sums over the peaks for a list of frequencies: first over eps_(l-1), last over eps_1. The sum over the axes j...l-1 depends on
    // Omega_j...Omega_(l-1) only and is stored once for each different set of them. For its l-j+1 combinations of signs, m = 0 has all denominators
    // on the side +i0, and m > 0 has the first m of them on the side -i0. On the first axis m is the slot s-1 of the retarded kernels.
    class NestedSums {
      public:
      // 'sums' in the order of (Omega_(l-1), ..., Omega_1), without repetitions
      NestedSums(const std::vector<PartialSums> &sums, const IndexedPeaks &peaks, const std::vector<bool> &odd, const KeldyshResponse &response,
                 const bool all_signs)
         : peaks_(peaks), stages_(peaks.axes) {
        const auto axes = peaks.axes;
        for (std::size_t j = 0; j < axes; j++) {
          auto &stage = stages_[j];
          for (std::size_t i = 0; i < sums.size(); i++) {
            const bool same_later = i > 0
               && std::equal(sums[i].begin() + static_cast<std::ptrdiff_t>(j) + 1, sums[i].begin() + static_cast<std::ptrdiff_t>(axes),
                             sums[i - 1].begin() + static_cast<std::ptrdiff_t>(j) + 1);
            if (!same_later && j + 1 < axes) stage.begin.push_back(stage.frequencies.size());
            if (!same_later || sums[i][j] != sums[i - 1][j]) stage.frequencies.push_back(sums[i][j]);
          }
          stage.begin.push_back(stage.frequencies.size());
          const auto size = stage.frequencies.size();
          stage.plus.resize(size * peaks.energies[j].size());
          stage.minus.resize(stage.plus.size());
          for (std::size_t e = 0; e < peaks.energies[j].size(); e++)
            response.row({j + 1, axes + 1, odd[j]}, peaks.energies[j][e], stage.frequencies, &stage.plus[e * size], &stage.minus[e * size]);
          stage.values.assign(axes - j + (all_signs ? 1 : 0), std::vector<Complex>(size));
        }
      }

      [[nodiscard]] const std::vector<std::vector<Complex>> &operator()(const PsfEntry &entry) {
        const auto axes   = peaks_.axes;
        auto &innermost   = stages_.back();
        const auto size   = innermost.frequencies.size();
        const auto *index = peaks_.index.data();
        for (std::size_t k = 0; k < entry.peaks(); k++, index += axes) {
          if (k > 0) {
            std::size_t changed = 0; // first axis with a new energy
            while (changed + 1 < axes && index[changed] == index[changed - axes]) changed++;
            finish_stages(changed, index - axes);
          }
          const auto position = static_cast<std::size_t>(index[axes - 1]) * size;
          add_multiple(innermost.values[0].data(), entry.weights[k], &innermost.plus[position], size);
          if (innermost.values.size() > 1) add_multiple(innermost.values[1].data(), entry.weights[k], &innermost.minus[position], size);
        }
        if (entry.peaks() > 0) finish_stages(0, index - axes);
        return stages_.front().values;
      }

      private:
      struct Stage {
        std::vector<int> frequencies;             // Omega_j for each different (Omega_j, ..., Omega_(l-1))
        std::vector<std::size_t> begin;           // where the elements with the same (Omega_(j+1), ...) begin, and the end
        std::vector<Complex> plus, minus;         // [energy * number of frequencies + frequency]
        std::vector<std::vector<Complex>> values; // [m][frequency]
      };

      // The energies of the axes from 'changed' on, except for the last one, are complete.
      void finish_stages(const std::size_t changed, const std::ptrdiff_t *index) {
        for (std::size_t j = stages_.size() - 1; j-- > changed;) {
          auto &stage = stages_[j], &later = stages_[j + 1];
          const auto offset = static_cast<std::size_t>(index[j]) * stage.frequencies.size();
          for (std::size_t m = 0; m < stage.values.size(); m++) {
            const auto &factor = m == 0 ? stage.plus : stage.minus;
            const auto &inner  = later.values[m == 0 ? 0 : m - 1];
            for (std::size_t q = 0; q + 1 < stage.begin.size(); q++)
              add_multiple(&stage.values[m][stage.begin[q]], inner[q], &factor[offset + stage.begin[q]], stage.begin[q + 1] - stage.begin[q]);
          }
          for (auto &values : later.values) std::fill(values.begin(), values.end(), 0.0);
        }
      }

      const IndexedPeaks &peaks_;
      std::vector<Stage> stages_;
    };

  } // namespace detail

  // The sums for each element of 'sums', without the sign of the ordering. odd[j] is the parity of the first j+1 operators.
  //
  // Time for four operators: peaks * F_3 + P_12 * F_23 + P_1 * F with the symbols of matsubara_terms(), if the peaks are sorted. The result does not
  // depend on the number of threads.
  [[nodiscard]] inline RetardedTerms keldysh_terms(const PsfEntry &entry, const std::vector<bool> &odd, const std::vector<PartialSums> &sums,
                                                   KeldyshResponse &response, const std::size_t jobs = 1) {
    const auto axes = entry.axes();
    if (axes < 1 || axes > 3 || odd.size() != axes) throw std::invalid_argument("keldysh_terms needs a PSF of two, three or four operators.");
    if (entry.energies.size() != axes * entry.peaks()) throw std::invalid_argument("A PSF has a wrong number of energies.");
    const detail::IndexedPeaks peaks(entry);
    for (std::size_t j = 0; j < axes; j++) response.prepare({j + 1, axes + 1, odd[j]}, peaks.energies[j], jobs);
    // For real weights and complex conjugate responses, K^[l] is the complex conjugate of K^[1].
    const bool real =
       response.conjugate() && std::all_of(entry.weights.begin(), entry.weights.end(), [](const Complex w) { return w.imag() == 0.0; });

    // Frequencies with the same last partial sums are next to each other, and are evaluated together as far as possible.
    std::vector<std::size_t> order(sums.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto key = [axes](const PartialSums &n) { return std::array<int, 3>{n[axes - 1], axes > 1 ? n[axes - 2] : 0, axes > 2 ? n[axes - 3] : 0}; };
    std::sort(order.begin(), order.end(), [&](const std::size_t a, const std::size_t b) { return key(sums[a]) < key(sums[b]); });
    constexpr std::size_t largest_part = 256;
    std::vector<std::size_t> bounds{0};
    for (std::size_t i = 1; i <= order.size(); i++) {
      if (i < order.size() && i - bounds.back() < largest_part) continue;
      auto end = i;
      if (i < order.size()) { // not within the same Omega_(l-1), if possible
        while (end > bounds.back() && key(sums[order[end]])[0] == key(sums[order[end - 1]])[0]) end--;
        if (end == bounds.back()) end = i;
      }
      bounds.push_back(end);
      i = end;
    }
    RetardedTerms result(axes + 1, std::vector<Complex>(sums.size()));
    Tools::for_each_index(bounds.size() - 1, jobs, [&](const std::size_t part) {
      std::vector<PartialSums> different;
      std::vector<std::size_t> position;
      for (std::size_t i = bounds[part]; i < bounds[part + 1]; i++) {
        if (different.empty() || key(different.back()) != key(sums[order[i]])) different.push_back(sums[order[i]]);
        position.push_back(different.size() - 1);
      }
      if (different.empty()) return;
      detail::NestedSums nested(different, peaks, odd, response, !real);
      const auto &values = nested(entry);
      for (std::size_t s = 0; s <= axes; s++)
        for (std::size_t i = 0; i < position.size(); i++)
          result[s][order[bounds[part] + i]] = real && s == axes ? std::conj(values[0][position[i]]) : values[s][position[i]];
    });
    return result;
  }

  // Signs with which the retarded sums of an ordering contribute to each component of the correlator: [component][slot]. The bits of the component
  // are k_1-1, ..., k_l-1, beginning with the highest.
  [[nodiscard]] inline std::vector<std::vector<int>> retarded_signs(const std::vector<std::size_t> &positions) {
    const auto l = positions.size();
    std::vector<std::vector<int>> signs(std::size_t{1} << l, std::vector<int>(l, 0));
    for (std::size_t component = 0; component < signs.size(); component++) {
      int sign = 1;
      for (std::size_t s = 0; s < l; s++)
        if (((component >> (l - 1 - positions[s])) & 1) != 0) {
          signs[component][s] = sign;
          sign                = -sign;
        }
    }
    return signs;
  }

  // The factor 2/2^(l/2)
  [[nodiscard]] inline double keldysh_prefactor(const std::size_t l) { return 2.0 / std::sqrt(static_cast<double>(std::size_t{1} << l)); }

  // All components of a correlator with unbroadened poles, see ShiftedPoles: [component][position of the frequencies]. 'psf' returns the PSF of the
  // given operators. The last of the l frequencies of an element of 'omega' follows from the others and is not used.
  template <typename F>
  [[nodiscard]] std::vector<std::vector<Complex>> keldysh_correlator(const Correlator &correlator, F &&psf,
                                                                     const std::vector<std::vector<double>> &omega, const double gamma,
                                                                     const std::size_t jobs = 1) {
    const auto l = correlator.size();
    std::vector<std::vector<Complex>> result(std::size_t{1} << l, std::vector<Complex>(omega.size()));
    for (const auto &ordering : orderings(correlator)) {
      std::vector<double> frequencies;
      std::vector<PartialSums> sums;
      for (const auto &w : omega) {
        PartialSums labels{};
        double sum = 0.0;
        for (std::size_t j = 0; j + 1 < l; j++) {
          const auto i = ordering.positions[j];
          sum += i + 1 < l ? w.at(i) : -std::accumulate(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(l) - 1, 0.0);
          labels[j] = static_cast<int>(frequencies.size());
          frequencies.push_back(sum);
        }
        sums.push_back(labels);
      }
      ShiftedPoles response(std::move(frequencies), gamma);
      const auto terms = keldysh_terms(psf(ordering.operators), partial_parities(correlator, ordering.positions), sums, response, jobs);
      const auto signs = retarded_signs(ordering.positions);
      for (std::size_t c = 0; c < result.size(); c++)
        for (std::size_t s = 0; s < l; s++)
          if (signs[c][s] != 0)
            for (std::size_t i = 0; i < omega.size(); i++) result[c][i] += keldysh_prefactor(l) * ordering.sign * signs[c][s] * terms[s][i];
    }
    return result;
  }

} // namespace NRG::Mpvertex

#endif
