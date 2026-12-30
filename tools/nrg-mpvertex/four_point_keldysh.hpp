// four_point_keldysh.hpp - the vertex classes K_2, K_2' and the core on real frequencies in the Keldysh formalism
//
// Lihm et al., arXiv:2310.12098. All external legs are amputated by the matrices of Eq. (102) in the Keldysh index of the leg:
//   legs 1 and 3:  G[..., x_i, ...] = X G[..., q_i, ...] - Sigma_L(omega_i) G[..., d_i, ...],             matrices from the left,
//   legs 2 and 4:  G[..., x_i, ...] = G[..., q^dag_i, ...] X - G[..., d^dag_i, ...] Sigma_R(-omega_i),    matrices from the right.
// The self-energies are broadened like all other functions. The Keldysh index of a contact remains; the tensor P of Eq. (72) is applied when the
// vertex is added up, see VertexSlice.
//
// The disconnected part of a correlator contains delta functions of the frequencies. It is subtracted from the PSFs before they are broadened, as in
// Lee, Kugler and von Delft, arXiv:2101.00708, Eq. (78), and not from the correlators as on Matsubara frequencies.

#ifndef _nrg_mpvertex_four_point_keldysh_hpp_
#define _nrg_mpvertex_four_point_keldysh_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <mpnrg/grid.hpp>

#include "four_point.hpp"
#include "multipoint_keldysh.hpp"

namespace NRG::Mpvertex {

  namespace detail {

    // The leg whose operator, d or q, has this name
    [[nodiscard]] inline std::optional<Leg> leg_of(const std::string &name) {
      for (const auto spin : both_spins)
        for (const bool dagger : {false, true}) {
          const Leg leg{spin, dagger};
          if (name == d_id(leg) || name == q_id(leg)) return leg;
        }
      return std::nullopt;
    }

    struct Peak {
      std::array<double, 3> energies;
      Complex weight;
    };

    // Different energies in increasing order
    [[nodiscard]] inline std::map<double, Complex> weights_by_energy(const PsfEntry &entry) {
      std::map<double, Complex> result;
      for (std::size_t k = 0; k < entry.peaks(); k++) result[entry.energies[k]] += entry.weights[k];
      return result;
    }

  } // namespace detail

  // The disconnected part of a PSF of three or four operators with at most one contact. For S[O_1, O_2, O_3, O_4] it is (arXiv:2101.00708, Eq. (78), with
  // zeta = -1)
  //   S_12(a) S_34(b) at (a, 0, b)  -  S_13(a) S_24(b) at (a, a+b, b)  +  S_14(a) S_23(b) at (a, a+b, a),
  // where S_ij is the PSF of two operators, and <C> S_ij(a) for a contact C, at (0, a), (a, a) or (a, 0) if C is the first, second or third
  // operator. The latter is not in the paper; it follows in the same way from <C> as a factor without a transition energy. For a binned PSF the energy a+b is divided between two grid points like the energies in the solver. The PSFs of two operators are
  // those that the solver has calculated directly, not the marginals of the larger PSF.
  [[nodiscard]] inline std::vector<detail::Peak> disconnected_part(const OperatorNames &names, const Twist &twist,
                                                                   const std::optional<mpnrg::LogGrid> &grid, const double zero_tol) {
    std::vector<detail::Peak> peaks;
    const auto pair = [&](const std::size_t i, const std::size_t j) -> std::map<double, Complex> {
      const auto a = detail::leg_of(names[i]), b = detail::leg_of(names[j]);
      if (!a || !b || a->spin != b->spin || a->dagger == b->dagger) return {};
      return detail::weights_by_energy(twist.at({names[i], names[j]}));
    };
    if (names.size() == 3) {
      for (std::size_t c = 0; c < 3; c++) {
        if (!has_expectation_value(names[c])) continue;
        const auto average = twist.expectation_value(names[c]);
        for (const auto &[e, w] : pair(c == 0 ? 1 : 0, c == 2 ? 1 : 2)) peaks.push_back({{c == 0 ? 0.0 : e, c == 2 ? 0.0 : e, 0.0}, average * w});
      }
    } else if (names.size() == 4) {
      const auto s12 = pair(0, 1), s34 = pair(2, 3), s13 = pair(0, 2), s24 = pair(1, 3), s14 = pair(0, 3), s23 = pair(1, 2);
      for (const auto &[a, u] : s12)
        for (const auto &[b, v] : s34) peaks.push_back({{a, 0.0, b}, u * v});
      const auto add_sum = [&](const double a, const double b, const double last, const Complex w) {
        if (!grid) {
          peaks.push_back({{a, a + b, last}, w});
          return;
        }
        for (const auto &bin : grid->locate(a + b, zero_tol)) peaks.push_back({{a, grid->energy(bin.bin), last}, bin.fraction * w});
      };
      for (const auto &[a, u] : s13)
        for (const auto &[b, v] : s24) add_sum(a, b, b, -u * v);
      for (const auto &[a, u] : s14)
        for (const auto &[b, v] : s23) add_sum(a, b, a, u * v);
    } else {
      throw std::invalid_argument("disconnected_part needs three or four operators.");
    }
    return peaks;
  }

  // The PSF without its disconnected part, which a PSF that is marked as connected does not contain. The peaks of the result are sorted.
  [[nodiscard]] inline PsfEntry connected_psf(const PsfEntry &entry, const Twist &twist, const std::optional<mpnrg::LogGrid> &grid,
                                              const double zero_tol) {
    const auto axes = entry.axes();
    auto peaks      = entry.connected ? std::vector<detail::Peak>{} : disconnected_part(entry.operators, twist, grid, zero_tol);
    for (auto &peak : peaks) peak.weight = -peak.weight;
    const auto earlier = [](const detail::Peak &a, const detail::Peak &b) { return a.energies < b.energies; };
    std::stable_sort(peaks.begin(), peaks.end(), earlier);
    std::vector<detail::Peak> all;
    all.reserve(peaks.size() + entry.peaks());
    for (std::size_t k = 0; k < entry.peaks(); k++) {
      detail::Peak peak{{}, entry.weights[k]};
      for (std::size_t j = 0; j < axes; j++) peak.energies[j] = entry.energies[axes * k + j];
      all.push_back(peak);
    }
    if (!std::is_sorted(all.begin(), all.end(), earlier)) std::stable_sort(all.begin(), all.end(), earlier);
    const auto middle = static_cast<std::ptrdiff_t>(all.size());
    all.insert(all.end(), peaks.begin(), peaks.end());
    std::inplace_merge(all.begin(), all.begin() + middle, all.end(), earlier);
    PsfEntry result;
    result.operators = entry.operators;
    result.connected = true;
    result.energies.reserve(axes * all.size());
    result.weights.reserve(all.size());
    for (std::size_t k = 0; k < all.size(); k++) {
      if (k > 0 && all[k].energies == all[k - 1].energies) {
        result.weights.back() += all[k].weight;
        continue;
      }
      for (std::size_t j = 0; j < axes; j++) result.energies.push_back(all[k].energies[j]);
      result.weights.push_back(all[k].weight);
    }
    return result;
  }

  class KeldyshClasses : public FourPointTargets {
    public:
    KeldyshClasses(const PsfSet &set, const Spectra &spectra, FormalismResult &result, const int rank, const Broadening &broadening)
       : FourPointTargets(set, spectra, result, rank), response_(make_response(broadening)) {
      if (!result.keldysh) throw std::invalid_argument("KeldyshClasses needs real frequencies.");
      evaluate_self_energies(broadening);
      if (set.header.binned) { // the sum of two energies on the grid is always below its end
        const auto &header = set.header;
        double largest     = header.eps_max;
        for (const auto &twist : set.twists)
          for (const auto &item : twist.entries)
            for (const double e : item.second.energies) largest = std::max(largest, std::abs(e));
        grid_.emplace(header.n_dec, header.eps_min, 4.0 * largest);
      }
    }

    void add(const double z, const PsfEntry &total) {
      const auto t     = begin_psf(z, total);
      const auto entry = connected_psf(total, set_.twists[t], grid_, set_.header.zero_tol);
      const auto &uses = uses_.at(entry.operators);
      const auto sums  = all_partial_sums(uses);
      const auto l     = entry.operators.size();
      const auto terms = keldysh_terms(entry, uses.front().odd, sums, response_, spectra_.options().jobs);
      for (const auto &use : uses) {
        auto &target        = targets_[use.target];
        const auto signs    = retarded_signs(use.ordering.positions);
        const double factor = twist_weight() * use.ordering.sign * target.sign * keldysh_prefactor(l);
        std::vector<Complex> value(signs.size());
        for (std::size_t p = 0; p < target.frequencies.size(); p++) {
          const auto position =
             static_cast<std::size_t>(std::lower_bound(sums.begin(), sums.end(), partial_sums(use.ordering, target.frequencies[p])) - sums.begin());
          for (std::size_t c = 0; c < signs.size(); c++) {
            value[c] = 0.0;
            for (std::size_t s = 0; s < l; s++)
              if (signs[c][s] != 0) value[c] += factor * signs[c][s] * terms[s][position];
          }
          for (std::size_t i = 0; i < target.legs.size(); i++) amputate(value, target, p, i, ((use.composite >> i) & 1) != 0, estimate_of(t));
          double norm = 0.0;
          for (std::size_t c = 0; c < value.size(); c++) {
            target.values[c][p] += value[c];
            norm += std::norm(value[c]);
          }
          target.magnitudes[p] += std::sqrt(norm);
        }
      }
    }

    // Stores the classes in the result.
    void finish() {
      require_all_psfs();
      store([](const Target &target) {
        ClassTable table{{}, ::Eigen::Map<const ::Eigen::MatrixXd>(target.magnitudes.data(), target.rows, target.columns), {}};
        for (std::size_t c = 0; c < target.values.size(); c++) table.components.push_back(target.table(c));
        return table;
      });
    }

    private:
    // Prepares the responses at all partial sums of the frequencies.
    [[nodiscard]] BroadenedResponse make_response(const Broadening &broadening) const {
      std::array<std::set<int>, 2> frequencies; // even, odd
      for (const auto &item : uses_)
        for (const auto &use : item.second)
          for (const auto &n : targets_[use.target].frequencies) {
            const auto sums = partial_sums(use.ordering, n);
            for (std::size_t j = 0; j < use.odd.size(); j++) frequencies[use.odd[j] ? 1 : 0].insert(sums[j]);
          }
      return {broadening, result_.mesh.unit, frequencies[1], frequencies[0]};
    }

    void evaluate_self_energies(const Broadening &broadening) {
      const auto numbers = particle_frequencies();
      std::vector<double> omega;
      for (const int n : numbers) omega.push_back(n * result_.mesh.unit);
      for (std::size_t s = 0; s < both_spins.size(); s++)
        for (std::size_t e = 0; e < estimates_; e++) {
          SpectrumList spectra;
          for (std::size_t kind = 0; kind < 4; kind++) spectra.push_back(&spectra_.fermionic(s, kind, e));
          const auto values = keldysh_values(spectra, omega, broadening, spectra_.options().jobs);
          std::size_t i     = 0;
          for (const int n : numbers) {
            const auto sigma =
               estimate_self_energy(values[0][i].value, values[1][i].value, values[2][i].value, values[3][i].value, spectra_.hartree(s, e));
            condition_G_ = std::max(condition_G_, values[0][i].condition);
            self_energies_[s][n].push_back({sigma.left, sigma.right});
            i++;
          }
        }
    }

    // Multiplies the Keldysh index of the i-th leg by X for q and by -Sigma for d. The value has the bits of the indices in the order of the
    // operators, those of the legs last.
    void amputate(std::vector<Complex> &value, const Target &target, const std::size_t point, const std::size_t i, const bool composite,
                  const std::size_t estimate) const {
      const std::size_t stride = std::size_t{1} << (target.legs.size() - 1 - i);
      if (composite) {
        for (std::size_t c = 0; c < value.size(); c++)
          if ((c & stride) == 0) std::swap(value[c], value[c + stride]);
        return;
      }
      const auto leg    = target.legs[i];
      const auto spin   = static_cast<std::size_t>(spin_configurations[target.configuration][leg]);
      const auto &sigma = self_energies_[spin].at(particle_frequency(leg, target.leg_frequency(point, i)))[estimate][leg % 2];
      // Element (k, k') of the matrix for the left, and (k', k) for the right multiplication
      const Complex a11 = -sigma(0, 0), a22 = -sigma(1, 1), a12 = leg % 2 == 0 ? -sigma(0, 1) : -sigma(1, 0),
                    a21 = leg % 2 == 0 ? -sigma(1, 0) : -sigma(0, 1);
      for (std::size_t c = 0; c < value.size(); c++)
        if ((c & stride) == 0) {
          const Complex first = value[c], second = value[c + stride];
          value[c]          = detail::product(a11, first) + detail::product(a12, second);
          value[c + stride] = detail::product(a21, first) + detail::product(a22, second);
        }
    }

    BroadenedResponse response_;
    std::optional<mpnrg::LogGrid> grid_;                                            // only for binned PSFs
    std::array<std::map<int, std::vector<std::array<Block, 2>>>, 2> self_energies_; // [spin][frequency][estimate] -> Sigma_L, Sigma_R
  };

  // Adds the classes with PSFs of up to 'rank' operators to a result of evaluate_keldysh() with the same broadening.
  inline void add_four_point_classes(FormalismResult &result, const PsfSet &set, const Spectra &spectra, const PsfSource &source, const int rank,
                                     const Broadening &broadening) {
    KeldyshClasses classes(set, spectra, result, rank, broadening);
    source([&classes](const double z, const PsfEntry &entry) {
      if (classes.needs(entry.operators)) classes.add(z, entry);
    });
    classes.finish();
    result.condition_G = classes.condition_G();
  }

} // namespace NRG::Mpvertex

#endif
