// four_point.hpp - the vertex classes K_2, K_2' and the core on Matsubara frequencies, from PSFs of three and four operators. The part that does
// not depend on the formalism is also the basis of four_point_keldysh.hpp.
//
// Lihm et al., arXiv:2310.12098, Eqs. (118), (131), (132) and (139). In each class every external leg i is amputated by the combination
//   (correlator with q_i) - Sigma_i (correlator with d_i),
// with the self-energy Sigma_L for the legs 1 and 3, and Sigma_R for 2 and 4, as proposed after Eq. (141). Its frequency is omega_i for the
// legs 1 and 3, which annihilate a particle, and -omega_i for 2 and 4.
//
// The PSFs are used one at a time and in any order. Each is needed once, and its contribution is added to the classes at once.

#ifndef _nrg_mpvertex_four_point_hpp_
#define _nrg_mpvertex_four_point_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <numbers>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "evaluation.hpp"
#include "multipoint.hpp"

namespace NRG::Mpvertex {

  // The classes to calculate, the PSFs that they need, and the bookkeeping of the PSFs that have been added.
  class FourPointTargets {
    public:
    // The PSFs of more than two operators that add() expects for each z.
    [[nodiscard]] bool needs(const OperatorNames &names) const { return uses_.contains(names); }

    // The largest condition number of G at the frequencies of the legs. The self-energies in the amputation are divided by G.
    [[nodiscard]] double condition_G() const { return condition_G_; }

    protected:
    // K_2^r, K_2'^r, or the core at one transfer frequency, for one spin configuration.
    struct Target {
      std::size_t configuration;
      std::vector<std::size_t> legs; // positions of the amputated legs: two for K_2, four for the core
      double sign = 1.0;
      std::array<std::size_t, 2> contact{}; // positions of the legs in the contact of K_2
      Channel channel      = Channel::t;    // of K_2
      bool primed          = false;
      std::size_t transfer = 0; // of the core, position in the mesh

      ::Eigen::Index rows = 0, columns = 0;          // of the tables below, in the order of Eigen
      std::vector<std::array<int, 4>> frequencies{}; // of the operators of the correlator: contact and two legs, or four legs
      std::vector<std::vector<Complex>> values{};    // [Keldysh component or 0][point]
      std::vector<double> magnitudes{};              // sums of the absolute values of the terms

      [[nodiscard]] bool is_core() const { return legs.size() == 4; }
      // Frequency of the i-th amputated leg.
      [[nodiscard]] int leg_frequency(const std::size_t point, const std::size_t i) const { return frequencies[point][is_core() ? i : i + 1]; }
      [[nodiscard]] ::Eigen::MatrixXcd table(const std::size_t component) const {
        return ::Eigen::Map<const ::Eigen::MatrixXcd>(values[component].data(), rows, columns);
      }
    };

    struct Use {
      std::size_t target;
      unsigned composite;
      Ordering ordering;
      std::vector<bool> odd; // parities of the first 1, 2, ... operators of the ordering
    };

    // The mesh and the spin components are those of 'result', to which finish() adds the classes. All arguments must exist until then.
    FourPointTargets(const PsfSet &set, const Spectra &spectra, FormalismResult &result, const int rank)
       : set_(set), spectra_(spectra), result_(result), rank_(rank), estimates_(spectra.estimates()) {
      if (!result.has_vertex()) throw std::invalid_argument("There are no frequencies for the vertex.");
      if (rank < 3 || rank > largest_rank) throw std::invalid_argument("K_2 and the core need PSFs of three and four operators.");
      require_psfs(set, required_psfs(rank, result.components));
      for (const auto r : all_channels) result.nu_prime[static_cast<std::size_t>(r)] = nu_prime_frequencies(r, result.mesh);
      for (const auto c : result.components) {
        for (const auto r : all_channels)
          for (const bool primed : {false, true}) add_k2(c, r, primed);
        if (rank >= 4)
          for (std::size_t w = 0; w < result.mesh.transfer.size(); w++) add_core(c, w);
      }
    }

    // Registers a PSF and returns the position of its z. Each PSF is used once.
    std::size_t begin_psf(const double z, const PsfEntry &entry) {
      const auto twist = std::find_if(set_.twists.begin(), set_.twists.end(), [z](const Twist &t) { return std::abs(t.z - z) <= same_z; });
      if (twist == set_.twists.end() || !needs(entry.operators)) throw std::invalid_argument("This PSF is not needed.");
      const auto t = static_cast<std::size_t>(twist - set_.twists.begin());
      if (entry.connected && entry.operators.size() != 3)
        throw std::runtime_error(
           fmt::format("The PSF of ({}) is marked as connected; the disconnected part of PSFs of four operators must not be subtracted.",
                       fmt::join(entry.operators, " ")));
      if (!added_.insert({t, entry.operators}).second)
        throw std::invalid_argument(fmt::format("The PSF of ({}) is used twice.", fmt::join(entry.operators, " ")));
      for (const auto &use : uses_.at(entry.operators)) {
        const auto [it, first] = connected_.try_emplace({t, use.target}, entry.connected);
        if (!first && it->second != entry.connected)
          throw std::runtime_error(fmt::format("For z={}, the PSF of ({}) is {}marked as connected, unlike other PSFs of the same correlator.", z,
                                               fmt::join(entry.operators, " "), entry.connected ? "" : "not "));
      }
      return t;
    }

    // Whether the PSFs of a target for one z are without their disconnected parts: the solver writes those of three operators so.
    [[nodiscard]] bool is_connected(const std::size_t twist, const std::size_t target) const {
      const auto it = connected_.find({twist, target});
      return it != connected_.end() && it->second;
    }

    // The partial sums of the frequencies of an ordering at all points of the targets, sorted and without repetitions. Different correlators, e.g.
    // with exchanged legs, need the same PSF at the same frequencies.
    [[nodiscard]] std::vector<PartialSums> all_partial_sums(const std::vector<Use> &uses) const {
      std::vector<PartialSums> sums;
      for (const auto &u : uses)
        for (const auto &frequencies : targets_[u.target].frequencies) sums.push_back(partial_sums(u.ordering, frequencies));
      std::sort(sums.begin(), sums.end());
      sums.erase(std::unique(sums.begin(), sums.end()), sums.end());
      return sums;
    }

    // Weight of each z in the average, and the self-energy for its amputation
    [[nodiscard]] double twist_weight() const { return 1.0 / static_cast<double>(set_.twists.size()); }
    [[nodiscard]] std::size_t estimate_of(const std::size_t twist) const { return estimates_ == 1 ? 0 : twist; }

    void require_all_psfs() const {
      for (const auto &item : uses_)
        for (std::size_t t = 0; t < set_.twists.size(); t++)
          if (!added_.contains({t, item.first}))
            throw std::runtime_error(fmt::format("The PSF of ({}) for z={} has not been evaluated.", fmt::join(item.first, " "), set_.twists[t].z));
    }

    // Stores the classes in the result. make_table(target) returns the ClassTable of a target.
    template <typename F> void store(F &&make_table) {
      result_.rank = rank_;
      if (rank_ >= 4) result_.core.resize(result_.mesh.transfer.size());
      for (const auto &target : targets_) {
        if (target.is_core())
          result_.core[target.transfer][target.configuration] = make_table(target);
        else
          result_.k2[{target.channel, target.configuration}][target.primed ? 1 : 0] = make_table(target);
      }
    }

    [[nodiscard]] static PartialSums partial_sums(const Ordering &ordering, const std::array<int, 4> &frequencies) {
      PartialSums n{};
      int sum = 0;
      for (std::size_t i = 0; i + 1 < ordering.positions.size(); i++) n[i] = sum += frequencies[ordering.positions[i]];
      return n;
    }

    // Frequency that the self-energy and the Green function of a leg have.
    [[nodiscard]] static int particle_frequency(const std::size_t leg, const int n) { return leg % 2 == 0 ? n : -n; }

    // The arguments of the self-energies of all legs, in increasing order
    [[nodiscard]] std::set<int> particle_frequencies() const {
      std::set<int> numbers;
      for (const auto &target : targets_)
        for (std::size_t p = 0; p < target.frequencies.size(); p++)
          for (std::size_t i = 0; i < target.legs.size(); i++) numbers.insert(particle_frequency(target.legs[i], target.leg_frequency(p, i)));
      return numbers;
    }

    const PsfSet &set_;
    const Spectra &spectra_;
    FormalismResult &result_;
    int rank_;
    std::size_t estimates_; // 1, or the number of z for Merge::per_z
    double condition_G_ = 1.0;
    std::vector<Target> targets_;
    std::map<OperatorNames, std::vector<Use>> uses_;

    private:
    // Adds a target for the frequencies in the rows and columns, and the orderings of its correlators.
    template <typename F, typename G>
    void add_target(Target target, const std::vector<int> &rows, const std::vector<int> &columns, F &&frequencies, G &&correlator) {
      target.rows    = static_cast<::Eigen::Index>(rows.size());
      target.columns = static_cast<::Eigen::Index>(columns.size());
      for (const int column : columns)
        for (const int row : rows) target.frequencies.push_back(frequencies(row, column));
      const std::size_t components = !result_.keldysh ? 1 : target.is_core() ? 16 : 8;
      target.values.assign(components, std::vector<Complex>(target.frequencies.size()));
      target.magnitudes.assign(target.frequencies.size(), 0.0);
      for (unsigned composite = 0; composite < 1u << target.legs.size(); composite++) {
        const Correlator operators = correlator(composite);
        for (auto &ordering : orderings(operators)) {
          const auto names = ordering.operators;
          auto odd         = partial_parities(operators, ordering.positions);
          uses_[names].push_back({targets_.size(), composite, std::move(ordering), std::move(odd)});
        }
      }
      targets_.push_back(std::move(target));
    }

    void add_k2(const std::size_t configuration, const Channel r, const bool primed) {
      const auto &spins = spin_configurations[configuration];
      const auto k2     = k2_correlator(r, primed);
      if (k2_operators(k2, spins, 0).empty()) return;
      const auto index = static_cast<std::size_t>(r);
      add_target(
         {configuration, {k2.legs[0], k2.legs[1]}, k2.sign, k2.contact, r, primed}, primed ? result_.nu_prime[index] : result_.mesh.fermionic,
         result_.transfer[index],
         [r, &k2](const int nu, const int omega) { // the legs of K_2 do not depend on nu', and those of K_2' not on nu
           const auto n = leg_frequencies(r, nu, nu, omega);
           return std::array<int, 4>{n[k2.contact[0]] + n[k2.contact[1]], n[k2.legs[0]], n[k2.legs[1]], 0};
         },
         [&k2, &spins](const unsigned composite) { return k2_operators(k2, spins, composite); });
    }

    void add_core(const std::size_t configuration, const std::size_t transfer) {
      const auto &mesh = result_.mesh;
      Target target{configuration, {0, 1, 2, 3}};
      target.transfer = transfer;
      add_target(
         std::move(target), mesh.fermionic, mesh.fermionic_prime,
         [&mesh, omega = mesh.transfer[transfer]](const int nu, const int nu_prime) { return leg_frequencies(mesh.channel, nu, nu_prime, omega); },
         [&spins = spin_configurations[configuration]](const unsigned composite) { return core_operators(spins, composite); });
    }

    std::set<std::pair<std::size_t, OperatorNames>> added_;       // position of z, operators
    std::map<std::pair<std::size_t, std::size_t>, bool> connected_; // [position of z, target]: PSFs marked as connected
  };

  class FourPointClasses : public FourPointTargets {
    public:
    FourPointClasses(const PsfSet &set, const Spectra &spectra, FormalismResult &result, const int rank)
       : FourPointTargets(set, spectra, result, rank) {
      if (result.keldysh) throw std::invalid_argument("The Keldysh formalism needs KeldyshClasses.");
      evaluate_two_point_functions();
    }

    void add(const double z, const PsfEntry &entry) {
      const auto t = begin_psf(z, entry);
      if (entry.peaks() == 0) return;
      const auto &uses  = uses_.at(entry.operators);
      const auto sums   = all_partial_sums(uses);
      const auto values = matsubara_terms(entry, sums, spectra_.T(), spectra_.options().jobs);
      for (const auto &use : uses) {
        auto &target = targets_[use.target];
        for (std::size_t p = 0; p < target.frequencies.size(); p++) {
          const auto position = std::lower_bound(sums.begin(), sums.end(), partial_sums(use.ordering, target.frequencies[p])) - sums.begin();
          add_term(target, p,
                   twist_weight() * use.ordering.sign * amputation(target, p, use.composite, estimate_of(t))
                      * values[static_cast<std::size_t>(position)]);
        }
      }
    }

    // Subtracts the disconnected parts and stores the classes in the result.
    void finish() {
      require_all_psfs();
      subtract_disconnected();
      store([](const Target &target) {
        return ClassTable{target.table(0), ::Eigen::Map<const ::Eigen::MatrixXd>(target.magnitudes.data(), target.rows, target.columns), {}};
      });
    }

    private:
    static void add_term(Target &target, const std::size_t point, const Complex term) {
      target.values[0][point] += term;
      target.magnitudes[point] += std::abs(term);
    }

    void evaluate_two_point_functions() {
      const auto numbers = particle_frequencies();
      const auto value = [this](const TwoPointSpectrum &spectrum, const int n) { return evaluate_at(spectrum, Complex(0.0, n * result_.mesh.unit)); };
      for (std::size_t s = 0; s < both_spins.size(); s++) {
        for (const int n : numbers)
          for (std::size_t e = 0; e < estimates_; e++) {
            const auto G        = value(spectra_.fermionic(s, 0, e), n);
            condition_G_        = std::max(condition_G_, G.condition);
            const auto quotient = [&, spin = s](const std::size_t kind) {
              return value(spectra_.fermionic(spin, kind, e), n).value(0, 0) / G.value(0, 0);
            };
            self_energies_[s][n].push_back({quotient(1), quotient(2)});
          }
        const auto c = self_energy_correlators(both_spins[s]);
        for (const auto &twist : set_.twists) {
          std::vector<TwoPointSpectrum> spectra;
          for (const auto &correlator : {c.G, c.F_L, c.F_R, c.I}) spectra.push_back(two_point_spectrum(twist, correlator));
          for (const int n : numbers) {
            auto &values = pairs_[s][n].emplace_back();
            for (std::size_t kind = 0; kind < 4; kind++) values[kind] = value(spectra[kind], n).value(0, 0);
          }
        }
      }
    }

    // Factor of the correlator with q at the legs in 'composite' and d at the others: 1 for q and -Sigma for d.
    [[nodiscard]] Complex amputation(const std::size_t leg, const Spin spin, const int n, const bool composite, const std::size_t estimate) const {
      if (composite) return 1.0;
      return -self_energies_[static_cast<std::size_t>(spin)].at(particle_frequency(leg, n))[estimate][leg % 2];
    }
    [[nodiscard]] Complex amputation(const Target &target, const std::size_t point, const unsigned composite, const std::size_t estimate) const {
      Complex factor = target.sign;
      for (std::size_t i = 0; i < target.legs.size(); i++) {
        const auto leg = target.legs[i];
        factor *= amputation(leg, spin_configurations[target.configuration][leg], target.leg_frequency(point, i), (composite >> i) & 1, estimate);
      }
      return factor;
    }

    // The sum over q and d at two legs of the two-point correlator G[O_a, O^dag_c], with the factors of the amputation. a is 1 or 3, c is 2 or 4,
    // and n the frequency of a.
    [[nodiscard]] Complex amputated_pair(const std::size_t a, const std::size_t c, const Spin spin, const int n, const std::size_t twist) const {
      const auto estimate = estimates_ == 1 ? 0 : twist;
      const auto &values  = pairs_[static_cast<std::size_t>(spin)].at(n)[twist];
      Complex sum         = 0.0;
      for (const bool q_a : {false, true})
        for (const bool q_c : {false, true})
          sum += amputation(a, spin, n, q_a, estimate) * amputation(c, spin, -n, q_c, estimate) * values[(q_a ? 1 : 0) + (q_c ? 2 : 0)];
      return sum;
    }

    // Disconnected parts of the time-ordered correlators, with (-1)^(l-1) from the definition of a correlator of l operators:
    //   G[d_1, d^dag_2, d_3, d^dag_4]:  -beta delta(omega_12) G_12 G_34 + beta delta(omega_14) G_14 G_32,
    //   G[C, d_a, d^dag_c]:             -beta delta(omega_C) <C> G_ac,   and with the opposite sign for G[C, d^dag_c, d_a].
    // They are those of each z, but contain the same self-energies as the total correlators. PSFs that are marked as connected do not
    // contain the second one.
    void subtract_disconnected() {
      const double beta = 1.0 / spectra_.T(), weight = 1.0 / static_cast<double>(set_.twists.size());
      for (std::size_t index = 0; index < targets_.size(); index++) {
        auto &target      = targets_[index];
        const auto &spins = spin_configurations[target.configuration];
        for (std::size_t p = 0; p < target.frequencies.size(); p++) {
          const auto &n = target.frequencies[p];
          for (std::size_t t = 0; t < set_.twists.size(); t++) {
            if (target.is_core()) {
              if (n[0] + n[1] == 0 && spins[0] == spins[1])
                add_term(target, p, weight * beta * amputated_pair(0, 1, spins[0], n[0], t) * amputated_pair(2, 3, spins[2], n[2], t));
              if (n[0] + n[3] == 0 && spins[0] == spins[3])
                add_term(target, p, -weight * beta * amputated_pair(0, 3, spins[0], n[0], t) * amputated_pair(2, 1, spins[2], n[2], t));
            } else if (n[0] == 0 && !is_connected(t, index)) {
              const auto contact = contact_id(vertex_leg(spins, target.contact[0]), vertex_leg(spins, target.contact[1]));
              if (!has_expectation_value(contact)) continue;
              const bool ordered = target.legs[0] % 2 == 0; // the operator d precedes d^dag
              const auto a = target.legs[ordered ? 0 : 1], c = target.legs[ordered ? 1 : 0];
              const auto disconnected = set_.twists[t].expectation_value(contact) * amputated_pair(a, c, spins[a], n[ordered ? 1 : 2], t);
              add_term(target, p, (ordered ? 1.0 : -1.0) * target.sign * weight * beta * disconnected);
            }
          }
        }
      }
    }

    std::array<std::map<int, std::vector<std::array<Complex, 2>>>, 2> self_energies_; // [spin][frequency][estimate] -> Sigma_L, Sigma_R
    std::array<std::map<int, std::vector<std::array<Complex, 4>>>, 2> pairs_;         // [spin][frequency][z] -> G, F_L, F_R, I
  };

  // Calls its argument with each PSF of more than two operators, and with its z.
  using PsfSource = std::function<void(const std::function<void(double z, const PsfEntry &entry)> &)>;

  // Adds the classes with PSFs of up to 'rank' operators to a result of evaluate_matsubara(), for its spin components. PSFs that are not needed
  // are skipped.
  inline void add_four_point_classes(FormalismResult &result, const PsfSet &set, const Spectra &spectra, const PsfSource &source, const int rank) {
    FourPointClasses classes(set, spectra, result, rank);
    source([&classes](const double z, const PsfEntry &entry) {
      if (classes.needs(entry.operators)) classes.add(z, entry);
    });
    classes.finish();
    result.condition_G = classes.condition_G();
  }

} // namespace NRG::Mpvertex

#endif
