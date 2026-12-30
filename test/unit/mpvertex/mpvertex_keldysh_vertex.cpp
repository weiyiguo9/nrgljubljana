// Keldysh correlators of three and four operators and the vertex classes on real frequencies.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../../../tools/nrg-mpvertex/four_point_keldysh.hpp"
#include "small_siam.hpp"

namespace {
  using namespace NRG::Mpvertex;
  using NRG::mpnrg::LogGrid;
  using SmallSiam::Matrix;
  using SmallSiam::Solution;

  constexpr std::size_t uuuu = 0, uudd = 2; // positions in spin_configurations

  Broadening lorentzian(const double gamma) { return {Broadening::Kernel::lorentzian, 0.0, gamma}; }

  // A Keldysh component from its definition in time, without PSFs and retarded kernels. An operator on the forward (backward) branch multiplies
  // the density matrix from the left (right); the index k = 1 (2) is the difference (sum) of both, divided by sqrt(2). The operators act in the
  // order of the times. Between two of them the matrix evolves with H, and the correlator is damped by exp(-gamma sum_i (t_max - t_i)).
  Complex from_time_evolution(const Solution &solution, const Correlator &ops, const std::vector<double> &omega, const std::vector<int> &k,
                              const double gamma) {
    const auto l  = ops.size();
    const auto &E = solution.energies();
    std::vector<std::size_t> order(l); // from the latest to the earliest operator
    std::iota(order.begin(), order.end(), std::size_t{0});
    Complex sum = 0.0;
    do {
      double sign = 1.0;
      for (std::size_t i = 0; i < l; i++)
        for (std::size_t j = 0; j < i; j++)
          if (order[j] > order[i] && ops[order[i]].odd && ops[order[j]].odd) sign = -sign;
      Matrix x      = solution.rho().cast<Complex>().matrix().asDiagonal();
      bool x_is_odd = false;
      for (std::size_t m = l; m-- > 0;) {
        const auto &op        = ops[order[m]];
        const Matrix &matrix  = solution.op(op.name);
        const double backward = op.odd && !x_is_odd ? -1.0 : 1.0; // the later operators that this one passes on the contour
        x                     = Matrix((matrix * x + (k[order[m]] == 1 ? -1.0 : 1.0) * backward * x * matrix) / std::sqrt(2.0));
        x_is_odd              = x_is_odd != op.odd;
        if (m == 0) break;
        Complex z(0.0, static_cast<double>(l - m) * gamma);
        for (std::size_t j = 0; j < m; j++) z += omega[order[j]];
        for (Eigen::Index a = 0; a < E.size(); a++)
          for (Eigen::Index b = 0; b < E.size(); b++) x(a, b) /= z - (E(a) - E(b));
      }
      sum += sign * x.trace();
    } while (std::next_permutation(order.begin(), order.end()));
    return sum;
  }

  std::vector<int> indices_of(const std::size_t component, const std::size_t l) {
    std::vector<int> k;
    for (std::size_t i = 0; i < l; i++) k.push_back(1 + static_cast<int>((component >> (l - 1 - i)) & 1));
    return k;
  }

  TEST(KeldyshCorrelators, EqualTheTimeEvolution) {
    const Operator d{"d_up", true}, ddag{"ddag_up", true}, qdag{"qdag_up", true}, e{"d_down", true}, edag{"ddag_down", true}, q{"q_down", true};
    const auto contact = [](const Leg &a, const Leg &b) { return Operator{contact_id(a, b), false}; };
    const Leg up{Spin::up, false}, updag{Spin::up, true}, down{Spin::down, false}, downdag{Spin::down, true};
    const std::vector<std::pair<Correlator, std::vector<std::vector<double>>>> cases{
       {{d, qdag}, {{0.3, -0.3}, {-0.1, 0.1}}},
       {{contact(up, updag), contact(down, downdag)}, {{0.0, 0.0}, {0.2, -0.2}}},
       {{contact(up, updag), e, edag}, {{0.0, 0.2, -0.2}, {0.3, -0.1, -0.2}}},
       {{contact(up, downdag), e, ddag}, {{0.13, -0.1, -0.03}}},
       {{contact(up, down), edag, qdag}, {{-0.4, 0.3, 0.1}}},
       {{d, ddag, e, edag}, {{0.2, -0.2, 0.5, -0.5}, {0.31, -0.12, 0.07, -0.26}}},
       {{q, ddag, d, edag}, {{0.2, -0.3, 0.3, -0.2}, {-0.31, 0.12, 0.11, 0.08}}},
    };
    for (const auto &model : {SmallSiam::generic_model(0.4, 0.2, false, 1), SmallSiam::generic_model(0.7, 0.1)}) {
      const Solution solution(model);
      for (const auto &[ops, omega] : cases) {
        if (ops.size() == 4 && solution.energies().size() > 16) continue; // slow
        for (const double gamma : {0.2, 0.01}) {
          const auto result = keldysh_correlator(ops, [&](const OperatorNames &names) { return solution.psf_entry(names); }, omega, gamma);
          double scale = 0.0, difference = 0.0;
          for (std::size_t c = 0; c < result.size(); c++)
            for (std::size_t i = 0; i < omega.size(); i++) {
              const auto expected = from_time_evolution(solution, ops, omega[i], indices_of(c, ops.size()), gamma);
              scale               = std::max(scale, std::abs(expected));
              difference          = std::max(difference, std::abs(result[c][i] - expected));
              if (c == 0) { EXPECT_EQ(result[c][i], 0.0); } // causality: 1...1
            }
          EXPECT_GT(scale, 1e-3);
          EXPECT_LT(difference, 1e-10 * scale) << ops[0].name << ' ' << ops.size() << ' ' << gamma;
        }
      }
    }
  }

  // With broadening, two operators give the same as the evaluation of the self-energies and K_1.
  TEST(KeldyshCorrelators, TwoOperators) {
    const double unit = 0.03;
    const Solution solution(SmallSiam::generic_model(0.4, 0.05));
    const std::vector<int> n{-7, -1, 0, 2, 9};
    std::vector<double> omega;
    for (const int i : n) omega.push_back(i * unit);
    const auto flip = contact_id({Spin::up, false}, {Spin::down, true}), flop = contact_id({Spin::down, false}, {Spin::up, true});
    for (const auto &ops : {Correlator{{"d_up", true}, {"qdag_up", true}}, Correlator{{flip, false}, {flop, false}}}) {
      const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.025};
      const auto file     = solution.psf_file({{ops[0].name, ops[1].name}, {ops[1].name, ops[0].name}});
      const auto set      = merge_psf_files({{"file", file}});
      const auto spectrum = two_point_spectrum(set.twists[0], ops);
      const auto expected = keldysh_values({&spectrum}, omega, broadening)[0];
      std::vector<std::vector<Complex>> result(4, std::vector<Complex>(n.size()));
      for (const auto &ordering : orderings(ops)) {
        std::set<int> all;
        std::vector<PartialSums> sums;
        for (const int i : n) {
          sums.push_back({ordering.positions[0] == 0 ? i : -i, 0, 0});
          all.insert(sums.back()[0]);
        }
        BroadenedResponse response(broadening, unit, all, all);
        const auto terms = keldysh_terms(solution.psf_entry(ordering.operators), partial_parities(ops, ordering.positions), sums, response);
        const auto signs = retarded_signs(ordering.positions);
        for (std::size_t c = 0; c < 4; c++)
          for (std::size_t s = 0; s < 2; s++)
            for (std::size_t i = 0; i < n.size(); i++) result[c][i] += keldysh_prefactor(2) * ordering.sign * signs[c][s] * terms[s][i];
      }
      for (std::size_t c = 0; c < 4; c++)
        for (std::size_t i = 0; i < n.size(); i++)
          EXPECT_LT(std::abs(result[c][i] - expected[i].value(static_cast<Eigen::Index>(c / 2), static_cast<Eigen::Index>(c % 2))), 1e-12)
             << c << ' ' << n[i];
    }
  }

  // The nested sums against the sum over all peaks, for real and complex weights, many frequencies, and peaks in any order.
  TEST(KeldyshCorrelators, NestedSums) {
    const double unit = 0.1;
    const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.05};
    for (const std::size_t axes : {1, 2, 3})
      for (const bool complex : {false, true}) {
        PsfEntry sorted;
        sorted.operators.assign(axes + 1, "d_up");
        std::vector<std::vector<double>> peaks;
        for (int i = 0; i < 60; i++) peaks.push_back({0.2 * (i % 5 - 2), 0.3 * ((i / 5) % 4 - 1), 0.25 * (i / 20 - 1)});
        std::sort(peaks.begin(), peaks.end());
        const auto fill = [&](PsfEntry &entry) {
          entry.energies.clear();
          entry.weights.clear();
          for (const auto &peak : peaks) {
            const double phase = 3.1 * peak[0] + 5.3 * peak[1] + 7.7 * peak[2];
            entry.energies.insert(entry.energies.end(), peak.begin(), peak.begin() + static_cast<std::ptrdiff_t>(axes));
            entry.weights.emplace_back(std::cos(phase), complex ? std::sin(phase) : 0.0);
          }
        };
        fill(sorted);
        auto other = sorted;
        std::reverse(peaks.begin(), peaks.end());
        std::swap(peaks[3], peaks[41]);
        fill(other);
        std::vector<PartialSums> sums;
        std::set<int> all;
        for (int a = -3; a <= 3; a++)
          for (int b = -4; b <= 4; b++)
            for (int c = -3; c <= 3; c++) sums.push_back({(a * 5) % 7, axes > 1 ? b : 0, axes > 2 ? c : 0});
        for (int i = -7; i <= 7; i++) all.insert(i);
        const std::vector<bool> odd = axes == 1 ? std::vector<bool>{true} :
           axes == 2                            ? std::vector<bool>{false, true} :
                                                  std::vector<bool>{true, false, true};
        BroadenedResponse response(broadening, unit, all, all);
        const auto one = keldysh_terms(sorted, odd, sums, response, 1), three = keldysh_terms(sorted, odd, sums, response, 3),
                   reordered = keldysh_terms(other, odd, sums, response, 2);
        EXPECT_EQ(one, three);
        const BroadenedResolvent even_axis(1, broadening), odd_axis(-1, broadening);
        for (std::size_t s = 0; s <= axes; s++)
          for (std::size_t i = 0; i < sums.size(); i += 13) {
            Complex expected = 0.0;
            for (std::size_t k = 0; k < sorted.peaks(); k++) {
              Complex term = sorted.weights[k];
              for (std::size_t j = 0; j < axes; j++) {
                const auto r = (odd[j] ? odd_axis : even_axis)(sums[i][j] * unit, sorted.energies[axes * k + j]);
                term *= j < s ? std::conj(r) : r;
              }
              expected += term;
            }
            EXPECT_LT(std::abs(one[s][i] - expected), 1e-11 * (1.0 + std::abs(expected))) << axes << ' ' << s;
            EXPECT_LT(std::abs(reordered[s][i] - expected), 1e-11 * (1.0 + std::abs(expected))) << axes << ' ' << s;
          }
      }
  }

  // sum of |weights| after adding up peaks at equal energies, up to rounding
  double remaining_weight(const PsfEntry &entry) {
    std::map<std::array<long, 3>, Complex> sums;
    const auto axes = entry.axes();
    for (std::size_t k = 0; k < entry.peaks(); k++) {
      std::array<long, 3> key{};
      for (std::size_t j = 0; j < axes; j++) key[j] = std::lround(entry.energies[axes * k + j] * 1e8 + 0.31); // no energy near the end of an interval
      sums[key] += entry.weights[k];
    }
    double total = 0.0;
    for (const auto &item : sums) total += std::abs(item.second);
    return total;
  }

  // Wick's theorem: without interaction in H, PSFs consist of their disconnected part only. The operators q and the contacts are still those of
  // the interaction, so that the contact of two legs with equal spins is U n for the other spin.
  TEST(DisconnectedPart, NoninteractingElectrons) {
    const auto model = SmallSiam::generic_model(0.4, 0.2, true, 1);
    const Solution solution(model,
                            [](const auto &ops) { return Matrix(-0.4 * ops.at(SmallSiam::n_id(Spin::up)) * ops.at(SmallSiam::n_id(Spin::down))); });
    const auto contact = contact_id({Spin::up, false}, {Spin::up, true}); // U n_down
    std::vector<OperatorNames> small{{contact}}, large;
    for (const std::string spin : {"up", "down"}) {
      small.push_back({"d_" + spin, "ddag_" + spin});
      small.push_back({"ddag_" + spin, "d_" + spin});
    }
    for (const auto &ops : {Correlator{{"d_up", true}, {"ddag_up", true}, {"d_down", true}, {"ddag_down", true}},
                            Correlator{{"d_up", true}, {"ddag_up", true}, {"d_up", true}, {"ddag_up", true}},
                            Correlator{{contact, false}, {"d_up", true}, {"ddag_up", true}}})
      for (const auto &ordering : orderings(ops)) large.push_back(ordering.operators);
    const auto set = merge_psf_files({{"file", solution.psf_file(small)}});
    for (const auto &names : large) {
      const auto entry = solution.psf_entry(names);
      EXPECT_GT(remaining_weight(entry), 1e-3);
      EXPECT_LT(remaining_weight(connected_psf(entry, set.twists[0], std::nullopt, 0.0)), 1e-12) << fmt::format("{}", fmt::join(names, " "));
    }
  }

  // On a grid the two parts do not cancel exactly, but the broadened difference decreases with the distance of the grid points.
  TEST(DisconnectedPart, ConvergesWithTheGrid) {
    const double T = 0.05, unit = 0.05;
    const Solution solution(SmallSiam::generic_model(0.0, T, false, 1));
    const std::vector<OperatorNames> small{{"d_up", "ddag_up"}, {"ddag_up", "d_up"}, {"d_down", "ddag_down"}, {"ddag_down", "d_down"}};
    std::vector<double> residual;
    for (const int n_dec : {8, 32}) {
      const LogGrid grid(n_dec, T / 20, 4.0);
      const auto file = SmallSiam::binned(solution.psf_file(small), grid);
      const auto set  = merge_psf_files({{"file", file}});
      double largest = 0.0, size = 0.0;
      for (const auto &ordering : orderings({{"d_up", true}, {"ddag_up", true}, {"d_down", true}, {"ddag_down", true}})) {
        const auto total = SmallSiam::binned(solution.psf_entry(ordering.operators), grid);
        const auto entry = connected_psf(total, set.twists[0], LogGrid(n_dec, T / 20, 100.0), 1e-12);
        const std::set<int> all{-4, -3, -2, -1, 0, 1, 2, 3, 4};
        std::vector<PartialSums> sums;
        for (const int a : all)
          for (const int b : all) sums.push_back({a, 1, b});
        BroadenedResponse response({Broadening::Kernel::log_gaussian, 0.3, 0.5 * T}, unit, all, all);
        const auto connected = keldysh_terms(entry, {true, false, true}, sums, response),
                   complete  = keldysh_terms(total, {true, false, true}, sums, response);
        for (std::size_t s = 0; s < 4; s++)
          for (std::size_t i = 0; i < sums.size(); i++) {
            largest = std::max(largest, std::abs(connected[s][i]));
            size    = std::max(size, std::abs(complete[s][i]));
          }
      }
      residual.push_back(largest / size);
    }
    EXPECT_LT(residual[1], 0.15 * residual[0]) << testing::PrintToString(residual); // 1/16 for the square
    EXPECT_LT(residual[0], 0.1);
    RecordProperty("residual", testing::PrintToString(residual));
  }

  // The vertex on a mesh in lattice units, from exact poles
  struct Evaluated {
    FormalismResult result;
    [[nodiscard]] Complex operator()(const std::size_t w, const std::size_t c, const LegIndices &k, const Eigen::Index i,
                                     const Eigen::Index j) const {
      return VertexSlice(result, w)(c, k)(i, j);
    }
  };

  // 'connected': the PSFs of three operators are passed without their disconnected parts, as the solver writes them.
  Evaluated evaluate_classes(const std::vector<const Solution *> &solutions, const VertexMesh &mesh, const Broadening &broadening,
                             const Components &components, const Merge merge = Merge::averaged, const std::optional<LogGrid> &grid = std::nullopt,
                             const bool connected = false) {
    std::vector<OperatorNames> small, large;
    for (const auto &names : required_psfs(4, components)) (names.size() > 2 ? large : small).push_back(names);
    std::vector<NamedPsfFile> files;
    const auto z = [&](const std::size_t i) { return static_cast<double>(i + 1) / static_cast<double>(solutions.size()); };
    for (std::size_t i = 0; i < solutions.size(); i++) {
      auto file = solutions[i]->psf_file(small, z(i));
      files.push_back({"file", grid ? SmallSiam::binned(std::move(file), *grid) : std::move(file)});
    }
    auto set = merge_psf_files(std::move(files));
    for (auto &twist : set.twists)
      for (const auto &names : large) twist.large_entries[names] = {};
    const Options options{.merge = merge, .jobs = 2, .sum_rule_tolerance = 100.0, .components = components}; // large PSFs without total weights
    const Spectra spectra(set, options);
    Evaluated evaluated{evaluate(spectra, keldysh_evaluator(spectra, broadening), true, {0.0}, {0.0}, mesh)};
    add_four_point_classes(
       evaluated.result, set, spectra,
       [&](const auto &use) {
         for (std::size_t i = 0; i < solutions.size(); i++)
           for (const auto &names : large) {
             auto entry = solutions[i]->psf_entry(names);
             if (connected && names.size() == 3) entry = connected_psf(entry, set.twists[i], std::nullopt, 0.0);
             use(z(i), grid ? SmallSiam::binned(std::move(entry), *grid) : std::move(entry));
           }
       },
       4, broadening);
    return evaluated;
  }

  // The connected correlator of the four operators d divided by the Green functions, which are matrices in the Keldysh indices:
  // G^(k1...k4) = g(omega_1)^(k1 j1) g(omega_3)^(k3 j3) Gamma^(j1...j4) g(-omega_2)^(j2 k2) g(-omega_4)^(j4 k4).
  std::vector<Complex> amputated_directly(const Solution &solution, const SpinConfiguration &spins, const LegFrequencies &n, const double unit,
                                          const Broadening &broadening) {
    std::vector<OperatorNames> small;
    for (const std::string spin : {"up", "down"}) {
      small.push_back({"d_" + spin, "ddag_" + spin});
      small.push_back({"ddag_" + spin, "d_" + spin});
    }
    const auto set = merge_psf_files({{"file", solution.psf_file(small)}});
    Correlator ops;
    for (std::size_t i = 0; i < 4; i++) ops.push_back(leg_operator(vertex_leg(spins, i), false));
    std::vector<Complex> value(16);
    for (const auto &ordering : orderings(ops)) {
      PartialSums sums{};
      std::set<int> all;
      for (std::size_t j = 0; j < 3; j++) {
        sums[j] = (j == 0 ? 0 : sums[j - 1]) + n[ordering.positions[j]];
        all.insert(sums[j]);
      }
      BroadenedResponse response(broadening, unit, all, all);
      const auto entry = connected_psf(solution.psf_entry(ordering.operators), set.twists[0], std::nullopt, 0.0);
      const auto terms = keldysh_terms(entry, partial_parities(ops, ordering.positions), {sums}, response);
      const auto signs = retarded_signs(ordering.positions);
      for (std::size_t c = 0; c < 16; c++)
        for (std::size_t s = 0; s < 4; s++) value[c] += 0.5 * ordering.sign * signs[c][s] * terms[s][0];
    }
    for (std::size_t leg = 0; leg < 4; leg++) {
      const auto spin                = spins[leg] == Spin::up ? std::string("up") : std::string("down");
      const auto spectrum            = two_point_spectrum(set.twists[0], {{"d_" + spin, true}, {"ddag_" + spin, true}});
      const Eigen::Matrix2cd g       = keldysh_values({&spectrum}, {(leg % 2 == 0 ? n[leg] : -n[leg]) * unit}, broadening)[0][0].value;
      const Eigen::Matrix2cd inverse = leg % 2 == 0 ? Eigen::Matrix2cd(g.inverse()) : Eigen::Matrix2cd(g.inverse().transpose());
      std::vector<Complex> next(16);
      const std::size_t stride = std::size_t{8} >> leg;
      for (std::size_t c = 0; c < 16; c++)
        for (const std::size_t other : {c & ~stride, c | stride})
          next[c] += inverse((c & stride) != 0 ? 1 : 0, (other & stride) != 0 ? 1 : 0) * value[other];
      value = next;
    }
    return value;
  }

  // The equation of motion behind the improved estimators holds for the exact functions, i.e. for a width gamma -> 0. At frequencies of the legs
  // away from the poles of the Green function the deviation is of the order gamma. The bosonic frequencies omega_t, omega_p or omega_a are zero
  // for some of the points, where the correlators contain delta functions, i.e. peaks of the height 1/gamma, in the components with more than one
  // index k = 2.
  TEST(KeldyshVertex, EqualsTheAmputatedCorrelator) {
    const double unit = 0.0137;
    for (const auto &model : {SmallSiam::generic_model(0.4, 0.1, true, 1), SmallSiam::generic_model(0.6, 0.3, false, 0)}) {
      const Solution solution(model);
      std::vector<double> deviation;
      double resonant = 0.0, regular = 0.0; // the largest components with an even and an odd number of indices k = 2
      for (const double gamma : {1e-6, 1e-7}) {
        const VertexMesh mesh{Channel::t, {-9, 5}, {-5, 5, 13}, {0, 4}, unit};
        const auto vertex = evaluate_classes({&solution}, mesh, lorentzian(gamma), all_components);
        double largest    = 0.0;
        for (const auto c : all_components)
          for (std::size_t w = 0; w < mesh.transfer.size(); w++)
            for (std::size_t i = 0; i < mesh.fermionic.size(); i++)
              for (std::size_t j = 0; j < mesh.fermionic_prime.size(); j++) {
                const auto n        = leg_frequencies(Channel::t, mesh.fermionic[i], mesh.fermionic_prime[j], mesh.transfer[w]);
                const auto expected = amputated_directly(solution, spin_configurations[c], n, unit, lorentzian(gamma));
                double scale        = model.U; // the vertex for equal spins vanishes at some points
                for (const auto &x : expected) scale = std::max(scale, std::abs(x));
                for (const auto &k : vertex_components(true)) {
                  const auto component = core_component(k);
                  const auto value     = vertex(w, c, k, static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                  largest              = std::max(largest, std::abs(value - expected[component]) / scale);
                  auto &size           = (k[0] + k[1] + k[2] + k[3]) % 2 == 0 ? resonant : regular;
                  size                 = std::max(size, std::abs(value));
                }
              }
        deviation.push_back(largest);
      }
      EXPECT_GT(resonant, 1e4 * regular);
      EXPECT_GT(regular, 0.1);
      EXPECT_LT(deviation[1], 2e-3) << testing::PrintToString(deviation);
      EXPECT_NEAR(deviation[0] / deviation[1], 10.0, 0.1);
      RecordProperty("deviation", testing::PrintToString(deviation));
    }
  }

  // The correlator of the given operators at one point with broadening, with the connected PSFs of 'solution'
  Eigen::VectorXcd connected_correlator(const Solution &solution, const Twist &twist, const Correlator &ops, const std::vector<int> &n,
                                        const double unit, const Broadening &broadening) {
    const auto l            = ops.size();
    Eigen::VectorXcd result = Eigen::VectorXcd::Zero(Eigen::Index{1} << l);
    for (const auto &ordering : orderings(ops)) {
      PartialSums sums{};
      std::set<int> all;
      for (std::size_t j = 0; j + 1 < l; j++) {
        sums[j] = (j == 0 ? 0 : sums[j - 1]) + n[ordering.positions[j]];
        all.insert(sums[j]);
      }
      BroadenedResponse response(broadening, unit, all, all);
      const auto entry = connected_psf(solution.psf_entry(ordering.operators), twist, std::nullopt, 0.0);
      const auto terms = keldysh_terms(entry, partial_parities(ops, ordering.positions), {sums}, response);
      const auto signs = retarded_signs(ordering.positions);
      for (std::size_t c = 0; c < signs.size(); c++)
        for (std::size_t s = 0; s < l; s++) result(static_cast<Eigen::Index>(c)) += keldysh_prefactor(l) * ordering.sign * signs[c][s] * terms[s][0];
    }
    return result;
  }

  Eigen::MatrixXcd kronecker(const Eigen::MatrixXcd &a, const Eigen::MatrixXcd &b) {
    Eigen::MatrixXcd result(a.rows() * b.rows(), a.cols() * b.cols());
    for (Eigen::Index i = 0; i < a.rows(); i++)
      for (Eigen::Index j = 0; j < a.cols(); j++) result.block(i * b.rows(), j * b.cols(), b.rows(), b.cols()) = a(i, j) * b;
    return result;
  }

  // The amputation of Eq. (102) and the contact index of Eq. (72), written out as matrices, at a finite width. All components of the self-energies
  // contribute, also Sigma^K, which vanishes in the limit of the preceding test.
  TEST(KeldyshVertex, AmputationMatrices) {
    const auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution solution(model);
    const double unit = 0.03;
    const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.02};
    const VertexMesh mesh{Channel::t, {-7}, {3}, {2}, unit};
    const auto result = evaluate_classes({&solution}, mesh, broadening, {uuuu, uudd}).result;
    const auto n      = leg_frequencies(Channel::t, -7, 3, 2);
    std::vector<OperatorNames> small;
    for (const auto &names : required_psfs(2))
      if (names.size() <= 2) small.push_back(names);
    const auto set   = merge_psf_files({{"file", solution.psf_file(small)}});
    const auto twist = set.twists[0];
    Eigen::Matrix2cd X;
    X << 0.0, 1.0, 1.0, 0.0;
    double largest_keldysh = 0.0;
    // Matrix from the left for the index of a leg
    const auto matrix = [&](const SpinConfiguration &spins, const std::size_t leg, const bool composite) {
      const auto c = self_energy_correlators(spins[leg]);
      std::vector<Eigen::Matrix2cd> f; // G and F_L or F_R
      for (const auto &correlator : {c.G, leg % 2 == 0 ? c.F_L : c.F_R}) {
        const auto spectrum = two_point_spectrum(twist, correlator);
        f.emplace_back(keldysh_values({&spectrum}, {(leg % 2 == 0 ? n[leg] : -n[leg]) * unit}, broadening)[0][0].value);
      }
      const Eigen::Matrix2cd sigma =
         leg % 2 == 0 ? Eigen::Matrix2cd(X * f[1] * f[0].inverse()) : Eigen::Matrix2cd(f[0].inverse() * f[1] * X); // Eq. (105)
      largest_keldysh               = std::max(largest_keldysh, std::abs(sigma(0, 0)));
      const Eigen::Matrix2cd factor = composite ? X : Eigen::Matrix2cd(-sigma);
      return leg % 2 == 0 ? Eigen::MatrixXcd(factor) : Eigen::MatrixXcd(factor.transpose());
    };
    for (const auto c : {uuuu, uudd}) {
      const auto &spins     = spin_configurations[c];
      Eigen::VectorXcd core = Eigen::VectorXcd::Zero(16);
      for (unsigned composite = 0; composite < 16; composite++) {
        Eigen::MatrixXcd factors = Eigen::MatrixXcd::Identity(1, 1);
        for (std::size_t leg = 0; leg < 4; leg++) factors = kronecker(factors, matrix(spins, leg, ((composite >> leg) & 1) != 0));
        core += factors * connected_correlator(solution, twist, core_operators(spins, composite), {n.begin(), n.end()}, unit, broadening);
      }
      Eigen::VectorXcd vertex = core;
      for (const auto &k : vertex_components(true)) {
        const auto position = static_cast<Eigen::Index>(core_component(k));
        EXPECT_LT(std::abs(result.core[0].at(c).components[core_component(k)](0, 0) - core(position)), 1e-11 * core.norm());
        vertex(position) += bare_vertex_component(spins, model.U, true, k);
      }
      for (const auto r : all_channels) {
        const auto contacts = k1_operators(r, spins);
        if (contacts.empty()) continue;
        const auto [pairs, sign] = k1_correlator(r);
        const auto P = [](const int a, const int b, const int ab) { return (a + b + ab) % 2 == 0 ? 1.0 / std::sqrt(2.0) : 0.0; }; // from 0
        const std::vector<int> transfer{n[pairs[0][0]] + n[pairs[0][1]], n[pairs[1][0]] + n[pairs[1][1]]};
        const auto spectrum       = two_point_spectrum(twist, contacts);
        const Eigen::Matrix2cd k1 = keldysh_values({&spectrum}, {transfer[0] * unit}, broadening)[0][0].value;
        for (const auto &k : vertex_components(true))
          for (const int a : {0, 1})
            for (const int b : {0, 1})
              vertex(static_cast<Eigen::Index>(core_component(k))) +=
                 sign * P(k[pairs[0][0]], k[pairs[0][1]], a) * P(k[pairs[1][0]], k[pairs[1][1]], b) * k1(a, b);
        for (const bool primed : {false, true}) {
          const auto k2          = k2_correlator(r, primed);
          Eigen::VectorXcd value = Eigen::VectorXcd::Zero(8);
          for (unsigned composite = 0; composite < 4; composite++)
            value += kronecker(kronecker(Eigen::MatrixXcd::Identity(2, 2), matrix(spins, k2.legs[0], (composite & 1) != 0)),
                               matrix(spins, k2.legs[1], (composite & 2) != 0))
               * connected_correlator(solution, twist, k2_operators(k2, spins, composite), {transfer[primed ? 0 : 1], n[k2.legs[0]], n[k2.legs[1]]},
                                      unit, broadening);
          for (const auto &k : vertex_components(true))
            for (const int a : {0, 1})
              vertex(static_cast<Eigen::Index>(core_component(k))) +=
                 k2.sign * P(k[k2.contact[0]], k[k2.contact[1]], a) * value(4 * a + 2 * k[k2.legs[0]] + k[k2.legs[1]]);
        }
      }
      for (const auto &k : vertex_components(true))
        EXPECT_LT(std::abs(VertexSlice(result, 0)(c, k)(0, 0) - vertex(static_cast<Eigen::Index>(core_component(k)))), 1e-11 * vertex.norm())
           << component_name(k);
    }
    EXPECT_GT(largest_keldysh, 0.01);
  }

  // Exact relations at any broadening: crossing symmetry, Gamma_1234 = -Gamma_3214 = -Gamma_1432, complex conjugation, Eq. (C2) of arXiv:2310.12098:
  // Gamma_1234(omega_1234)^* = (-1)^(1 + sum k) Gamma_2143(-omega_2143), and causality, Gamma^2222 = 0. The numbers stand for all arguments of a leg.
  TEST(KeldyshVertex, Symmetries) {
    const auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution solution(model);
    const std::vector<int> nu{-5, -4, -2, -1, 0, 1, 2, 4, 5}; // contains the arguments of all related points
    const VertexMesh mesh{Channel::t, nu, nu, {-1, 0, 1}, 0.03};
    VertexMesh exchanged = mesh;
    exchanged.channel    = Channel::a;
    const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.02};
    const auto t        = evaluate_classes({&solution}, mesh, broadening, all_components),
               a        = evaluate_classes({&solution}, exchanged, broadening, all_components);
    const auto position = [](const std::vector<int> &values, const int n) {
      const auto it = std::find(values.begin(), values.end(), n);
      return it == values.end() ? Eigen::Index{-1} : static_cast<Eigen::Index>(it - values.begin());
    };
    const auto configuration = [](const SpinConfiguration &s) {
      return static_cast<std::size_t>(std::find(spin_configurations.begin(), spin_configurations.end(), s) - spin_configurations.begin());
    };
    std::map<std::pair<std::size_t, std::size_t>, std::array<Eigen::MatrixXcd, 16>> tables_t, tables_a; // [omega, configuration][component]
    double scale = 0.0;
    for (std::size_t w = 0; w < 3; w++)
      for (const auto c : all_components)
        for (const auto &k : vertex_components(true)) {
          tables_t[{w, c}][core_component(k)] = VertexSlice(t.result, w)(c, k);
          tables_a[{w, c}][core_component(k)] = VertexSlice(a.result, w)(c, k);
          scale                               = std::max(scale, tables_t[{w, c}][core_component(k)].cwiseAbs().maxCoeff());
        }
    double crossing = 0.0, both = 0.0, conjugation = 0.0, causality = 0.0;
    std::size_t compared = 0;
    for (std::size_t w = 0; w < 3; w++)
      for (const auto c : all_components) {
        const auto &s = spin_configurations[c];
        causality     = std::max(causality, tables_t[{w, c}][15].cwiseAbs().maxCoeff());
        for (std::size_t i = 0; i < nu.size(); i++)
          for (std::size_t j = 0; j < nu.size(); j++) {
            const auto n = leg_frequencies(Channel::t, nu[i], nu[j], mesh.transfer[w]);
            for (const auto &k : vertex_components(true)) {
              const auto row = static_cast<Eigen::Index>(i), column = static_cast<Eigen::Index>(j);
              const auto value = tables_t[{w, c}][core_component(k)](row, column);
              // 1432: with the parametrization a the legs 2 and 4 are exchanged at equal nu, nu' and omega.
              crossing = std::max(
                 crossing,
                 std::abs(value + tables_a[{w, configuration({s[0], s[3], s[2], s[1]})}][core_component({k[0], k[3], k[2], k[1]})](row, column)));
              // 3412: nu -> nu' + omega, nu' -> nu + omega, omega -> -omega. 2143, all frequencies reversed: nu -> nu + omega, nu' -> nu' + omega, omega -> -omega.
              const auto i_both = position(nu, n[2]), j_both = position(nu, -n[1]);
              if (i_both >= 0 && j_both >= 0) {
                both = std::max(
                   both,
                   std::abs(value
                            - tables_t[{2 - w, configuration({s[2], s[3], s[0], s[1]})}][core_component({k[2], k[3], k[0], k[1]})](i_both, j_both)));
                compared++;
              }
              const auto i_conjugate = position(nu, -n[1]), j_conjugate = position(nu, n[2]);
              if (i_conjugate >= 0 && j_conjugate >= 0) {
                const double sign = (k[0] + k[1] + k[2] + k[3]) % 2 == 1 ? 1.0 : -1.0; // (-1)^(1 + sum k) with k = 1, 2
                conjugation =
                   std::max(conjugation,
                            std::abs(std::conj(value)
                                     - sign
                                        * tables_t[{2 - w, configuration({s[1], s[0], s[3], s[2]})}][core_component({k[1], k[0], k[3], k[2]})](
                                           i_conjugate, j_conjugate)));
                compared++;
              }
            }
          }
      }
    EXPECT_GT(compared, 20000u);
    EXPECT_LT(crossing, 1e-10 * scale);
    EXPECT_LT(both, 1e-10 * scale);
    EXPECT_LT(conjugation, 1e-10 * scale);
    EXPECT_LT(causality, 1e-13 * scale);
  }

  // The classes do not depend on where the disconnected part of the PSFs of three operators is subtracted.
  TEST(KeldyshVertex, ConnectedPsfsOfThreeOperators) {
    const auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution solution(model);
    const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.5 * model.T};
    const Components components{0, 2};
    const VertexMesh mesh{Channel::t, {-3, 0, 2}, {-1, 1}, {0, 2}, 0.11};
    const auto expected = evaluate_classes({&solution}, mesh, broadening, components),
               result   = evaluate_classes({&solution}, mesh, broadening, components, Merge::averaged, std::nullopt, true);
    double difference = 0.0, largest = 0.0;
    std::size_t tables = 0;
    for (const auto &[key, k2] : expected.result.k2)
      for (const std::size_t primed : {0u, 1u})
        for (std::size_t k = 0; k < k2[primed].components.size(); k++) {
          const auto &a = result.result.k2.at(key)[primed].components.at(k), &b = k2[primed].components[k];
          difference    = std::max(difference, (a - b).cwiseAbs().maxCoeff());
          largest       = std::max(largest, b.cwiseAbs().maxCoeff());
          tables++;
        }
    EXPECT_GT(tables, 0u);
    EXPECT_GT(largest, 1e-3);
    EXPECT_LT(difference, 1e-11 * std::max(1.0, largest));
  }

  // Averages over z, and binned input on grids of different lengths
  TEST(KeldyshVertex, SeveralTwists) {
    auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution one(model);
    for (auto &h : model.h) h(1, 1) += 0.1;
    const Solution two(model);
    const VertexMesh mesh{Channel::p, {-2, 1}, {0, 3}, {0, 1}, 0.03};
    const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.02};
    const LogGrid grid(8, 0.05 / 20, 4.0);
    for (const auto &bins : {std::optional<LogGrid>{}, std::optional<LogGrid>{grid}}) {
      const auto a        = evaluate_classes({&one}, mesh, broadening, {uuuu, uudd}, Merge::averaged, bins),
                 b        = evaluate_classes({&two}, mesh, broadening, {uuuu, uudd}, Merge::averaged, bins),
                 per_z    = evaluate_classes({&one, &two}, mesh, broadening, {uuuu, uudd}, Merge::per_z, bins),
                 averaged = evaluate_classes({&one, &two}, mesh, broadening, {uuuu, uudd}, Merge::averaged, bins);
      double difference   = 0.0;
      for (const std::size_t w : {0, 1})
        for (const auto c : {uuuu, uudd}) {
          EXPECT_GE(VertexSlice(per_z.result, w).condition(c).minCoeff(), 1.0 - 1e-12);
          for (const auto &k : vertex_components(true)) {
            const Eigen::MatrixXcd expected = 0.5 * (VertexSlice(a.result, w)(c, k) + VertexSlice(b.result, w)(c, k)),
                                   value    = VertexSlice(per_z.result, w)(c, k);
            EXPECT_LT((value - expected).cwiseAbs().maxCoeff(), 1e-10 * (1.0 + expected.cwiseAbs().maxCoeff()));
            difference = std::max(difference, (value - VertexSlice(averaged.result, w)(c, k)).cwiseAbs().maxCoeff());
          }
        }
      EXPECT_GT(difference, 1e-6);
    }
  }

} // namespace
