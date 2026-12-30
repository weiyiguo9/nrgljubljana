// The vertex classes of nrg-mpvertex with PSFs of three and four operators, against exact diagonalization and the Hubbard atom.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <functional>
#include <map>
#include <numbers>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../../../tools/nrg-mpvertex/four_point.hpp"
#include "exact_vertex.hpp"

namespace {
  using namespace NRG::Mpvertex;
  using NRG::mpnrg::LogGrid;
  using SmallSiam::Binning;
  using SmallSiam::ExactFunctions;
  using SmallSiam::Matrix;
  using SmallSiam::Model;
  using SmallSiam::Solution;

  constexpr std::size_t uuuu = 0, uudd = 2, uddu = 4; // positions in spin_configurations
  const Components opposite{2, 3, 4, 5};

  // Models with one value of z each. The large PSFs are generated one at a time.
  struct Input {
    std::vector<const Solution *> solutions;
    std::function<PsfEntry(PsfEntry)> transform = [](PsfEntry entry) { return entry; };
  };

  // The classes and their sum.
  struct Evaluated : FormalismResult {
    std::vector<std::map<std::size_t, Eigen::MatrixXcd>> full; // [position of omega][configuration]
  };

  Evaluated evaluate_classes(const Input &input, const VertexMesh &mesh, const int rank = 4, const Options &options = {}) {
    std::vector<OperatorNames> small, large;
    for (const auto &names : required_psfs(rank, options.components)) (names.size() > 2 ? large : small).push_back(names);
    std::vector<NamedPsfFile> files;
    const auto z = [&input](const std::size_t i) { return static_cast<double>(i + 1) / static_cast<double>(input.solutions.size()); };
    for (std::size_t i = 0; i < input.solutions.size(); i++) {
      files.push_back({"file", input.solutions[i]->psf_file(small, z(i))});
      for (auto &entry : files.back().file.entries) {
        entry = input.transform(entry);
        entry.bins.clear(); // energies on a grid are handled like others
      }
    }
    auto set = merge_psf_files(std::move(files));
    for (auto &twist : set.twists)
      for (std::size_t i = 0; i < input.solutions.size(); i++)
        if (z(i) == twist.z)
          for (const auto &names : large) {
            Matrix product = input.solutions[i]->op(names[0]);
            for (std::size_t k = 1; k < names.size(); k++) product = Matrix(product * input.solutions[i]->op(names[k]));
            twist.large_entries[names].total_weight = (product.diagonal().array() * input.solutions[i]->rho().cast<Complex>()).sum();
          }
    const Spectra spectra(set, options);
    Evaluated result{evaluate_matsubara(spectra, 1, mesh), {}};
    add_four_point_classes(
       result, set, spectra,
       [&](const auto &use) {
         for (std::size_t i = 0; i < input.solutions.size(); i++)
           for (const auto &names : large) use(z(i), input.transform(input.solutions[i]->psf_entry(names)));
       },
       rank);
    for (std::size_t w = 0; w < mesh.transfer.size(); w++) {
      const VertexSlice slice(result, w);
      auto &tables = result.full.emplace_back();
      for (const auto c : result.components) tables[c] = slice(c, {0, 0, 0, 0});
    }
    return result;
  }

  std::array<int, 4> legs_of(const VertexMesh &mesh, const std::size_t w, const Eigen::Index i, const Eigen::Index j) {
    return leg_frequencies(mesh.channel, mesh.fermionic.at(static_cast<std::size_t>(i)), mesh.fermionic_prime.at(static_cast<std::size_t>(j)),
                           mesh.transfer.at(w));
  }

  // Calls f(position of omega, configuration, row, column) for all points of the vertex.
  template <typename F> void for_each_point(const Evaluated &result, F &&f) {
    for (std::size_t w = 0; w < result.full.size(); w++)
      for (const auto c : result.components)
        for (Eigen::Index i = 0; i < result.full[w].at(c).rows(); i++)
          for (Eigen::Index j = 0; j < result.full[w].at(c).cols(); j++) f(w, c, i, j);
  }

  // K_1^r in the vertex, zero for spins without it.
  Complex k1(const FormalismResult &result, const Channel r, const std::size_t c, const int omega) {
    const auto it = result.vertex_k1.find({r, c});
    if (it == result.vertex_k1.end()) return 0.0;
    const auto &transfer = result.transfer[static_cast<std::size_t>(r)];
    return it->second.at(static_cast<std::size_t>(std::find(transfer.begin(), transfer.end(), omega) - transfer.begin()))(0, 0);
  }

  double largest_difference(const Evaluated &result, const ExactFunctions &exact) {
    double largest = 0.0;
    for_each_point(result, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
      largest = std::max(largest, std::abs(result.full[w].at(c)(i, j) - exact.vertex(spin_configurations[c], legs_of(result.mesh, w, i, j))));
    });
    return largest;
  }

  Model atomic_limit(const double U, const double T, const double level_up, const double level_down) {
    auto model       = SmallSiam::generic_model(U, T, false, 0);
    model.h[0](0, 0) = level_up;
    model.h[1](0, 0) = level_down;
    return model;
  }

  // Symmetric under spin and charge rotations.
  Model degenerate_model(const double U, const double T, const double splitting = 0.0) {
    auto model = SmallSiam::generic_model(U, T, false, 1);
    for (auto &h : model.h) {
      h(0, 0) = -0.5 * U;
      h(1, 1) = 0.0;
    }
    model.h[0](0, 0) += splitting;
    return model;
  }

  // nu, nu' and omega such that the transfer frequencies of each channel vanish at some points, in all combinations.
  VertexMesh small_mesh(const double T, const Channel channel = Channel::t) {
    return matsubara_vertex_mesh(T, {-2, 0, 1}, {-2, -1, 0, 3}, {0, 1, -2}, channel);
  }

  // The number of PSFs with 1 to 4 operators.
  std::array<std::size_t, 4> numbers_of(const std::vector<OperatorNames> &psfs) {
    std::array<std::size_t, 4> count{};
    for (const auto &names : psfs) count.at(names.size() - 1)++;
    return count;
  }

  TEST(Request, Counts) {
    using Counts = std::array<std::size_t, 4>;
    EXPECT_EQ(numbers_of(required_psfs(2)), (Counts{4, 42, 0, 0}));
    EXPECT_EQ(numbers_of(required_psfs(3)), (Counts{4, 42, 384, 0}));
    EXPECT_EQ(numbers_of(required_psfs(4)), (Counts{4, 42, 384, 576}));
    EXPECT_EQ(numbers_of(required_psfs(4, opposite)), (Counts{4, 36, 288, 384}));
    EXPECT_EQ(numbers_of(required_psfs(4, {uudd})), (Counts{2, 22, 144, 384}));
    EXPECT_EQ(numbers_of(required_psfs(4, {uddu})), (Counts{3, 22, 144, 384}));
    EXPECT_EQ(numbers_of(required_psfs(4, {uuuu})), (Counts{3, 19, 48, 96}));
    for (const int rank : {2, 3, 4}) {
      const auto psfs = required_psfs(rank);
      EXPECT_EQ(std::set<OperatorNames>(psfs.begin(), psfs.end()).size(), psfs.size());
    }
  }

  // The number of PSFs that remain if operators that are multiples of each other are the same operator. The contacts are multiples of n_up,
  // n_down, of the spin-flip operators and of the pair operators, and each of them has several names.
  TEST(Request, CountsUpToFactors) {
    using Counts = std::array<std::size_t, 4>;
    const Solution solution(SmallSiam::generic_model(0.4, 0.3, true, 1));
    std::vector<std::string> known;
    const auto representative = [&](const std::string &name) {
      const Matrix &a = solution.op(name);
      EXPECT_GT(a.norm(), 0.1);
      for (const auto &other : known) {
        const Matrix &b = solution.op(other);
        if (std::abs(std::abs((a.adjoint() * b).trace()) - a.norm() * b.norm()) < 1e-12) return other;
      }
      known.push_back(name);
      return name;
    };
    const auto counts = [&](const Components &components) {
      std::set<OperatorNames> different;
      for (auto names : required_psfs(4, components)) {
        for (auto &name : names) name = representative(name);
        different.insert(names);
      }
      return numbers_of({different.begin(), different.end()});
    };
    EXPECT_EQ(counts(all_components), (Counts{2, 24, 192, 576}));
    EXPECT_EQ(counts(opposite), (Counts{2, 22, 144, 384}));
    EXPECT_EQ(counts({uudd}), (Counts{2, 22, 144, 384}));
    EXPECT_EQ(counts({uddu}), (Counts{2, 22, 144, 384}));
    EXPECT_EQ(counts({uuuu}), (Counts{2, 17, 24, 96}));
    EXPECT_EQ(known.size(), 8u + 2u + 2u + 2u); // d, q and their adjoints for two spins; n; spin flip; pairs
  }

  struct Case {
    const char *name;
    Model model;
    double tolerance;
  };

  class FourPoint : public testing::TestWithParam<Case> {};

  // The complete vertex for all spins.
  TEST_P(FourPoint, EqualsTheAmputatedCorrelator) {
    const auto &[name, model, tolerance] = GetParam();
    const Solution solution(model);
    const ExactFunctions exact(solution, model.T);
    const auto result       = evaluate_classes({{&solution}}, small_mesh(model.T));
    const double difference = largest_difference(result, exact);
    EXPECT_LT(difference, tolerance);
    RecordProperty("difference", fmt::format("{:.3g}", difference));
  }

  // K_2 and K_2' from Eq. (120): the amputated connected correlator of a contact and two legs is sign (K_2 + K_1 + Gamma_bare).
  TEST_P(FourPoint, K2EqualsTheThreePointVertex) {
    const auto &[name, model, tolerance] = GetParam();
    const Solution solution(model);
    const ExactFunctions exact(solution, model.T);
    const auto mesh   = small_mesh(model.T);
    const auto result = evaluate_classes({{&solution}}, mesh, 3);
    double difference = 0.0;
    std::size_t count = 0;
    for (const auto &[key, tables] : result.k2)
      for (const bool primed : {false, true}) {
        const auto [channel, c] = key;
        const auto &spins       = spin_configurations[c];
        const auto k2           = k2_correlator(channel, primed);
        const auto &numbers     = primed ? result.nu_prime[static_cast<std::size_t>(channel)] : mesh.fermionic;
        const auto &transfers   = result.transfer[static_cast<std::size_t>(channel)];
        for (std::size_t i = 0; i < numbers.size(); i++)
          for (std::size_t w = 0; w < transfers.size(); w++) {
            const auto n       = leg_frequencies(channel, numbers[i], numbers[i], transfers[w]);
            const auto contact = contact_id(vertex_leg(spins, k2.contact[0]), vertex_leg(spins, k2.contact[1]));
            const auto [k, l]  = k2.legs;
            const int transfer = n[k2.contact[0]] + n[k2.contact[1]];
            Complex value =
               exact.total({{contact, false, transfer}, {d_id(vertex_leg(spins, k)), true, n[k]}, {d_id(vertex_leg(spins, l)), true, n[l]}});
            if (transfer == 0 && spins[k] == spins[l] && k % 2 != l % 2)
              value +=
                 (k % 2 == 0 ? 1.0 : -1.0) / model.T * exact.expectation_value(contact) * exact.pair('d', 'd', spins[k], k % 2 == 0 ? n[k] : n[l]);
            for (const auto leg : {k, l}) value /= exact.pair('d', 'd', spins[leg], leg % 2 == 0 ? n[leg] : -n[leg]);
            // K_1 with the first pair of legs at -omega_r
            const auto pairs = k1_correlator(channel).pairs;
            const auto a     = contact_id(vertex_leg(spins, pairs[0][0]), vertex_leg(spins, pairs[0][1])),
                       b     = contact_id(vertex_leg(spins, pairs[1][0]), vertex_leg(spins, pairs[1][1]));
            Complex contacts = exact.total({{a, false, -transfers[w]}, {b, false, transfers[w]}});
            if (transfer == 0) contacts += exact.expectation_value(a) * exact.expectation_value(b) / model.T;
            const auto expected = k2.sign * value - k1_correlator(channel).sign * contacts - bare_vertex(spins, model.U);
            difference =
               std::max(difference, std::abs(tables[primed ? 1 : 0].value(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(w)) - expected));
            count++;
          }
      }
    EXPECT_GT(count, 500u);
    EXPECT_LT(difference, tolerance);
    RecordProperty("difference", fmt::format("{:.3g}", difference));
  }

  INSTANTIATE_TEST_SUITE_P(Models, FourPoint,
                           testing::Values(Case{"field", SmallSiam::generic_model(0.4, 0.05, true, 1), 1e-10},
                                           Case{"cold", SmallSiam::generic_model(0.7, 1e-3, true, 1), 1e-7},
                                           Case{"hot", SmallSiam::generic_model(0.4, 5.0, true, 1), 1e-10},
                                           Case{"atomic", atomic_limit(0.5, 0.1, -0.23, -0.09), 1e-10},
                                           Case{"degenerate", degenerate_model(0.6, 0.02), 1e-10},
                                           Case{"degenerate_atom", atomic_limit(0.5, 0.1, -0.25, -0.25), 1e-10},
                                           Case{"noninteracting", SmallSiam::generic_model(0.0, 0.1, true, 1), 1e-10},
                                           Case{"attractive", SmallSiam::generic_model(-0.5, 0.1, true, 1), 1e-10}),
                           [](const auto &test) { return std::string(test.param.name); });

  // Two bath levels, with a phase of the hopping that no gauge transformation removes.
  TEST(FourPointVertex, ComplexHopping) {
    const auto model = SmallSiam::generic_model(0.4, 0.05);
    const Solution solution(model);
    const auto result = evaluate_classes({{&solution}}, matsubara_vertex_mesh(model.T, {-1, 0}, {0, 2}, {1}, Channel::t));
    EXPECT_LT(largest_difference(result, ExactFunctions(solution, model.T)), 1e-10);
    // In this model the exchange of nu and nu' (time reversal) is not a symmetry, so the test is sensitive to the order of the operators.
    const auto exchanged = evaluate_classes({{&solution}}, matsubara_vertex_mesh(model.T, {0, 2}, {-1, 0}, {1}, Channel::t));
    EXPECT_GT(std::abs(exchanged.full[0].at(uudd)(1, 0) - result.full[0].at(uudd)(0, 1)), 1e-6);
  }

  // Levels that are almost degenerate need no classification of their energies as zero.
  TEST(FourPointVertex, AlmostDegenerateLevels) {
    for (const double splitting : {1e-14, 1e-11, 1e-8, 1e-5, 1e-3}) {
      const auto model = degenerate_model(0.6, 0.05, splitting);
      const Solution solution(model);
      const auto result = evaluate_classes({{&solution}}, small_mesh(model.T));
      EXPECT_LT(largest_difference(result, ExactFunctions(solution, model.T)), 1e-10) << splitting;
    }
  }

  // In each parametrization the classes evaluated on their own meshes add up to the vertex.
  TEST(FourPointVertex, SumOfTheClasses) {
    const auto model = SmallSiam::generic_model(0.4, 0.1, true, 1);
    const Solution solution(model);
    const ExactFunctions exact(solution, model.T);
    for (const auto channel : all_channels) {
      const auto result = evaluate_classes({{&solution}}, small_mesh(model.T, channel));
      EXPECT_LT(largest_difference(result, exact), 1e-10);
      std::set<int> fermionic, bosonic;
      for_each_point(result, [&](const std::size_t w, std::size_t, const Eigen::Index i, const Eigen::Index j) {
        const auto n = legs_of(result.mesh, w, i, j);
        for (const int leg : n) fermionic.insert({leg, -leg});
        for (const auto r : all_channels) bosonic.insert(transfer_frequency(r, n));
      });
      const std::vector<int> all_nu(fermionic.begin(), fermionic.end()), all_omega(bosonic.begin(), bosonic.end());
      const auto classes = evaluate_classes({{&solution}}, {Channel::t, all_nu, all_nu, all_omega, result.mesh.unit}, 3);
      const auto place   = [](const std::vector<int> &values, const int value) {
        return std::find(values.begin(), values.end(), value) - values.begin();
      };
      for_each_point(result, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
        const auto n = legs_of(result.mesh, w, i, j);
        Complex sum  = bare_vertex(spin_configurations[c], model.U) + result.core[w].at(c).value(i, j);
        for (const auto r : all_channels) {
          const auto it = classes.k2.find({r, c});
          if (it == classes.k2.end()) continue;
          const int omega = transfer_frequency(r, n), nu = n[0], nu_prime = r == Channel::t ? -n[3] : -n[1];
          EXPECT_EQ(leg_frequencies(r, nu, nu_prime, omega), n);
          sum += k1(classes, r, c, omega);
          const auto column = place(classes.transfer[static_cast<std::size_t>(r)], omega);
          sum += it->second[0].value(place(all_nu, nu), column)
             + it->second[1].value(place(classes.nu_prime[static_cast<std::size_t>(r)], nu_prime), column);
        }
        EXPECT_LT(std::abs(sum - result.full[w].at(c)(i, j)), 1e-13);
      });
    }
  }

  // Eq. (137): at large nu' only the classes without nu' remain.
  TEST(FourPointVertex, AsymptoticClasses) {
    const auto model = SmallSiam::generic_model(0.4, 0.1, true, 1);
    const Solution solution(model);
    for (const auto channel : all_channels) {
      std::array<double, 2> rest{};
      for (const std::size_t k : {0, 1}) {
        const auto result = evaluate_classes({{&solution}}, matsubara_vertex_mesh(model.T, {-1, 0}, {k == 0 ? 300 : 3000}, {0, 1}, channel));
        for_each_point(result, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
          Complex expected = bare_vertex(spin_configurations[c], model.U);
          if (const auto it = result.k2.find({channel, c}); it != result.k2.end())
            expected += k1(result, channel, c, result.mesh.transfer[w])
               + it->second[0].value(i,
                                     std::find(result.transfer[static_cast<std::size_t>(channel)].begin(),
                                               result.transfer[static_cast<std::size_t>(channel)].end(), result.mesh.transfer[w])
                                        - result.transfer[static_cast<std::size_t>(channel)].begin());
          rest[k] = std::max(rest[k], std::abs(result.full[w].at(c)(i, j) - expected));
        });
      }
      EXPECT_LT(rest[1], 2e-3);
      EXPECT_NEAR(rest[0] / rest[1], 10.0, 1.0);
    }
  }

  // Hubbard atom at half filling: Thunstroem, Gunnarsson, Ciuchi and Rohringer, Phys. Rev. B 98, 235107 (2018), Eqs. (2), (6a), (10)-(12) and
  // Table I for the channels r = d, m. The generalized susceptibility chi_r = chi_0 - chi_0 F_r chi_0/beta^2 contains the vertex F_r =
  // F_upup +- F_updown. With the frequencies of their Eq. (3), our legs have omega_1..4 = nu + omega, -nu, nu', -nu' - omega.
  double hubbard_atom_vertex(const double U, const double T, const int n, const int n_prime, const int m, const bool magnetic) {
    const double beta = 1.0 / T, unit = std::numbers::pi * T, nu = n * unit, nu_prime = n_prime * unit, omega = m * unit;
    const double sign = magnetic ? -1.0 : 1.0, boltzmann = std::exp(sign * beta * U / 2.0);
    const double A2        = (magnetic ? -1.0 : 3.0) * U * U / 4.0;                      // A_r^2
    const double B2        = U * U / 4.0 * (-1.0 + 3.0 * boltzmann) / (1.0 + boltzmann); // B_r^2
    const double C         = m == 0 ? sign * beta * U / 2.0 / (1.0 + boltzmann) : 0.0;   // C_r^omega
    const double D         = U * U / 4.0 * (1.0 + C) / (1.0 - C);
    const auto denominator = [&](const double x) { return (x * x + U * U / 4.0) * ((x + omega) * (x + omega) + U * U / 4.0); };
    const double a0 = beta / 2.0 * (nu * (nu + omega) - A2) / denominator(nu), b0 = beta / 2.0 * (nu * (nu + omega) - B2) / denominator(nu);
    const auto b1 = [&](const double x) { return (x * (x + omega) - D) / denominator(x); };
    double chi    = 0.0;
    if (n == n_prime) chi += a0 + b0;
    if (n == -n_prime - m) chi += b0 - a0;
    // B_1^2 = -1 and B_2^2 = 1 for d; B_1^2 = 1 and B_2^2 = -1 for m
    chi -= sign * U * (1.0 - C) * b1(nu) * b1(nu_prime);
    chi += sign * U * U * U / 4.0 * (U * U / (1.0 - C) + omega * omega) / (denominator(nu) * denominator(nu_prime));
    // G = 1/(i nu - U^2/(4 i nu)) = -i nu/(nu^2 + U^2/4)
    const auto bubble = [&](const double x) { return -x * (x + omega) / denominator(x); }; // G(x) G(x + omega)
    if (n == n_prime) chi -= -beta * bubble(nu);
    return -chi / (bubble(nu) * bubble(nu_prime));
  }

  TEST(FourPointVertex, HubbardAtom) {
    for (const auto &[U, T] : {std::pair{1.0, 0.5}, std::pair{1.0, 0.1}, std::pair{0.3, 0.2}}) {
      const Solution solution(atomic_limit(U, T, -0.5 * U, -0.5 * U));
      const std::vector<int> n{-3, -1, 0, 2}, transfer{0, 1, -2};
      const auto result = evaluate_classes({{&solution}}, matsubara_vertex_mesh(T, n, n, transfer, Channel::t));
      double largest = 0.0, size = 0.0;
      for_each_point(result, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
        if (c != uuuu && c != uudd) return;
        const auto legs = legs_of(result.mesh, w, i, j);
        const int nu = -legs[1], nu_prime = legs[2], omega = legs[0] + legs[1];
        ASSERT_EQ(legs[3], -nu_prime - omega);
        const double density = hubbard_atom_vertex(U, T, nu, nu_prime, omega, false), magnetic = hubbard_atom_vertex(U, T, nu, nu_prime, omega, true);
        const double expected = 0.5 * (c == uuuu ? density + magnetic : density - magnetic);
        largest               = std::max(largest, std::abs(result.full[w].at(c)(i, j) - expected));
        size                  = std::max(size, std::abs(expected));
      });
      EXPECT_GT(size, U);
      EXPECT_LT(largest, 1e-10 * size) << U << ' ' << T;
      RecordProperty(fmt::format("relative_difference_{}_{}", U, T), fmt::format("{:.3g}", largest / size));
    }
  }

  // Sec. IV E: the classes begin with U^2, U^3 and U^4.
  TEST(FourPointVertex, OrdersInTheInteraction) {
    std::array<std::array<double, 4>, 2> size{}; // full - bare, K_2, K_2', core
    for (const std::size_t u : {0, 1}) {
      const auto model = SmallSiam::generic_model(u == 0 ? 0.02 : 0.01, 0.25, true, 1);
      const Solution solution(model);
      const auto result = evaluate_classes({{&solution}}, small_mesh(model.T));
      for_each_point(result, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
        size[u][0] = std::max(size[u][0], std::abs(result.full[w].at(c)(i, j) - bare_vertex(spin_configurations[c], model.U)));
        size[u][3] = std::max(size[u][3], std::abs(result.core[w].at(c).value(i, j)));
      });
      for (const auto &item : result.k2)
        for (const std::size_t primed : {0, 1}) size[u][1 + primed] = std::max(size[u][1 + primed], item.second[primed].value.cwiseAbs().maxCoeff());
    }
    const std::array<double, 4> orders{2.0, 3.0, 3.0, 4.0};
    for (const std::size_t k : {0, 1, 2, 3}) {
      EXPECT_NEAR(std::log2(size[0][k] / size[1][k]), orders[k], 0.1);
      RecordProperty("exponent_" + std::to_string(k), std::to_string(std::log2(size[0][k] / size[1][k])));
    }
  }

  // Eq. (C1): Gamma_1234 = -Gamma_1432, for the complete vertex and for the core.
  TEST(FourPointVertex, CrossingSymmetry) {
    const Solution solution(SmallSiam::generic_model(0.4, 0.1, true, 1));
    const auto t = evaluate_classes({{&solution}}, small_mesh(0.1, Channel::t)), a = evaluate_classes({{&solution}}, small_mesh(0.1, Channel::a));
    for_each_point(t, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
      const auto &s = spin_configurations[c];
      const SpinConfiguration exchanged{s[0], s[3], s[2], s[1]};
      const auto e =
         static_cast<std::size_t>(std::find(spin_configurations.begin(), spin_configurations.end(), exchanged) - spin_configurations.begin());
      EXPECT_LT(std::abs(t.full[w].at(c)(i, j) + a.full[w].at(e)(i, j)), 1e-11);
      EXPECT_LT(std::abs(t.core[w].at(c).value(i, j) + a.core[w].at(e).value(i, j)), 1e-11);
    });
  }

  // Without a magnetic field the vertex for equal spins follows from the others, so four components are sufficient.
  TEST(FourPointVertex, OppositeSpins) {
    const Solution solution(degenerate_model(0.6, 0.05));
    const auto mesh = small_mesh(0.05);
    const auto all = evaluate_classes({{&solution}}, mesh), selected = evaluate_classes({{&solution}}, mesh, 4, {.components = opposite});
    EXPECT_EQ(selected.components, opposite);
    for_each_point(selected, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
      EXPECT_LT(std::abs(selected.full[w].at(c)(i, j) - all.full[w].at(c)(i, j)), 1e-13);
      EXPECT_LT(std::abs(all.full[w].at(uuuu)(i, j) - all.full[w].at(uudd)(i, j) - all.full[w].at(uddu)(i, j)), 1e-10);
    });
  }

  // The error of binned input decreases with the square of the distance of the grid points, also if one energy is the sum of two grid points
  // that was divided between grid points again. In that case it is larger, because the distance of the grid points at eps_1 also displaces
  // eps_2, which can be much smaller, and it has a limit for a fixed smallest grid point.
  TEST(FourPointBinning, Converges) {
    for (const auto &model : {SmallSiam::generic_model(0.4, 0.05, true, 1), degenerate_model(0.6, 0.05)}) {
      const Solution solution(model);
      const auto mesh               = matsubara_vertex_mesh(model.T, {-1, 0}, {-1, 0, 2}, {0, 1}, Channel::t);
      const auto exact              = evaluate_classes({{&solution}}, mesh);
      double independent_core_error = 0.0;
      for (const auto binning : {Binning::independent, Binning::sum}) {
        std::vector<double> k2_error, core_error, vertex_error;
        for (const int n_dec : {8, 16, 32, 64, 128}) {
          const LogGrid grid(n_dec, model.T / 200, 4.0);
          const auto result =
             evaluate_classes({{&solution}, [&](PsfEntry entry) { return SmallSiam::binned(std::move(entry), grid, 1e-12, binning); }}, mesh);
          for (auto *error : {&k2_error, &core_error, &vertex_error}) error->push_back(0.0);
          for_each_point(exact, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
            core_error.back()   = std::max(core_error.back(), std::abs(result.core[w].at(c).value(i, j) - exact.core[w].at(c).value(i, j)));
            vertex_error.back() = std::max(vertex_error.back(), std::abs(result.full[w].at(c)(i, j) - exact.full[w].at(c)(i, j)));
          });
          for (const auto &[key, tables] : exact.k2)
            for (const std::size_t primed : {0, 1})
              k2_error.back() = std::max(k2_error.back(), (result.k2.at(key)[primed].value - tables[primed].value).cwiseAbs().maxCoeff());
        }
        // 16^2 = 256 for the square, with fluctuations from the positions of the poles between the grid points
        const std::string label = binning == Binning::sum ? "sum" : "independent";
        for (const auto &error : {k2_error, core_error, vertex_error})
          EXPECT_LT(error.back(), error.front() / 60.0) << label << testing::PrintToString(error);
        if (binning == Binning::sum) { EXPECT_GT(core_error.back(), 2.0 * independent_core_error); }
        independent_core_error = core_error.back();
      }
    }
  }

  // The legs 1 and 3 are amputated with Sigma_L, and 2 and 4 with Sigma_R. Both are equal in the tests above, by the equation of motion. Here
  // they differ, because all PSFs are multiplied by a factor for each q, but not for q^dag. The classes must still be the combinations of
  // correlators in Eqs. (131) and (132).
  TEST(FourPointVertex, LeftAndRightSelfEnergies) {
    const auto model = SmallSiam::generic_model(0.4, 0.2, true, 1);
    const Solution solution(model);
    const ExactFunctions exact(solution, model.T);
    constexpr double q_factor = 1.25;
    const auto scale          = [](PsfEntry entry) {
      for (const auto &name : entry.operators)
        if (name == "q_up" || name == "q_down") {
          for (auto &w : entry.weights) w *= q_factor;
          entry.total_weight *= q_factor;
        }
      return entry;
    };
    const auto mesh   = matsubara_vertex_mesh(model.T, {0}, {2}, {1}, Channel::t); // without disconnected parts
    const auto result = evaluate_classes({{&solution}, scale}, mesh, 4, {.sum_rule_tolerance = 1.0, .components = {uudd}});
    const auto &spins = spin_configurations[uudd];
    const auto n      = legs_of(mesh, 0, 0, 0);
    std::array<Complex, 4> sigma, exchanged;
    for (std::size_t leg = 0; leg < 4; leg++) {
      const int nu        = leg % 2 == 0 ? n[leg] : -n[leg];
      const Complex left  = q_factor * exact.pair('q', 'd', spins[leg], nu) / exact.pair('d', 'd', spins[leg], nu);
      const Complex right = exact.pair('d', 'q', spins[leg], nu) / exact.pair('d', 'd', spins[leg], nu);
      EXPECT_GT(std::abs(left - right), 1e-2);
      sigma[leg]     = leg % 2 == 0 ? left : right;
      exchanged[leg] = leg % 2 == 0 ? right : left;
    }
    // The sum over d and q at the legs in 'positions'. The contact of the other two legs comes first if there are only two.
    const auto amputated = [&](const std::vector<std::size_t> &positions, const std::string &contact, const std::array<Complex, 4> &s) {
      Complex sum = 0.0;
      for (unsigned composite = 0; composite < 1u << positions.size(); composite++) {
        std::vector<SmallSiam::ExactOperator> ops;
        Complex factor = 1.0;
        int rest       = 0;
        for (std::size_t i = 0; i < positions.size(); i++) {
          const auto leg = positions[i];
          const bool q   = ((composite >> i) & 1) != 0;
          ops.push_back({q ? q_id(vertex_leg(spins, leg)) : d_id(vertex_leg(spins, leg)), true, n[leg]});
          rest -= n[leg];
          factor *= !q ? -s[leg] : leg % 2 == 0 ? q_factor : 1.0;
        }
        if (!contact.empty()) ops.insert(ops.begin(), {contact, false, rest});
        sum += factor * exact.total(ops);
      }
      return sum;
    };
    const auto core = result.core[0].at(uudd).value(0, 0);
    EXPECT_LT(std::abs(core - amputated({0, 1, 2, 3}, "", sigma)), 1e-11);
    EXPECT_GT(std::abs(core - amputated({0, 1, 2, 3}, "", exchanged)), 1e-7);
    const auto &k2     = result.k2.at({Channel::t, uudd})[0];
    const auto contact = contact_id(vertex_leg(spins, 2), vertex_leg(spins, 3));
    const auto column  = std::find(result.transfer[0].begin(), result.transfer[0].end(), mesh.transfer[0]) - result.transfer[0].begin();
    EXPECT_LT(std::abs(k2.value(0, column) - amputated({0, 1}, contact, sigma)), 1e-11);
    EXPECT_GT(std::abs(k2.value(0, column) - amputated({0, 1}, contact, exchanged)), 1e-7);
  }

  // The average over z is that of the self-energies or of the correlators; the vertex is the amputated average of the correlators.
  TEST(FourPointVertex, SeveralTwists) {
    auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution one(model);
    for (auto &h : model.h) h(1, 1) += 0.1; // the bath level depends on z
    const Solution two(model);
    const auto mesh = matsubara_vertex_mesh(0.05, {-1, 0}, {0, 2}, {0, 1}, Channel::t);
    // Equal values of z give the same result in both orders as one value.
    const auto single = evaluate_classes({{&one}}, mesh);
    for (const auto merge : {Merge::averaged, Merge::per_z}) {
      const auto twice = evaluate_classes({{&one, &one}}, mesh, 4, {.merge = merge});
      for_each_point(single, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
        EXPECT_LT(std::abs(twice.full[w].at(c)(i, j) - single.full[w].at(c)(i, j)), 1e-11);
      });
    }
    // For different values, per-z is the average of the vertices, and 'averaged' differs from it.
    const auto other = evaluate_classes({{&two}}, mesh), per_z = evaluate_classes({{&one, &two}}, mesh, 4, {.merge = Merge::per_z}),
               averaged = evaluate_classes({{&one, &two}}, mesh);
    double difference   = 0.0;
    for_each_point(single, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
      EXPECT_LT(std::abs(per_z.full[w].at(c)(i, j) - 0.5 * (single.full[w].at(c)(i, j) + other.full[w].at(c)(i, j))), 1e-11);
      difference = std::max(difference, std::abs(averaged.full[w].at(c)(i, j) - per_z.full[w].at(c)(i, j)));
    });
    EXPECT_GT(difference, 1e-6);
    EXPECT_LT(difference, 0.1);
  }

  // A PSF of three operators as the solver writes it: without <C> S[A, B] for a contact C with an average, which has the energy of S[A, B]
  // for the operators beside C, and marked as connected.
  PsfEntry without_disconnected_part(const Solution &solution, PsfEntry entry) {
    if (entry.operators.size() != 3) return entry;
    for (std::size_t c = 0; c < 3; c++) {
      if (!has_expectation_value(entry.operators[c])) continue;
      const auto average = solution.expectation_value(entry.operators[c]);
      const auto pair    = solution.psf_entry({entry.operators[c == 0 ? 1 : 0], entry.operators[c == 2 ? 1 : 2]});
      for (std::size_t i = 0; i < pair.peaks(); i++) {
        entry.energies.push_back(c == 0 ? 0.0 : pair.energies[i]);
        entry.energies.push_back(c == 2 ? 0.0 : pair.energies[i]);
        entry.weights.push_back(-average * pair.weights[i]);
      }
      entry.total_weight -= average * pair.total_weight;
      entry.connected = true;
    }
    return entry;
  }

  // The classes do not depend on where the disconnected part of the PSFs of three operators is subtracted. It contributes at zero transfer
  // frequency.
  TEST(FourPointVertex, ConnectedPsfsOfThreeOperators) {
    const auto model = SmallSiam::generic_model(0.4, 0.05, true, 1);
    const Solution solution(model);
    const auto mesh      = matsubara_vertex_mesh(model.T, {-1, 0}, {0, 1}, {0, 1}, Channel::t);
    const auto connected = [&solution](PsfEntry entry) { return without_disconnected_part(solution, std::move(entry)); };
    const auto expected = evaluate_classes({{&solution}}, mesh), result = evaluate_classes({{&solution}, connected}, mesh);
    double difference = 0.0, largest = 0.0;
    for_each_point(expected, [&](const std::size_t w, const std::size_t c, const Eigen::Index i, const Eigen::Index j) {
      difference = std::max(difference, std::abs(result.full[w].at(c)(i, j) - expected.full[w].at(c)(i, j)));
      largest    = std::max(largest, std::abs(expected.full[w].at(c)(i, j)));
    });
    for (const auto &[key, tables] : expected.k2)
      for (const std::size_t primed : {0u, 1u}) difference = std::max(difference, (result.k2.at(key)[primed].value - tables[primed].value).cwiseAbs().maxCoeff());
    EXPECT_LT(difference, 1e-11 * largest);

    // Without the subtraction in the program the classes are different, so the PSFs do contain a disconnected part.
    std::size_t changed = 0;
    for (const auto &names : required_psfs(3, all_components))
      if (names.size() == 3 && connected(solution.psf_entry(names)).connected) changed++;
    EXPECT_GT(changed, 0u);
    // If only some PSFs of a correlator are connected, there is no correct subtraction.
    const auto mixed = [&solution](PsfEntry entry) {
      return entry.operators.size() == 3 && has_expectation_value(entry.operators[1]) ? without_disconnected_part(solution, std::move(entry)) : entry;
    };
    EXPECT_THROW(static_cast<void>(evaluate_classes({{&solution}, mixed}, mesh)), std::runtime_error);

    // The sum rule for the total weights: those of connected PSFs add up to zero.
    auto file = solution.psf_file(required_psfs(3, all_components));
    const auto residual = [&model](const PsfFile &input) { return sum_rule_residual(merge_psf_files({{"file", input}}).twists[0], model.U); };
    EXPECT_LT(residual(file), 1e-13);
    for (auto &entry : file.entries) entry = connected(std::move(entry));
    EXPECT_LT(residual(file), 1e-13);
    for (auto &entry : file.entries)
      if (entry.connected) entry.total_weight += 1e-3;
    EXPECT_THROW(static_cast<void>(merge_psf_files({{"file", file}})), std::runtime_error); // not the sum of the weights
  }

  TEST(FourPointClasses, RejectsWrongInput) {
    const Solution solution(SmallSiam::generic_model(0.4, 0.05, true, 1));
    const auto mesh     = matsubara_vertex_mesh(0.05, {0}, {0}, {0}, Channel::t);
    const auto psfs     = required_psfs(3, {uuuu});
    const auto large    = std::find_if(psfs.begin(), psfs.end(), [](const auto &names) { return names.size() == 3; });
    auto file           = solution.psf_file(psfs);
    const auto evaluate = [&](const auto &source) {
      const auto set = merge_psf_files({{"file", file}});
      const Spectra spectra(set, {.components = {uuuu}});
      auto result = evaluate_matsubara(spectra, 1, mesh);
      add_four_point_classes(result, set, spectra, source, 3);
    };
    const auto all = [&](const auto &use) {
      for (const auto &entry : file.entries) use(1.0, entry);
    };
    EXPECT_NO_THROW(evaluate(all));
    EXPECT_THROW(evaluate([](const auto &) {}), std::runtime_error); // announced, but not evaluated
    EXPECT_THROW(evaluate([&](const auto &use) {
                   all(use);
                   use(1.0, solution.psf_entry(*large));
                 }),
                 std::invalid_argument);
    EXPECT_THROW(evaluate([&](const auto &use) { // some of the PSFs of a correlator are connected
                   for (auto entry : file.entries) {
                     entry.connected = entry.operators == *large;
                     use(1.0, entry);
                   }
                 }),
                 std::runtime_error);
    // Wrong normalization of large PSFs violates the anticommutator {d, d^dag} = 1.
    auto wrong = file;
    for (auto &entry : wrong.entries) {
      if (entry.operators.size() < 3) continue;
      for (auto &w : entry.weights) w *= 1.1;
      entry.total_weight *= 1.1;
    }
    const auto residual = [](const PsfFile &input) { return sum_rule_residual(merge_psf_files({{"file", input}}).twists[0], 0.4); };
    EXPECT_LT(residual(file), 1e-13);
    EXPECT_GT(residual(wrong), 1e-2);
    std::erase_if(file.entries, [&](const auto &entry) { return entry.operators == *large; });
    EXPECT_THROW(evaluate(all), std::runtime_error);
  }

} // namespace
