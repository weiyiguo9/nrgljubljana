// Self-energy estimators and vertex of nrg-mpvertex against exact diagonalization.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "../../../tools/nrg-mpvertex/evaluation.hpp"
#include "small_siam.hpp"

#include <mpnrg/registry.hpp> // after psf_file.hpp: NRG::Eigen would hide the namespace Eigen there

namespace {
using namespace NRG::Mpvertex;
using SmallSiam::Matrix;
using SmallSiam::Model;
using SmallSiam::Solution;
using NRG::mpnrg::LogGrid;

Spectra spectra_of(const std::vector<NRG::mpnrg::PsfFile> &files, const Options &options = {}) {
  std::vector<NamedPsfFile> named;
  for (const auto &file : files) named.push_back({"file " + std::to_string(named.size()), file});
  return Spectra(merge_psf_files(named), options);
}

// Sigma = G_0^-1 - G^-1
Complex dyson(const Model &model, const std::size_t spin, const Complex z, const Complex G) { return model.inverse_bare(spin, z) - 1.0 / G; }

TEST(Correlators, InteractionIsThatOfTheSolver) {
  EXPECT_STREQ(supported_interaction, NRG::mpnrg::AndersonOperators<double>::interaction);
}

TEST(Correlators, RequiredPsfs) {
  const auto psfs = required_psfs();
  const std::set<OperatorNames> unique(psfs.begin(), psfs.end());
  EXPECT_EQ(unique.size(), psfs.size());
  EXPECT_EQ(std::count_if(psfs.begin(), psfs.end(), [](const auto &names) { return names.size() == 1; }), 4);
  EXPECT_TRUE(unique.contains({"contact:q_up,ddag_up"}));
  EXPECT_TRUE(unique.contains({"contact:qdag_up,d_up"}));
  EXPECT_TRUE(unique.contains({"qdag_down", "q_down"}));
  EXPECT_TRUE(unique.contains({"contact:q_up,d_down", "contact:qdag_down,ddag_up"}));
  EXPECT_FALSE(unique.contains({"contact:q_up,d_up", "contact:qdag_up,ddag_up"})); // vanishes identically
  EXPECT_EQ(psfs.size(), 46u);
  for (const int rank : {1, 5}) EXPECT_THROW(static_cast<void>(required_psfs(rank)), std::invalid_argument);
}

// All correlators that are omitted because they vanish do so in the model.
TEST(Correlators, OmittedContactsVanish) {
  const Solution solution(SmallSiam::generic_model(0.4, 0.3));
  for (const auto channel : all_channels)
    for (const auto &spins : spin_configurations) {
      if (!k1_operators(channel, spins).empty()) continue;
      double product = 0.0;
      const auto pairs = k1_correlator(channel).pairs;
      const auto &a = solution.op(contact_id(vertex_leg(spins, pairs[0][0]), vertex_leg(spins, pairs[0][1])));
      const auto &b = solution.op(contact_id(vertex_leg(spins, pairs[1][0]), vertex_leg(spins, pairs[1][1])));
      for (Eigen::Index i = 0; i < a.rows(); i++)
        for (Eigen::Index j = 0; j < a.cols(); j++) product += std::abs(a(i, j) * b(j, i));
      EXPECT_LT(product, 1e-13) << channel_name(channel) << ' ' << configuration_name(spins);
    }
}

TEST(Correlators, SignsOfOrderings) {
  const Correlator correlator{{"a", true}, {"n", false}, {"b", true}, {"c", true}, {"d", true}};
  for (const auto &[names, sign, positions] : orderings(correlator)) {
    // Sort by exchanges of neighbours; the sign changes for two odd operators.
    auto list        = names;
    int expected     = 1;
    const auto place = [&correlator](const std::string &name) {
      return std::find_if(correlator.begin(), correlator.end(), [&name](const auto &op) { return op.name == name; }) - correlator.begin();
    };
    for (std::size_t pass = 0; pass < list.size(); pass++)
      for (std::size_t i = 0; i + 1 < list.size(); i++)
        if (place(list[i]) > place(list[i + 1])) {
          if (list[i] != "n" && list[i + 1] != "n") expected = -expected;
          std::swap(list[i], list[i + 1]);
        }
    EXPECT_EQ(sign, expected);
  }
}

class SelfEnergyEstimators : public testing::TestWithParam<std::pair<const char *, Model>> {};

TEST_P(SelfEnergyEstimators, EqualDysonOnMatsubaraFrequencies) {
  const auto &model = GetParam().second;
  const Solution solution(model);
  for (const auto merge : {Merge::averaged, Merge::per_z}) {
    const auto spectra = spectra_of({solution.psf_file(required_psfs())}, {.merge = merge});
    EXPECT_LT(spectra.diagnostics().sum_rule_residual, 1e-12);
    EXPECT_LT(spectra.diagnostics().detailed_balance_residual, 1e-12);
    const auto result = evaluate_matsubara(spectra, 20);
    double largest = 0.0;
    for (const std::size_t s : {0, 1})
      for (std::size_t i = 0; i < result.fermionic.size(); i++) {
        const auto &spin    = result.spins[s];
        const auto expected = dyson(model, s, Complex(0.0, result.fermionic[i]), spin.G[i](0, 0));
        // The Dyson equation itself loses digits in the subtraction of the inverse Green functions.
        const double tolerance = 1e-12 * std::max(1.0, std::abs(1.0 / spin.G[i](0, 0))) * std::max(1.0, 1.0 / model.T);
        for (const auto &sigma : {spin.symmetric[i](0, 0), spin.left[i](0, 0), spin.right[i](0, 0)}) {
          EXPECT_LT(std::abs(sigma - expected), tolerance) << s << ' ' << i;
          largest = std::max(largest, std::abs(sigma - expected));
        }
        EXPECT_GE(spin.condition_G[i], 1.0 - 1e-12);
        EXPECT_GE(spin.condition_symmetric[i], 1.0 - 1e-12);
      }
    RecordProperty(merge == Merge::averaged ? "residual" : "residual_per_z", std::to_string(std::log10(largest)));
  }
}

// A Lorentzian with constant width evaluates the correlators at omega + i gamma, where the equations of motion are exact.
TEST_P(SelfEnergyEstimators, EqualDysonAboveTheRealAxis) {
  const auto &model = GetParam().second;
  const auto spectra = spectra_of({Solution(model).psf_file(required_psfs())});
  const double gamma = 0.05;
  const auto result  = evaluate_keldysh(spectra, logarithmic_mesh(0.01, 1.5, 5), {Broadening::Kernel::lorentzian, 0.0, gamma});
  for (const std::size_t s : {0, 1})
    for (std::size_t i = 0; i < result.fermionic.size(); i++) {
      const auto &spin = result.spins[s];
      const auto omega = result.fermionic[i];
      const auto retarded = dyson(model, s, Complex(omega, gamma), spin.G[i](1, 0)), advanced = dyson(model, s, Complex(omega, -gamma), spin.G[i](0, 1));
      const double tolerance = 1e-11 * std::max(1.0, std::abs(1.0 / spin.G[i](1, 0)));
      for (const auto &sigma : {spin.symmetric[i], spin.left[i], spin.right[i]}) {
        EXPECT_LT(std::abs(sigma(0, 1) - retarded), tolerance);
        EXPECT_LT(std::abs(sigma(1, 0) - advanced), tolerance);
        EXPECT_LT(std::abs(sigma(1, 1)), tolerance);
      }
    }
}

Model atomic_limit(const double T) { return SmallSiam::generic_model(0.5, T, false, 0); }

// Symmetric under spin and charge rotations: every bosonic contact has transitions of zero energy.
Model degenerate_model(const double T) {
  auto model = SmallSiam::generic_model(0.6, T, false, 1);
  for (auto &h : model.h) {
    h(0, 0) = -0.3;
    h(1, 1) = 0.0;
  }
  return model;
}

INSTANTIATE_TEST_SUITE_P(Models, SelfEnergyEstimators,
                         testing::Values(std::pair{"complex", SmallSiam::generic_model(0.4, 0.05)}, std::pair{"real", SmallSiam::generic_model(0.4, 0.05, false)},
                                         std::pair{"cold", SmallSiam::generic_model(0.7, 1e-3)}, std::pair{"hot", SmallSiam::generic_model(0.4, 5.0)},
                                         std::pair{"atomic", atomic_limit(0.1)}, std::pair{"degenerate", degenerate_model(0.02)},
                                         std::pair{"noninteracting", SmallSiam::generic_model(0.0, 0.1)},
                                         std::pair{"attractive", SmallSiam::generic_model(-0.5, 0.1)}),
                         [](const auto &test) { return std::string(test.param.first); });

// Independent isothermal response d<A>/d lambda for H + lambda (B + B^dag), by numerical differentiation of the thermal average.
double static_response(const Model &model, const std::string &A, const std::string &B, const bool hermitian) {
  const auto value = [&](const double lambda) {
    const Solution perturbed(model, [&](const auto &ops) {
      const Matrix &b = ops.at(B);
      return Matrix(lambda * (hermitian ? b : Matrix(b + b.adjoint())));
    });
    // The operators q of 'perturbed' are those of the interaction alone.
    return perturbed.expectation_value(A).real();
  };
  const double h = 1e-3 * model.T;
  return (8.0 * (value(h) - value(-h)) - (value(2 * h) - value(-2 * h))) / (12.0 * h);
}

// K_1 at zero transfer frequency is a static susceptibility, including the anomalous term and the disconnected part.
TEST(K1, StaticValuesAreIsothermalSusceptibilities) {
  // With zero hybridization and 2 epsilon + U = 0 the pair and the spin contacts connect states with exactly equal energies.
  auto degenerate_atom   = atomic_limit(0.05);
  degenerate_atom.h[0](0, 0) = degenerate_atom.h[1](0, 0) = -0.25;
  for (const auto &model : {SmallSiam::generic_model(0.4, 0.05), SmallSiam::generic_model(0.4, 2.0), degenerate_model(0.02), degenerate_atom}) {
    const auto result = evaluate_matsubara(spectra_of({Solution(model).psf_file(required_psfs())}), 2);
    const std::size_t zero = 2; // position of omega = 0
    ASSERT_EQ(result.bosonic[zero], 0.0);
    for (const auto &[key, values] : result.k1) {
      const auto [channel, configuration] = key;
      const auto operators                = k1_operators(channel, spin_configurations[configuration]);
      const auto expected = k1_correlator(channel).sign * static_response(model, operators[0].name, operators[1].name, has_expectation_value(operators[1].name));
      EXPECT_NEAR(values[zero](0, 0).real(), expected, 1e-8 * std::max(1.0, std::abs(expected)))
        << channel_name(channel) << ' ' << configuration_name(spin_configurations[configuration]);
      EXPECT_LT(std::abs(values[zero](0, 0).imag()), 1e-10);
    }
  }
}

// At other frequencies: Fourier integral of the time-ordered correlator -<T A(tau) B(0)>.
TEST(K1, DynamicValuesAreFourierIntegrals) {
  using Gauss      = boost::math::quadrature::gauss<double, 30>;
  const auto model = SmallSiam::generic_model(0.4, 0.2);
  const Solution solution(model);
  const auto result = evaluate_matsubara(spectra_of({solution.psf_file(required_psfs())}), 3);
  const double beta = 1.0 / model.T;
  for (const auto &[key, values] : result.k1) {
    const auto [channel, configuration] = key;
    const auto operators                = k1_operators(channel, spin_configurations[configuration]);
    const auto &A = solution.op(operators[0].name), &B = solution.op(operators[1].name);
    const auto correlator = [&](const double tau) {
      Complex sum = 0.0;
      for (Eigen::Index i = 0; i < A.rows(); i++)
        for (Eigen::Index j = 0; j < A.cols(); j++)
          sum -= solution.rho()(i) * A(i, j) * B(j, i) * std::exp(tau * (solution.energies()(i) - solution.energies()(j)));
      return sum;
    };
    for (std::size_t i = 0; i < result.bosonic.size(); i++) {
      if (result.bosonic[i] == 0.0) continue;
      const double omega = -result.bosonic[i]; // frequency of the first contact
      Complex integral   = 0.0;
      for (std::size_t k = 0; k < Gauss::abscissa().size(); k++)
        for (const double x : {Gauss::abscissa()[k], -Gauss::abscissa()[k]}) {
          const double tau = 0.5 * beta * (1.0 + x);
          integral += 0.5 * beta * Gauss::weights()[k] * std::polar(1.0, omega * tau) * correlator(tau);
        }
      EXPECT_LT(std::abs(values[i](0, 0) - k1_correlator(channel).sign * integral), 1e-10)
        << channel_name(channel) << ' ' << configuration_name(spin_configurations[configuration]) << ' ' << i;
    }
  }
}

// Four-point vertex by brute force: all 24 orderings of the Lehmann sum, amputated with the exact Green functions. The leg
// frequencies must have no vanishing partial sums of an even number of legs; then there are no anomalous and no disconnected terms.
Complex exact_vertex(const Solution &solution, const Spectra &spectra, const SpinConfiguration &spins, const LegFrequencies &legs, const double unit) {
  std::array<Matrix, 4> ops;
  for (std::size_t i = 0; i < 4; i++) ops[i] = solution.op(d_id(vertex_leg(spins, i)));
  const auto size = ops[0].rows();
  std::array<std::size_t, 4> p{0, 1, 2, 3};
  Complex sum = 0.0;
  do {
    int sign = 1;
    for (std::size_t i = 0; i < 4; i++)
      for (std::size_t j = 0; j < i; j++)
        if (p[j] > p[i]) sign = -sign;
    const Complex w1(0.0, unit * legs[p[0]]), w2 = w1 + Complex(0.0, unit * legs[p[1]]), w3 = w2 + Complex(0.0, unit * legs[p[2]]);
    for (Eigen::Index a = 0; a < size; a++)
      for (Eigen::Index b = 0; b < size; b++) {
        const auto first = solution.rho()(a) * ops[p[0]](a, b) / (w1 - (solution.energies()(b) - solution.energies()(a)));
        if (std::abs(first) < 1e-18) continue;
        for (Eigen::Index c = 0; c < size; c++) {
          const auto second = first * ops[p[1]](b, c) / (w2 - (solution.energies()(c) - solution.energies()(a)));
          if (std::abs(second) < 1e-18) continue;
          for (Eigen::Index d = 0; d < size; d++)
            sum += static_cast<double>(sign) * second * ops[p[2]](c, d) * ops[p[3]](d, a) / (w3 - (solution.energies()(d) - solution.energies()(a)));
        }
      }
  } while (std::next_permutation(p.begin(), p.end()));
  for (std::size_t i = 0; i < 4; i++) {
    const double omega = unit * (i % 2 == 0 ? legs[i] : -legs[i]); // Eq. (95)
    sum /= evaluate_at(spectra.fermionic(static_cast<std::size_t>(spins[i]), 0, 0), Complex(0.0, omega)).value(0, 0);
  }
  return sum;
}

// Eq. (133): the difference to the exact vertex is of the order U^3, for all spins and channels and also in a magnetic field.
TEST(Vertex, CorrectToSecondOrder) {
  for (const auto parametrization : all_channels) {
    const std::array<double, 2> interactions{0.04, 0.02};
    std::array<std::vector<Complex>, 2> difference, second_order;
    for (const std::size_t u : {0, 1}) {
      const auto model = SmallSiam::generic_model(interactions[u], 0.25, true, 1);
      const Solution solution(model);
      const auto spectra = spectra_of({solution.psf_file(required_psfs())});
      const auto result  = evaluate_matsubara(spectra, 1, 4, {1, -3}, parametrization);
      for (std::size_t c = 0; c < spin_configurations.size(); c++)
        for (const std::size_t w : {0, 1})
          for (const auto &[i, j] : {std::pair{4, 6}, std::pair{1, 5}, std::pair{7, 3}}) {
            const auto &mesh = result.mesh;
            const auto legs  = leg_frequencies(parametrization, mesh.fermionic[static_cast<std::size_t>(i)], mesh.fermionic[static_cast<std::size_t>(j)], mesh.transfer[w]);
            EXPECT_EQ(legs[0] + legs[1] + legs[2] + legs[3], 0);
            if (std::any_of(all_channels.begin(), all_channels.end(), [&legs](const auto channel) { return transfer_frequency(channel, legs) == 0; })) continue;
            const auto exact = exact_vertex(solution, spectra, spin_configurations[c], legs, mesh.unit);
            const auto value = VertexSlice(result, w)(c, {0, 0, 0, 0})(i, j);
            difference[u].push_back(value - exact);
            second_order[u].push_back(value - bare_vertex(spin_configurations[c], model.U));
          }
    }
    ASSERT_GE(difference[0].size(), 18u);
    double largest = 0.0, smaller = 0.0, contribution = 0.0;
    for (std::size_t i = 0; i < difference[0].size(); i++) {
      largest      = std::max(largest, std::abs(difference[0][i]));
      smaller      = std::max(smaller, std::abs(difference[1][i]));
      contribution = std::max(contribution, std::abs(second_order[0][i]));
    }
    EXPECT_LT(largest, 0.2 * contribution);
    EXPECT_NEAR(std::log2(largest / smaller), 3.0, 0.2) << largest << ' ' << smaller;
    RecordProperty("exponent_" + channel_name(parametrization), std::to_string(std::log2(largest / smaller)));
  }
}

// Crossing symmetry, Eq. (C1): Gamma_1234 = -Gamma_1432.
TEST(Vertex, CrossingSymmetry) {
  const auto spectra = spectra_of({Solution(SmallSiam::generic_model(0.4, 0.1)).psf_file(required_psfs())});
  // In the t parametrization with nu, nu', omega the exchange of the legs 2 and 4 gives the a parametrization.
  const auto t = evaluate_matsubara(spectra, 1, 3, {2}, Channel::t), a = evaluate_matsubara(spectra, 1, 3, {2}, Channel::a);
  for (std::size_t c = 0; c < spin_configurations.size(); c++) {
    const auto &s = spin_configurations[c];
    const SpinConfiguration exchanged{s[0], s[3], s[2], s[1]};
    const auto e = static_cast<std::size_t>(std::find(spin_configurations.begin(), spin_configurations.end(), exchanged) - spin_configurations.begin());
    ASSERT_LT(e, spin_configurations.size());
    const Matrix sum = VertexSlice(t, 0)(c, {0, 0, 0, 0}) + VertexSlice(a, 0)(e, {0, 0, 0, 0});
    EXPECT_LT(sum.cwiseAbs().maxCoeff(), 1e-12);
  }
}

// A selection of spin components, and different frequencies nu and nu', give a part of the complete result, from a part of the PSFs.
TEST(Vertex, SelectedComponents) {
  const Solution solution(SmallSiam::generic_model(0.4, 0.1));
  const auto all = evaluate_matsubara(spectra_of({solution.psf_file(required_psfs())}), 1, 4, {-1, 0});
  for (const auto &components : {Components{2}, Components{1, 4}}) {
    const auto request = required_psfs(2, components);
    EXPECT_LT(request.size(), required_psfs().size());
    const auto spectra = spectra_of({solution.psf_file(request)}, {.components = components});
    const auto part    = evaluate_matsubara(spectra, 1, matsubara_vertex_mesh(spectra.T(), {-4, 0, 3}, {-1, 2}, {-1, 0}));
    for (const std::size_t w : {0, 1})
      for (std::size_t c = 0; c < spin_configurations.size(); c++) {
        if (std::find(components.begin(), components.end(), c) == components.end()) {
          EXPECT_THROW(static_cast<void>(VertexSlice(part, w)(c, {0, 0, 0, 0})), std::invalid_argument);
          continue;
        }
        const Matrix expected = VertexSlice(all, w)(c, {0, 0, 0, 0}), value = VertexSlice(part, w)(c, {0, 0, 0, 0});
        ASSERT_EQ(value.rows(), 3);
        ASSERT_EQ(value.cols(), 2);
        for (const auto &[i, n] : {std::pair{0, 0}, std::pair{1, 4}, std::pair{2, 7}})
          for (const auto &[j, m] : {std::pair{0, 3}, std::pair{1, 6}}) EXPECT_EQ(value(i, j), expected(n, m));
      }
  }
}

// The stored frequencies omega_r are those of the points of the mesh, without repetitions, also if the mesh is not contiguous.
TEST(Vertex, TransferFrequencies) {
  for (const auto parametrization : all_channels) {
    const VertexMesh mesh{parametrization, {-41, -3, 1, 7, 99}, {-5, 1, 33}, {-10, 0, 4}, 0.1};
    for (const auto r : all_channels) {
      std::set<int> expected;
      for (const int nu : mesh.fermionic)
        for (const int nu_prime : mesh.fermionic_prime)
          for (const int omega : mesh.transfer) expected.insert(transfer_frequency(r, leg_frequencies(parametrization, nu, nu_prime, omega)));
      EXPECT_EQ(transfer_frequencies(r, mesh), std::vector<int>(expected.begin(), expected.end()));
      if (r == parametrization) { EXPECT_EQ(transfer_frequencies(r, mesh), mesh.transfer); }
    }
  }
}

// Contour components: D_kc of Eq. (68) for k = 1, 2 and c = -, + (0, 1).
double keldysh_rotation(const int k, const int c) { return (k == 0 && c == 1 ? -1.0 : 1.0) / std::sqrt(2.0); }

std::array<Complex, 16> contour_components(const std::array<Complex, 16> &keldysh) {
  std::array<Complex, 16> result{};
  const auto components = vertex_components(true);
  for (std::size_t c = 0; c < 16; c++)
    for (std::size_t k = 0; k < 16; k++) {
      Complex term = keldysh[k];
      for (std::size_t leg = 0; leg < 4; leg++) term *= keldysh_rotation(components[k][leg], components[c][leg]);
      result[c] += term;
    }
  return result;
}

// In the contour basis the bare vertex is local, U on the forward and -U on the backward branch. In K_1 the two legs of a contact are
// on the same branch, and the value is the contour component of the correlator of the contacts, with a sign for each contact on
// the backward branch.
TEST(Vertex, KeldyshStructure) {
  const auto components = vertex_components(true);
  const SpinConfiguration spins{Spin::up, Spin::up, Spin::down, Spin::down};
  std::array<Complex, 16> bare{};
  for (std::size_t k = 0; k < 16; k++) bare[k] = bare_vertex_component(spins, 0.7, true, components[k]);
  const auto bare_contour = contour_components(bare);
  for (std::size_t c = 0; c < 16; c++) EXPECT_NEAR(bare_contour[c].real(), c == 0 ? 0.7 : c == 15 ? -0.7 : 0.0, 1e-15);

  Block correlator(2, 2);
  correlator << Complex(0.0), Complex(0.3, 0.7), Complex(-0.2, 1.1), Complex(0.4, -0.9);
  for (const auto channel : all_channels) {
    const auto pairs = k1_correlator(channel).pairs;
    std::array<Complex, 16> k1{};
    for (std::size_t k = 0; k < 16; k++) k1[k] = k1_component(correlator, channel, components[k]);
    const auto contour = contour_components(k1);
    for (std::size_t c = 0; c < 16; c++) {
      const auto &legs = components[c];
      Complex expected = 0.0;
      if (legs[pairs[0][0]] == legs[pairs[0][1]] && legs[pairs[1][0]] == legs[pairs[1][1]]) {
        const int c1 = legs[pairs[0][0]], c2 = legs[pairs[1][0]];
        for (const int k1_index : {0, 1})
          for (const int k2_index : {0, 1}) expected += correlator(k1_index, k2_index) * keldysh_rotation(k1_index, c1) * keldysh_rotation(k2_index, c2);
        if (c1 != c2) expected = -expected;
      }
      EXPECT_LT(std::abs(contour[c] - expected), 1e-15) << channel_name(channel) << ' ' << c;
    }
  }
}

TEST(Vertex, KeldyshComponents) {
  const auto model   = SmallSiam::generic_model(0.4, 0.1);
  const auto spectra = spectra_of({Solution(model).psf_file(required_psfs())});
  const Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.05};
  const auto result     = evaluate_keldysh(spectra, {-0.4, 0.0, 0.4}, broadening, 2, 0.2, {-1, 0}, Channel::t);
  const auto components = vertex_components(true);
  EXPECT_EQ(component_name(components[15]), "2222");
  for (const std::size_t w : {0, 1})
    for (std::size_t c = 0; c < spin_configurations.size(); c++) {
      const auto component = VertexSlice(result, w)(c, components[15]);
      ASSERT_EQ(component.size(), 25);
      EXPECT_EQ(component.cwiseAbs().maxCoeff(), 0.0); // causality
    }
  // Gamma^1222 is assembled from the retarded components of the channels, here with K_1^t from the bosonic mesh.
  const auto &k1 = result.k1.at({Channel::t, 2});
  const auto wide = evaluate_keldysh(spectra, {-0.4, 0.0, 0.4}, broadening, 1, 0.4, {-1, 0, 1}, Channel::t);
  for (const std::size_t w : {0, 1, 2}) {
    EXPECT_EQ(wide.bosonic[w], 0.4 * wide.mesh.transfer[w]);
    Complex expected = 0.5 * bare_vertex(spin_configurations[2], model.U) + 0.5 * k1[w](1, 0);
    const auto legs  = leg_frequencies(Channel::t, 1, 0, wide.mesh.transfer[w]);
    for (const auto channel : {Channel::p, Channel::a}) {
      const auto operators = k1_operators(channel, spin_configurations[2]);
      const auto &both     = spectra.bosonic();
      const auto it        = std::find_if(both.begin(), both.end(), [channel](const auto &item) { return item.first == std::pair{channel, std::size_t{2}}; });
      ASSERT_NE(it, both.end());
      const auto value = keldysh_values({&it->second}, {-0.4 * transfer_frequency(channel, legs)}, broadening)[0][0].value;
      // Legs with k = 1, 2, 2, 2: the pair with leg 1 has k_ij = 2, the other pair k_kl = 1.
      expected += 0.5 * k1_correlator(channel).sign * value(1, 0);
    }
    EXPECT_LT(std::abs(VertexSlice(wide, w)(2, components[7])(2, 1) - expected), 1e-13);
  }
}

// Blocks of frequencies, with an incomplete last block, against single ones, and the number of threads.
TEST(Threads, MatsubaraValues) {
  const auto spectra = spectra_of({Solution(SmallSiam::generic_model(0.4, 0.05)).psf_file(required_psfs())});
  std::vector<double> fermionic, bosonic;
  for (int n = -700; n < 751; n++) {
    fermionic.push_back((2 * n + 1) * std::numbers::pi * spectra.T());
    bosonic.push_back(2 * n * std::numbers::pi * spectra.T());
  }
  SpectrumList correlators, contacts;
  for (std::size_t kind = 0; kind < 4; kind++) correlators.push_back(&spectra.fermionic(0, kind, 0));
  for (const auto &item : spectra.bosonic()) contacts.push_back(&item.second);
  for (const auto &[list, omega] : {std::pair{&correlators, &fermionic}, std::pair{&contacts, &bosonic}}) {
    const auto one = matsubara_values(*list, *omega, spectra.T(), 1), several = matsubara_values(*list, *omega, spectra.T(), 5);
    for (std::size_t s = 0; s < list->size(); s++)
      for (std::size_t i = 0; i < omega->size(); i++) {
        EXPECT_EQ(one[s][i].value(0, 0), several[s][i].value(0, 0));
        EXPECT_EQ(one[s][i].condition, several[s][i].condition);
        const auto expected = (*omega)[i] == 0.0 ? static_value(*(*list)[s], spectra.T()) : evaluate_at(*(*list)[s], Complex(0.0, (*omega)[i]));
        EXPECT_LT(std::abs(one[s][i].value(0, 0) - expected.value(0, 0)), 1e-13 * std::abs(expected.value(0, 0)) * expected.condition);
      }
  }
}

// The binned files converge to the exact poles.
TEST(Binning, ConvergesToExactPoles) {
  const auto model = SmallSiam::generic_model(0.4, 0.02);
  const auto poles = Solution(model).psf_file(required_psfs());
  const auto exact = evaluate_matsubara(spectra_of({poles}), 10);
  std::vector<double> sigma_error, k1_error;
  for (const int n_dec : {8, 16, 32, 64}) {
    const auto spectra = spectra_of({SmallSiam::binned(poles, LogGrid(n_dec, model.T / 20, 4.0))});
    EXPECT_LT(spectra.diagnostics().sum_rule_residual, 1e-12);
    EXPECT_EQ(spectra.diagnostics().clamped_weight, 0.0);
    const auto result = evaluate_matsubara(spectra, 10);
    sigma_error.push_back(0.0);
    k1_error.push_back(0.0);
    for (const std::size_t s : {0, 1})
      for (std::size_t i = 0; i < exact.fermionic.size(); i++)
        for (const auto member : {&SpinResult::symmetric, &SpinResult::left, &SpinResult::right})
          sigma_error.back() = std::max(sigma_error.back(), std::abs((result.spins[s].*member)[i](0, 0) - (exact.spins[s].*member)[i](0, 0)));
    for (const auto &[key, values] : exact.k1)
      for (std::size_t i = 0; i < values.size(); i++) k1_error.back() = std::max(k1_error.back(), std::abs(result.k1.at(key)[i](0, 0) - values[i](0, 0)));
  }
  RecordProperty("self_energy", testing::PrintToString(sigma_error));
  RecordProperty("K1", testing::PrintToString(k1_error));
  EXPECT_LT(sigma_error.back(), 1e-3);
  EXPECT_LT(k1_error.back(), 1e-2);
  EXPECT_LT(sigma_error.back(), sigma_error.front() / 20.0) << testing::PrintToString(sigma_error);
  EXPECT_LT(k1_error.back(), k1_error.front() / 20.0) << testing::PrintToString(k1_error);
}

// Energies far below the first grid point: the response of a file with such bins is still that of zero energy.
TEST(Binning, SmallEnergiesAtZeroFrequency) {
  auto model    = degenerate_model(0.05);
  model.h[0](0, 0) -= 1e-7; // splits all degenerate bosonic transitions
  const auto poles = Solution(model).psf_file(required_psfs());
  const auto exact = evaluate_matsubara(spectra_of({poles}), 1), binned = evaluate_matsubara(spectra_of({SmallSiam::binned(poles, LogGrid(128, model.T / 20, 4.0))}), 1);
  for (const auto &[key, values] : exact.k1) {
    const auto expected = values[1](0, 0);
    EXPECT_LT(std::abs(binned.k1.at(key)[1](0, 0) - expected), 1e-3 * std::max(0.1, std::abs(expected))) << channel_name(key.first) << ' ' << key.second;
  }
}

TEST(Merging, OrderOfAveraging) {
  const auto model_1 = SmallSiam::generic_model(0.4, 0.05);
  auto model_2       = model_1;
  model_2.h[0](0, 1) = model_2.h[0](1, 0) = 0.3;
  model_2.h[1](1, 1) = 0.1;
  const auto file_1 = Solution(model_1).psf_file(required_psfs(), 0.5), file_2 = Solution(model_2).psf_file(required_psfs(), 1.0);
  const auto one = evaluate_matsubara(spectra_of({file_1}), 3), two = evaluate_matsubara(spectra_of({file_2}), 3);
  const auto averaged = evaluate_matsubara(spectra_of({file_2, file_1}), 3), per_z = evaluate_matsubara(spectra_of({file_1, file_2}, {.merge = Merge::per_z}), 3);
  double difference = 0.0;
  for (const std::size_t s : {0, 1})
    for (std::size_t i = 0; i < one.fermionic.size(); i++) {
      const auto &a = one.spins[s], &b = two.spins[s];
      const auto mean = [i](const std::vector<Block> &x, const std::vector<Block> &y) { return 0.5 * (x[i](0, 0) + y[i](0, 0)); };
      EXPECT_LT(std::abs(per_z.spins[s].symmetric[i](0, 0) - mean(a.symmetric, b.symmetric)), 1e-13);
      const auto G = mean(a.G, b.G), F_L = mean(a.F_L, b.F_L), F_R = mean(a.F_R, b.F_R), I = mean(a.I, b.I);
      EXPECT_LT(std::abs(averaged.spins[s].symmetric[i](0, 0) - (0.5 * (a.hartree + b.hartree) + I - F_L * F_R / G)), 1e-13);
      EXPECT_LT(std::abs(averaged.spins[s].left[i](0, 0) - F_L / G), 1e-13);
      EXPECT_LT(std::abs(per_z.spins[s].G[i](0, 0) - averaged.spins[s].G[i](0, 0)), 1e-13);
      difference = std::max(difference, std::abs(per_z.spins[s].symmetric[i](0, 0) - averaged.spins[s].symmetric[i](0, 0)));
    }
  EXPECT_GT(difference, 1e-5); // otherwise the test does not distinguish the orders
  // The disconnected part is subtracted for each z, also at zero frequency where it is multiplied by 1/T.
  for (const auto &[key, values] : averaged.k1)
    for (std::size_t i = 0; i < values.size(); i++)
      EXPECT_LT(std::abs(values[i](0, 0) - 0.5 * (one.k1.at(key)[i](0, 0) + two.k1.at(key)[i](0, 0))), 1e-12);
}

// Several request subsets of one z, in any order, and PSFs whose disconnected part has been subtracted by the solver.
TEST(Merging, SubsetsAndConnectedEntries) {
  const auto complete = Solution(SmallSiam::generic_model(0.4, 0.05)).psf_file(required_psfs());
  auto first = complete, second = complete;
  first.entries.clear();
  second.entries.clear();
  for (std::size_t k = 0; k < complete.entries.size(); k++) (k % 3 == 0 ? first : second).entries.push_back(complete.entries[k]);
  auto connected = complete;
  for (auto &entry : connected.entries) {
    if (entry.axes() != 1 || !has_expectation_value(entry.operators[0]) || !has_expectation_value(entry.operators[1])) continue;
    Complex product = 1.0;
    for (const auto &name : entry.operators)
      for (const auto &other : complete.entries)
        if (other.operators == OperatorNames{name}) product *= other.weights[0];
    entry.energies.push_back(0.0);
    entry.weights.push_back(-product);
    entry.connected = true;
  }
  const auto expected = evaluate_matsubara(spectra_of({complete}), 2);
  for (const auto &files : {std::vector{second, first}, std::vector{connected}}) {
    const auto result = evaluate_matsubara(spectra_of(files), 2);
    for (const auto &[key, values] : expected.k1)
      for (std::size_t i = 0; i < values.size(); i++) EXPECT_LT(std::abs(result.k1.at(key)[i](0, 0) - values[i](0, 0)), 1e-12);
  }
}

void expect_error(const std::vector<NRG::mpnrg::PsfFile> &files, const std::string &message) {
  try {
    static_cast<void>(spectra_of(files));
    ADD_FAILURE() << "accepted: " << message;
  } catch (const std::runtime_error &e) {
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
  }
}

TEST(Merging, RejectsInconsistentFiles) {
  const auto good  = Solution(SmallSiam::generic_model(0.4, 0.05, true, 1)).psf_file(required_psfs(), 0.5);
  const auto other = [&good](const auto &change) {
    auto file = good;
    file.z    = 1.0;
    change(file);
    return std::vector{good, file};
  };
  EXPECT_NO_THROW(static_cast<void>(spectra_of(other([](auto &) {}))));
  expect_error(other([](auto &f) { f.z = 0.5; }), "more than once");
  expect_error(other([](auto &f) { f.T *= 1.01; }), "T is");
  expect_error(other([](auto &f) { f.U = 0.3; }), "U is");
  expect_error(other([](auto &f) { f.Lambda = 2; }), "Lambda is");
  expect_error(other([](auto &f) { f.interaction = "H_int = U (n_up-1/2) (n_down-1/2)"; }), "interaction");
  expect_error(other([](auto &f) { f.complex_scalar = false; }), "complex");
  expect_error(other([](auto &f) { f.operators[0].charge += 1; }), "quantum numbers");
  expect_error(other([](auto &f) { f = SmallSiam::binned(f, LogGrid(8, 1e-3, 4.0)); }), "bins");
  expect_error(other([](auto &f) { f.entries.pop_back(); }), "missing");
  expect_error(other([](auto &f) { f.entries.back().weights.front() += 0.1; }), "add up");
  // A consistent change of the sign or of the normalization violates the anticommutators.
  expect_error(other([](auto &f) {
                 for (auto &entry : f.entries)
                   if (entry.operators == OperatorNames{"d_up", "ddag_up"}) {
                     for (auto &w : entry.weights) w *= -1.0;
                     entry.total_weight *= -1.0;
                   }
               }),
               "anticommutators");
  auto a = good, b = good;
  a.entries.resize(5);
  b.entries.erase(b.entries.begin(), b.entries.begin() + 5);
  a.strings["snapshot"] = "1";
  b.strings["snapshot"] = "2";
  expect_error({a, b}, "snapshot");
  b.strings["snapshot"] = "1";
  EXPECT_NO_THROW(static_cast<void>(spectra_of({a, b})));
  const auto g1 = SmallSiam::binned(good, LogGrid(8, 1e-3, 4.0));
  auto g2 = SmallSiam::binned(good, LogGrid(8, 1.1e-3, 4.0));
  g2.z    = 1.0;
  expect_error({g1, g2}, "grid point");
  auto g3 = SmallSiam::binned(good, LogGrid(4, 1e-3, 4.0));
  g3.z    = 1.0;
  expect_error({g1, g3}, "per decade");
  // The grids of two twists may end at different energies.
  auto g4 = SmallSiam::binned(good, LogGrid(8, 1e-3, 40.0));
  g4.z    = 1.0;
  ASSERT_GT(g4.M, g1.M);
  EXPECT_NO_THROW(static_cast<void>(spectra_of({g1, g4})));
  EXPECT_NO_THROW(static_cast<void>(spectra_of({g4, g1})));
  auto shifted = good;
  shifted.interaction = "H_int = U (n_up-1/2) (n_down-1/2)";
  expect_error({shifted}, "operators q");
  shifted         = good;
  shifted.symtype = "QS";
  expect_error({shifted}, "QSZ");
}

TEST(Merging, EachRequestedPsfIsUsed) {
  const auto good = Solution(SmallSiam::generic_model(0.4, 0.05, false, 0)).psf_file(required_psfs());
  for (std::size_t k = 0; k < good.entries.size(); k++) {
    auto file = good;
    file.entries.erase(file.entries.begin() + static_cast<std::ptrdiff_t>(k));
    expect_error({file}, "missing");
  }
}

// At a zero of G the self-energy diverges. The result must not be regularized, and the condition numbers must show it.
TEST(Conditioning, ZeroOfTheGreenFunction) {
  Block one(1, 1), zero(1, 1);
  one << 1.0;
  zero << 1e-13;
  const auto sigma = estimate_self_energy(zero, one, one, one, 0.5);
  EXPECT_NEAR(sigma.symmetric(0, 0).real() / -1e13, 1.0, 1e-9);
  const TwoPointSpectrum spectrum{-1, {{-1.0, 0.25, 0.25}, {1.0, 0.25, 0.25 + 1e-12}}};
  const auto sample = evaluate_at(spectrum, 0.0);
  EXPECT_NEAR(sample.condition / 1e12, 1.0, 1e-3);
  // Cancellation between I + H and the reducible term
  const auto cancelled = estimate_self_energy(one, one, one, one, 1e-9);
  EXPECT_NEAR(cancelled.condition / 2e9, 1.0, 1e-3);
}

} // namespace
