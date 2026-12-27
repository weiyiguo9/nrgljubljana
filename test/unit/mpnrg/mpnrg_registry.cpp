// Seed operators d, q, n and the contacts of the single-orbital Anderson model (c++/mpnrg/registry.hpp)

#include <filesystem>
#include <limits>

#include <cmake_configure.hpp>
#include <read-input.hpp>

#include "mpnrg_chain.hpp"

using namespace mpnrg_test;

template<typename S> class MpnrgRegistry : public ::testing::Test {};
using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgRegistry, ScalarTypes);

namespace {

constexpr double exact = 1e-13;

Leg opposite(const Leg &leg) { return {leg.spin == Spin::up ? Spin::down : Spin::up, leg.dagger}; }

// Closed forms derived from q_s = U n_s' d_s, written with d and d^dag only
template<scalar S> TransferOperator<S> closed_contact(const AndersonOperators<S> &ops, const Leg &a, const Leg &b) {
  if (a.dagger) return adjoint(closed_contact(ops, conjugate(a), conjugate(b)));
  const S U = ops.U;
  if (a.spin == b.spin && !b.dagger) return {{-2, a.spin == Spin::up ? -2 : 2}, Parity::even};
  if (a.spin == b.spin) return U * product(ops.d(conjugate(opposite(a))), ops.d(opposite(a)));
  if (b.dagger) return -U * product(ops.d(b), ops.d(a));
  return U * product(ops.d(b), ops.d(a));
}

template<scalar S> double closed_form_residual(const AndersonOperators<S> &ops) {
  double residual = 0;
  for (const auto &a : all_legs)
    for (const auto &b : all_legs) residual = std::max(residual, max_abs(ops.contact(a, b) - closed_contact(ops, a, b)));
  return residual;
}

} // namespace

TYPED_TEST(MpnrgRegistry, closed_forms) {
  using S = TypeParam;
  Chain<S> chain;
  const double U = Chain<S>::U;
  const auto ops = make_anderson_operators(chain.seed_operators, chain.seed, U);
  EXPECT_EQ(ops.U, U);
  EXPECT_EQ(ops.operators.size(), 26u);
  check("seed CAR", ops.car_residual, exact);
  check("seed {[d_up, H], d_down} = {q_up, d_down}", ops.interaction_residual, exact);
  check("contacts - closed forms", closed_form_residual(ops), exact);

  // Independent matrix elements between Fock states
  const auto H_int = U * chain.fock_operator(Chain<S>::interaction(), {0, 0}, Parity::even);
  double fock = 0, commutator = 0, jacobi = 0;
  for (const auto spin : both_spins) {
    const Leg leg{spin, false};
    const auto other = opposite(leg).spin;
    const Transfer transfer{-1, spin == Spin::up ? -1 : 1};
    const auto c = shell::c(impurity, spin);
    const auto n_other = shell::number(impurity, other);
    fock = std::max({fock, max_abs(ops.d(leg) - chain.fock_operator(c, transfer, Parity::odd)),
                     max_abs(ops.n(spin) - chain.fock_operator(shell::number(impurity, spin), {0, 0}, Parity::even)),
                     max_abs(ops.q(leg) - chain.fock_operator(U * shell::product(n_other, c), transfer, Parity::odd))});
    commutator = std::max({commutator, max_abs(ops.q(leg) - graded_commutator(ops.d(leg), H_int)),
                           max_abs(ops.q(conjugate(leg)) - graded_commutator(H_int, ops.d(conjugate(leg))))});
  }
  // [{d_a, d_b}, H_int] = 0; the sign follows from q = [d, H_int], q^dag = [H_int, d^dag].
  for (const auto &a : all_legs)
    for (const auto &b : all_legs) {
      const S sign = a.dagger == b.dagger ? -1.0 : 1.0;
      jacobi = std::max(jacobi, max_abs(ops.contact(a, b) - sign * ops.contact(b, a)));
    }
  check("d, n, q - Fock space", fock, exact);
  check("q = [d, H_int], q^dag = [H_int, d^dag]", commutator, exact);
  check("{q_a, d_b} = +-{d_a, q_b}", jacobi, exact);

  std::size_t vanishing = 0;
  for (const auto &a : all_legs)
    for (const auto &b : all_legs) {
      const auto &contact = ops.contact(a, b);
      EXPECT_EQ(contact.transfer(), ops.d(a).transfer() + ops.d(b).transfer());
      EXPECT_EQ(contact.parity(), Parity::even);
      vanishing += contact.empty();
    }
  EXPECT_EQ(vanishing, 4u); // {q_s, d_s} and adjoints
  EXPECT_EQ(ops.contact(up, down).transfer(), (Transfer{-2, 0}));
  EXPECT_EQ(ops.contact(up, down_dag).transfer(), (Transfer{0, -2}));
}

// Every requested name against its canonical form, both as matrices in the seed
TYPED_TEST(MpnrgRegistry, canonical_forms) {
  using S = TypeParam;
  Chain<S> chain;
  const auto ops = make_anderson_operators(chain.seed_operators, chain.seed);
  EXPECT_EQ(ops.canonical.size(), 8u);
  const auto pair = chain.fock_operator(shell::product(shell::c(impurity, Spin::down), shell::c(impurity, Spin::up)), {-2, 0}, Parity::even);
  const auto flip = chain.fock_operator(shell::product(shell::cdag(impurity, Spin::down), shell::c(impurity, Spin::up)), {0, -2}, Parity::even);
  check("d_down d_up, d^dag_down d_up - Fock space",
        std::max(max_abs(ops.canonical.at(pair_id) - pair), max_abs(ops.canonical.at(flip_id) - flip)), exact);
  const auto forms = canonical_forms(ops.U);
  const auto names = adjoint_names();
  ASSERT_EQ(forms.size(), names.size());
  double residual = 0;
  for (const auto &name : names | ranges::views::keys) {
    const auto &form = forms.at(name);
    const auto &op = ops.operators.at(name);
    if (form.coefficient == 0) {
      EXPECT_TRUE(op.empty()) << name;
      continue;
    }
    EXPECT_FALSE(op.empty()) << name;
    const auto &canonical = ops.canonical.at(form.id);
    residual = std::max(residual, max_abs(op - S(form.coefficient) * (form.adjoint ? adjoint(canonical) : canonical)));
  }
  check("26 operators - coefficients times canonical operators", residual, exact);
}

// The seed written by the initializer for a SIAM with U=1
TYPED_TEST(MpnrgRegistry, seed_from_data_file) {
  using S = TypeParam;
  Params P;
  P.silent = true;
  P.symtype = "QSZ";
  P.discretization = "Z";
  P.Lambda = 4.0;
  P.z = 0.25;
  P.ops = "n_d A_d";
  const InputData<S> input(P, (std::filesystem::path(PROJECT_SOURCE_DIR) / "test" / "c++" / "test201_dmnrg_spec" / "data").string());
  const auto &seed = input.operators;
  const auto &diag = input.diag;
  const auto ops = make_anderson_operators(seed, diag, 1.0);
  check("data file: CAR", ops.car_residual, exact);
  check("data file: {[d_up, H], d_down} = {q_up, d_down}", ops.interaction_residual, 1e-12);
  check("data file: contacts - closed forms", closed_form_residual(ops), exact);
  const TransferOperator<S> n_d({0, 0}, Parity::even, seed.ops.at("n_d"));
  check("data file: n_up + n_down - n_d", max_abs(ops.n(Spin::up) + ops.n(Spin::down) - n_d), exact);
  EXPECT_THROW(static_cast<void>(make_anderson_operators(seed, diag, 1.001)), std::invalid_argument);
  EXPECT_EQ(make_anderson_operators(seed, diag).U, 1.0); // determined from the seed
}

TYPED_TEST(MpnrgRegistry, rejects_invalid_seed) {
  using S = TypeParam;
  Chain<S> chain;
  const double U = Chain<S>::U;
  const auto &A_d = chain.seed_operators.opd.at("A_d");
  const auto make = [](const MatrixElements<S> &op, const DiagInfo<S> &diag, const double interaction) {
    static_cast<void>(make_anderson_operators(op, diag, interaction));
  };
  EXPECT_NO_THROW(make(A_d, chain.seed, U));
  EXPECT_THROW(static_cast<void>(make_anderson_operators(Operators<S>(), chain.seed, U)), std::invalid_argument); // no A_d
  EXPECT_THROW(make(A_d, chain.seed, 1.01 * U), std::invalid_argument);                                             // wrong U
  EXPECT_THROW(make(A_d, chain.seed, std::numeric_limits<double>::quiet_NaN()), std::invalid_argument);

  auto scaled = A_d; // wrong normalization
  for (auto &matrix : scaled | ranges::views::values) matrix *= S(1.001);
  EXPECT_THROW(make(scaled, chain.seed, U), std::invalid_argument);
  auto missing_block = A_d;
  missing_block.erase(missing_block.begin());
  EXPECT_THROW(make(missing_block, chain.seed, U), std::invalid_argument);
  const auto annihilation = split_by_transfer(A_d, Parity::odd);
  EXPECT_THROW(make(Chain<S>::merge({adjoint(annihilation.at({1, 1})), adjoint(annihilation.at({1, -1}))}), chain.seed, U), std::invalid_argument);

  // d^dag_s (n_s' - 1/2), the operator B_d
  const auto b = [](const Spin s, const Spin other) {
    return shell::product(shell::cdag(impurity, s), shell::number(impurity, other) + (-0.5) * shell::unity());
  };
  EXPECT_THROW(make(chain.doublet(b(Spin::up, Spin::down), b(Spin::down, Spin::up)), chain.seed, U), std::invalid_argument);

  // Highest state of a subspace missing
  auto truncated = chain.seed;
  auto &eig = truncated.at(Invar(0, 1));
  eig.truncate_prepare(eig.getnrall() - 1);
  EXPECT_THROW(make(A_d, truncated, U), std::invalid_argument);
  // The same, without any trace in the eigensystem: 15 states
  auto incomplete = chain.seed;
  const auto &levels = incomplete.at(Invar(0, 1)).values.all_rel();
  incomplete[Invar(0, 1)] = NRG::Eigen<S>(std::vector<double>(levels.begin(), levels.end() - 1), 1.0);
  auto trimmed = A_d;
  trimmed.trim(incomplete);
  EXPECT_THROW(make(trimmed, incomplete, U), std::invalid_argument);
  // With an additional decoupled state the number of states is again 16, but the anticommutation relations fail.
  incomplete[Invar(5, 1)] = NRG::Eigen<S>(std::vector<double>{0.0}, 1.0);
  EXPECT_THROW(make(trimmed, incomplete, U), std::invalid_argument);
}

TYPED_TEST(MpnrgRegistry, interaction_from_seed) {
  using S = TypeParam;
  Chain<S> chain;
  const auto ops = make_anderson_operators(chain.seed_operators, chain.seed);
  EXPECT_EQ(ops.U, Chain<S>::U); // rounding errors are removed
  EXPECT_LE(ops.interaction_residual, exact);
  // Levels that no Hamiltonian with H_int = U n_up n_down has
  auto shifted = chain.seed;
  auto levels = shifted.at(Invar(0, 1)).values.all_rel();
  levels.front() -= 0.1;
  shifted.at(Invar(0, 1)) = NRG::Eigen<S>(levels, 1.0);
  EXPECT_THROW(static_cast<void>(make_anderson_operators(chain.seed_operators, shifted)), std::invalid_argument);
}

TYPED_TEST(MpnrgRegistry, noninteracting_contacts_vanish) {
  using S = TypeParam;
  Chain<S> chain;
  // Without the interaction energy the seed is not consistent with U = 0; use a degenerate seed instead.
  DiagInfo<S> flat;
  for (const auto &[I, eig] : chain.seed) flat[I] = NRG::Eigen<S>(std::vector<double>(eig.getnrall(), 0.0), 1.0);
  const auto ops = make_anderson_operators(chain.seed_operators, flat);
  EXPECT_EQ(ops.U, 0.0);
  for (const auto &a : all_legs) {
    EXPECT_EQ(max_abs(ops.q(a)), 0.0);
    for (const auto &b : all_legs) EXPECT_TRUE(ops.contact(a, b).empty());
  }
}
