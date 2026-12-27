// Requests, traces over one shell and expansion of PSFs of one and two operators (c++/mpnrg/request.hpp, two_point.hpp,
// psf_engine.hpp). Comparisons with an independent expansion on chains solved by nrg: test/scientific/validate_mpnrg_psf.py.

#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>

#include <mpnrg/psf_engine.hpp>

#include "mpnrg_chain.hpp"

using namespace mpnrg_test;

namespace {

std::string message(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &e) { return e.what(); }
  return "";
}

std::vector<OperatorTuple> parse(const std::string &text) {
  std::istringstream in(text);
  return parse_requests(in, "FILE");
}

// Shells of a truncated chain with the full density matrix at temperature T, calculated from its definition.
template<scalar S> struct Shells {
  static constexpr double T = 0.2;
  Chain<S> chain;
  std::vector<ShellData<S>> shells;
  DensMatElements<S> seed_density;

  explicit Shells(const std::vector<std::size_t> &keep) {
    chain.P.Nmax = keep.size();
    for (const auto k : keep) chain.grow(k);
    double Z = 0;
    double environment = std::pow(4.0, double(keep.size() - 1));
    for (std::size_t N = 0; N < keep.size(); N++, environment /= 4.0) {
      auto &shell = shells.emplace_back();
      shell.N = N;
      shell.last = N + 1 == keep.size();
      shell.diag = chain.shells[N].all;
      shell.substruct = chain.shells[N].substruct;
      for (const auto &[I, eig] : shell.diag) {
        std::vector<double> w(eig.getnrall(), 0.0);
        for (const auto s : eig.Drange()) Z += w[s] = environment * std::exp(-eig.values.abs_zero(s) / T);
        if (shell.last) {
          auto &rho = shell.rho[I] = zero_matrix<S>(w.size());
          for (const auto s : range0(w.size())) rho(s, s) = w[s];
        } else
          shell.discarded[I] = w;
      }
    }
    for (auto &shell : shells) {
      for (auto &rho : shell.rho | ranges::views::values) rho /= Z;
      for (auto &w : shell.discarded | ranges::views::values)
        for (auto &x : w) x /= Z;
    }
    for (auto N = keep.size() - 1; N > 0; N--) shells[N - 1].rho = reduced_density_matrix(shells[N], shells[N - 1].diag, *chain.sym);
    seed_density = reduced_density_matrix(shells[0], chain.seed, *chain.sym);
  }
};

// Element <i|O|j>, zero if the block is absent
template<scalar S> S element(const TransferOperator<S> &op, const Invar &bra, const std::size_t i, const Invar &ket, const std::size_t j) {
  const auto *m = op.transfer().bra(ket) == bra ? op.find(ket) : nullptr;
  return m ? (*m)(i, j) : S{};
}

} // namespace

TEST(MpnrgRequest, Parse) { // NOLINT
  const auto r = parse("# comment\n\n d_up  ddag_up # trailing\r\nn_up\nd_up ddag_up\ncontact:q_up,d_down\tcontact:qdag_up,ddag_down");
  ASSERT_EQ(r.size(), 3u); // a repeated request is calculated once
  EXPECT_EQ(r[0], (OperatorTuple{"d_up", "ddag_up"}));
  EXPECT_EQ(r[1], (OperatorTuple{"n_up"}));
  EXPECT_EQ(r[2], (OperatorTuple{"contact:q_up,d_down", "contact:qdag_up,ddag_down"}));
}

TEST(MpnrgRequest, Errors) { // NOLINT
  const auto expect = [](const std::string &text, const std::string &error) {
    const auto e = message([&] { static_cast<void>(parse(text)); });
    EXPECT_NE(e.find(error), std::string::npos) << e;
  };
  expect("# nothing\n", "does not contain any request");
  expect("n_up\nd_up d_dn\n", "FILE, line 2: unknown operator d_dn");
  expect("d_up ddag_up n_up\n", "of 3 operators are not implemented yet");
  expect("d_up ddag_up d_down ddag_down\n", "of 4 operators are not implemented yet");
  expect("n_up n_up n_up n_up n_up\n", "at most four");
  EXPECT_NE(message([] { static_cast<void>(read_requests("does/not/exist")); }).find("mpnrg_request"), std::string::npos);
}

TEST(MpnrgRequest, AdjointNames) { // NOLINT
  const auto names = adjoint_names();
  EXPECT_EQ(names.size(), 26u);
  for (const auto &[name, partner] : names) EXPECT_EQ(names.at(partner), name);
  EXPECT_EQ(names.at("contact:q_up,ddag_down"), "contact:qdag_up,d_down");
  const Chain<std::complex<double>> chain;
  const auto ops = make_anderson_operators(chain.seed_operators, chain.seed).operators;
  for (const auto &[name, partner] : names) EXPECT_LE(max_abs(adjoint(ops.at(name)) - ops.at(partner)), 1e-13) << name;
}

template<typename S> class MpnrgTwoPoint : public ::testing::Test {};
using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgTwoPoint, ScalarTypes);

TYPED_TEST(MpnrgTwoPoint, shells) {
  using S = TypeParam;
  const Shells<S> data({20, 24, 0});
  const auto &chain = data.chain;
  const auto operators = make_anderson_operators(chain.seed_operators, chain.seed).operators;
  const std::vector<OperatorTuple> tuples{{"d_up", "ddag_up"}, {"ddag_down", "q_down"}, {"n_up", "n_down"},
                                          {"contact:q_up,d_down", "contact:qdag_up,ddag_down"}, {"contact:q_up,ddag_down", "contact:qdag_up,d_down"}};
  const auto test = [](const double e) { return std::cos(1.7 * e) + 0.4 * std::sin(0.9 * e); };
  double shell_residual = 0, sum_rule = 0, average_residual = 0, other_index = 0;
  for (const auto &names : tuples) {
    Replay<S> replay(*chain.sym, {{"A", operators.at(names[0])}, {"B", operators.at(names[1])}}, chain.seed);
    S total{};
    for (const auto &shell : data.shells) {
      replay.advance(shell.diag, shell.substruct);
      const auto &A = replay.at("A"), &B = replay.at("B");
      S result{};
      shell_two_point(shell, density_times(shell, A), B, [&](const double e, const S &w) { result += w * test(e); total += w; });
      // Sum over all states, written out. KK is the only excluded sector; the energy is relative to the row index of rho.
      S expected{}, expected_other{};
      for (const auto &[I, bra] : shell.diag)
        for (const auto &[J, ket] : shell.diag)
          for (const auto s : range0(bra.getnrall())) {
            const bool s_kept = s < bra.Krange().size();
            for (const auto r : range0(bra.getnrall())) { // (rho)_sr
              if (s_kept != (r < bra.Krange().size()) || (!s_kept && s != r)) continue;
              const S rho = shell.last || s_kept ? shell.rho.at(I)(s, r) : S(shell.discarded.at(I)[s]);
              for (const auto t : range0(ket.getnrall())) {
                if (s_kept && t < ket.Krange().size()) continue;
                const S w = rho * element(A, I, r, J, t) * element(B, J, t, I, s);
                expected += w * test(ket.values.abs_zero(t) - bra.values.abs_zero(s));
                expected_other += w * test(ket.values.abs_zero(t) - bra.values.abs_zero(r));
              }
            }
          }
      shell_residual = std::max(shell_residual, std::abs(result - expected));
      other_index = std::max(other_index, std::abs(result - expected_other));
    }
    sum_rule = std::max(sum_rule, std::abs(total - seed_average(data.seed_density, operators, names)));
  }
  for (const auto &name : {"n_up", "contact:q_down,ddag_down", "d_up", "contact:q_up,d_down"}) {
    Replay<S> replay(*chain.sym, {{"O", operators.at(name)}}, chain.seed);
    S total{};
    for (const auto &shell : data.shells) {
      replay.advance(shell.diag, shell.substruct);
      total += shell_expectation(shell, replay.at("O"));
    }
    average_residual = std::max(average_residual, std::abs(total - seed_average(data.seed_density, operators, {name})));
    if (operators.at(name).transfer() != Transfer{}) {
      EXPECT_EQ(total, S{});
    }
  }
  check("one shell - explicit sums", shell_residual, 1e-13);
  check("sum of the weights - average with the density matrix of the seed", sum_rule, 1e-12);
  check("expectation values - average with the density matrix of the seed", average_residual, 1e-12);
  EXPECT_GT(other_index, 1e-5) << "the test does not depend on the index of the energy";
}

// Several functions with common transitions in one call give the same peaks as each of them alone.
TYPED_TEST(MpnrgTwoPoint, common_transitions) {
  using S = TypeParam;
  const Shells<S> data({20, 24, 0});
  const auto &chain = data.chain;
  const auto operators = make_anderson_operators(chain.seed_operators, chain.seed).operators;
  const std::vector<std::pair<OperatorId, OperatorId>> functions{{"d_up", "ddag_up"}, {"d_up", "qdag_up"}, {"q_up", "ddag_up"}, {"q_up", "qdag_up"}};
  OperatorSet<S> needed;
  for (const auto &name : {"d_up", "ddag_up", "q_up", "qdag_up"}) needed.emplace(name, operators.at(name));
  const std::optional<LogGrid> grid(LogGrid(5, 1e-3, 0.8)); // some peaks lie beyond the grid
  const double zero_tol = 1e-9;
  std::vector<PeakCollector<S>> together(functions.size(), PeakCollector<S>(grid, zero_tol)), alone = together;
  Replay<S> replay(*chain.sym, needed, chain.seed);
  for (const auto &shell : data.shells) {
    replay.advance(shell.diag, shell.substruct);
    OperatorSet<S> rho_A, B_adjoint;
    for (const auto &[A, B] : functions) {
      rho_A.try_emplace(A, density_times(shell, replay.at(A)));
      B_adjoint.try_emplace(B, adjoint(replay.at(B)));
    }
    std::vector<TwoPointTerm<S>> terms;
    PeakSink<S> sink{grid, zero_tol, {}, {}, {}};
    for (const auto k : range0(functions.size())) {
      const auto &[A, B] = functions[k];
      terms.push_back({&rho_A.at(A), &B_adjoint.at(B)});
      sink.peaks.push_back(&together[k]);
      shell_two_point(shell, rho_A.at(A), replay.at(B), alone[k]);
    }
    shell_two_point(shell, Transfer{-1, -1}, terms, sink);
    EXPECT_THROW(shell_two_point(shell, Transfer{-1, 1}, terms, sink), std::invalid_argument);
  }
  double difference = 0;
  for (const auto k : range0(functions.size())) {
    const auto a = together[k].entry({"d_up", "ddag_up"}), b = alone[k].entry({"d_up", "ddag_up"});
    ASSERT_EQ(a.bins, b.bins);
    EXPECT_GT(std::abs(a.clamped_weight.at(0)), 1e-6);
    difference = std::max({difference, std::abs(a.total_weight - b.total_weight), std::abs(a.clamped_weight.at(0) - b.clamped_weight.at(0))});
    for (const auto i : range0(a.weights.size())) difference = std::max(difference, std::abs(a.weights[i] - b.weights[i]));
  }
  check("functions calculated together - alone", difference, 1e-13);
}

// Splitting B in slices and adding them again changes nothing: the later refinement of PSFs with more operators relies on this.
TYPED_TEST(MpnrgTwoPoint, starts_at_a_later_shell) {
  using S = TypeParam;
  const Shells<S> data({20, 24, 0});
  const auto &chain = data.chain;
  const auto operators = make_anderson_operators(chain.seed_operators, chain.seed).operators;
  Replay<S> replay(*chain.sym, {{"A", operators.at("d_up")}, {"B", operators.at("ddag_up")}}, chain.seed);
  replay.advance(data.shells[0].diag, data.shells[0].substruct);
  const auto B = kept_block(replay.at("B"), data.shells[0].diag);
  auto slice = B;
  for (auto [sectors, m] : B.blocks()) { // a part of the matrix elements
    for (const auto i : range0(size1(m)))
      for (const auto j : range0(size2(m)))
        if ((i + j) % 2) m(i, j) = S{};
    TransferOperator<S> part(B.transfer(), B.parity());
    part.add(sectors.second, m);
    slice -= part;
  }
  replay.insert_kept("slice1", slice);
  replay.insert_kept("slice2", B - slice);
  for (std::size_t N = 1; N < data.shells.size(); N++) {
    const auto &shell = data.shells[N];
    replay.advance(shell.diag, shell.substruct);
    const auto rho_A = density_times(shell, replay.at("A"));
    const auto moment = [&](const std::string &id) {
      S sum{};
      shell_two_point(shell, rho_A, replay.at(id), [&sum](const double e, const S &w) { sum += w * std::cos(e); });
      return sum;
    };
    EXPECT_GT(std::abs(moment("slice1")), 1e-4);
    check("sum of slices", std::abs(moment("slice1") + moment("slice2") - moment("B")), 1e-14);
  }
}

TEST(MpnrgPsf, CanonicalRequests) { // NOLINT
  using Factor = CanonicalRequests::Factor;
  const Chain<double> chain;
  const auto ops = make_anderson_operators(chain.seed_operators, chain.seed);
  const double U = ops.U;
  std::map<OperatorId, Transfer> transfers;
  for (const auto &[id, op] : ops.canonical) transfers.emplace(id, op.transfer());
  const CanonicalRequests c({{"contact:q_up,d_down", "contact:qdag_up,ddag_down"},   // U^2 S[pair, pair^dag]
                             {"contact:q_down,d_up", "contact:qdag_up,ddag_down"},   // the same with the opposite sign
                             {"contact:qdag_up,ddag_down", "contact:q_up,d_down"},   // the other order is a different function
                             {"d_up", "ddag_up"},
                             {"contact:q_up,ddag_down", "contact:q_down,ddag_up"},   // U^2 S[flip, flip^dag]
                             {"contact:q_up,d_up", "contact:qdag_up,ddag_up"},       // zero operators
                             {"d_up", "ddag_down"},                                  // zero by symmetry
                             {"contact:q_up,ddag_up"},
                             {"n_down"}},
                            canonical_forms(U), transfers);
  EXPECT_EQ(c.functions, (std::vector<CanonicalRequests::Tuple>{{Factor("pair", false), Factor("pair", true)},
                                                                {Factor("pair", true), Factor("pair", false)},
                                                                {Factor("d_up", false), Factor("d_up", true)},
                                                                {Factor("flip", false), Factor("flip", true)},
                                                                {Factor("n_down", false)}}));
  const std::vector<std::optional<std::size_t>> functions{0, 0, 1, 2, 3, std::nullopt, std::nullopt, 4, 4};
  const std::vector<double> coefficients{U * U, -U * U, U * U, 1, U * U, 0, 0, U, 1};
  ASSERT_EQ(c.multiples.size(), functions.size());
  for (const auto r : range0(functions.size())) {
    EXPECT_EQ(c.multiples[r].function, functions[r]) << r;
    EXPECT_DOUBLE_EQ(c.multiples[r].coefficient, coefficients[r]) << r;
  }
}

TEST(MpnrgPsf, PeakCollector) { // NOLINT
  using S = std::complex<double>;
  const LogGrid grid(2, 0.1, 1.0);
  PeakCollector<S> binned(grid, 1e-8), exact(std::nullopt, 1e-8);
  for (auto *c : {&binned, &exact}) {
    (*c)(1e-9, {0.5, 0.0});
    (*c)(-0.05, {0.0, 1.0});
    (*c)(7.0, {2.0, 0.0});
  }
  const auto a = binned.entry({"n_up", "n_up"}), b = exact.entry({"n_up", "n_up"});
  EXPECT_EQ(a.bins, (std::vector<int>{-1, 0, 3}));
  EXPECT_EQ(a.weights, (std::vector<std::complex<double>>{{0, 1}, {0.5, 0}, {2, 0}}));
  EXPECT_EQ(a.clamped_weight.at(0), S(2.0));
  EXPECT_EQ(a.total_weight, S(2.5, 1.0));
  EXPECT_EQ(b.energies, (std::vector<double>{1e-9, -0.05, 7.0}));
  EXPECT_EQ(b.total_weight, a.total_weight);
  EXPECT_TRUE(b.bins.empty());
}

TEST(MpnrgPsf, AdjointCheck) { // NOLINT
  const auto entry = [](const OperatorTuple &names, const std::vector<int> &bins, const std::vector<std::complex<double>> &weights) {
    PsfEntry e;
    e.operators = names;
    e.bins = bins;
    e.weights = weights;
    for (const auto &w : weights) e.total_weight += w;
    return e;
  };
  const std::vector<PsfEntry> entries{entry({"d_up", "qdag_up"}, {1, 2}, {{1, 1}, {1, 0}}), entry({"q_up", "ddag_up"}, {1, 3}, {{1, -1}, {1, 0}}),
                                      entry({"n_up"}, {}, {{0.5, 0.1}}), entry({"n_up", "n_down"}, {0}, {{1, 0}})};
  const auto r = check_adjoints(entries, true);
  EXPECT_EQ(r.pairs, 2u); // n_down n_up is absent
  EXPECT_NEAR(r.total, 0.2, 1e-15);
  EXPECT_NEAR(r.distribution, 2.0 / (1 + std::sqrt(2.0)), 1e-15);
}
