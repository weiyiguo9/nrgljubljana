// Operators with definite transfers and their propagation along the chain (c++/mpnrg/types.hpp, abelian_transfer.hpp, replay.hpp)

#include <set>

#include "mpnrg_chain.hpp"

using namespace mpnrg_test;

template<typename S> class MpnrgTransfer : public ::testing::Test {};
using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgTransfer, ScalarTypes);

namespace {

constexpr double exact = 1e-12;

// Largest difference between a result of the solver and the components calculated by the propagator; absent blocks are zero.
template<scalar S> double family_residual(const MatrixElements<S> &solver, const std::vector<TransferOperator<S>> &components) {
  const auto ours = Chain<S>::merge(components);
  const auto largest = [](const Matrix_traits<S> &m) { return finite_size(m) ? double(m.cwiseAbs().maxCoeff()) : 0.0; };
  std::set<Twoinvar> sectors;
  for (const auto &key : solver | ranges::views::keys) sectors.insert(key);
  for (const auto &key : ours | ranges::views::keys) sectors.insert(key);
  double residual = 0;
  std::size_t common = 0;
  for (const auto &key : sectors) {
    const auto a = solver.find(key), b = ours.find(key);
    Matrix_traits<S> difference;
    if (a != solver.end() && b != ours.end()) {
      EXPECT_EQ(size1(a->second), size1(b->second));
      EXPECT_EQ(size2(a->second), size2(b->second));
      difference = a->second - b->second;
      if (largest(a->second) > 0) ++common;
    } else
      difference = a != solver.end() ? a->second : b->second;
    residual = std::max(residual, largest(difference));
  }
  EXPECT_GT(common, 4u);
  return residual;
}

} // namespace

TYPED_TEST(MpnrgTransfer, algebra) {
  using S = TypeParam;
  Chain<S> chain;
  const auto &diag = chain.seed;
  const auto a = chain.random_operator(diag, {1, 1}, Parity::odd), b = chain.random_operator(diag, {-1, 1}, Parity::odd),
             c = chain.random_operator(diag, {0, 2}, Parity::even);
  EXPECT_LE(max_abs(adjoint(product(a, b)) - product(adjoint(b), adjoint(a))), exact);
  EXPECT_LE(max_abs(product(product(a, b), c) - product(a, product(b, c))), exact);
  EXPECT_LE(max_abs(product(a, S(2.0) * b + b) - 3.0 * product(a, b)), exact);
  EXPECT_EQ(max_abs(adjoint(adjoint(a)) - a), 0.0);
  EXPECT_EQ(max_abs(product(identity(diag), a) - a), 0.0);
  EXPECT_LE(max_abs(graded_commutator(a, b) - (product(a, b) + product(b, a))), exact);
  EXPECT_LE(max_abs(graded_commutator(a, c) - (product(a, c) - product(c, a))), exact);
  const auto ab = product(a, b);
  EXPECT_EQ(ab.transfer(), (Transfer{0, 2}));
  EXPECT_EQ(ab.parity(), Parity::even);
  EXPECT_EQ(adjoint(a).transfer(), (Transfer{-1, -1}));
  for (const auto &[bra, ket] : a.blocks() | ranges::views::keys) {
    EXPECT_EQ(bra.get("Q"), ket.get("Q") + 1);
    EXPECT_EQ(bra.get("SSZ"), ket.get("SSZ") + 1);
  }
}

TYPED_TEST(MpnrgTransfer, rejects_inconsistent_input) {
  using S = TypeParam;
  using Op = TransferOperator<S>;
  Chain<S> chain;
  EXPECT_THROW(Op({1, 1}, Parity::even), std::invalid_argument);
  EXPECT_THROW(Op({2, 0}, Parity::odd), std::invalid_argument);
  EXPECT_THROW(Op({1, 0}, Parity::odd), std::invalid_argument);
  EXPECT_THROW(Op({1, 1}, Parity::odd, chain.seed_operators.opd.at("A_d")), std::invalid_argument); // two transfers
  const auto a = chain.random_operator(chain.seed, {1, 1}, Parity::odd);
  EXPECT_THROW(static_cast<void>(a + chain.random_operator(chain.seed, {1, -1}, Parity::odd)), std::invalid_argument);

  const auto &first = chain.grow(10);
  const Propagator<S> propagate(*chain.sym);
  EXPECT_THROW(static_cast<void>(propagate(first.kept, first.substruct, a)), std::invalid_argument); // truncated
  auto unsplit = first.all;
  for (auto &eig : unsplit.eigs()) eig.U.resize(0);
  EXPECT_THROW(static_cast<void>(propagate(unsplit, first.substruct, a)), std::invalid_argument);
  const auto all = chain.random_operator(first.all, {1, 1}, Parity::odd);
  Replay<S> replay(*chain.sym, {{"a", a}}, chain.seed);
  replay.advance(first.all, first.substruct);
  EXPECT_THROW(replay.insert_kept("b", all), std::invalid_argument); // not the kept basis
  EXPECT_THROW(replay.insert_kept("a", kept_block(all, first.all)), std::invalid_argument); // duplicate
  EXPECT_THROW(static_cast<void>(kept_block(kept_block(all, first.all), first.all)), std::invalid_argument);
}

TYPED_TEST(MpnrgTransfer, rejects_other_symmetries) {
  Params P;
  const auto spsu2 = set_symmetry<TypeParam>(P, "SPSU2", 1);
  EXPECT_THROW(Propagator<TypeParam>{*spsu2}, std::invalid_argument);
#ifdef NRG_SYM_MORE
  Params P4;
  const auto qsz4 = set_symmetry<TypeParam>(P4, "QSZ4", 1);
  EXPECT_THROW(Propagator<TypeParam>{*qsz4}, std::invalid_argument);
#endif
}

// Random operators with all blocks allowed by the symmetry, on a chain with truncated shells
TYPED_TEST(MpnrgTransfer, reproduces_operator_families) {
  using S = TypeParam;
  Chain<S> chain;
  const Propagator<S> propagate(*chain.sym);
  double doublet = 0, triplet = 0, singlet = 0, kept = 0;
  for ([[maybe_unused]] const auto n : range0(3)) {
    const auto &prev = chain.previous();
    const auto d_up = chain.random_operator(prev, {1, 1}, Parity::odd), d_down = chain.random_operator(prev, {1, -1}, Parity::odd);
    const auto t_0 = chain.random_operator(prev, {0, 0}, Parity::even), t_plus = chain.random_operator(prev, {0, 2}, Parity::even),
               t_minus = chain.random_operator(prev, {0, -2}, Parity::even);
    const auto &[all, truncated, substruct, f] = chain.grow(60);
    const auto go = [&, &diag = all, &layout = substruct](const auto &op) { return propagate(diag, layout, op); };
    const auto old_d = Chain<S>::merge({d_up, d_down}), old_t = Chain<S>::merge({t_0, t_plus, t_minus});
    doublet = std::max(doublet, family_residual<S>(chain.sym->recalc_doublet(all, substruct, old_d), {go(d_up), go(d_down)}));
    triplet = std::max(triplet, family_residual<S>(chain.sym->recalc_triplet(all, substruct, old_t), {go(t_0), go(t_plus), go(t_minus)}));
    singlet = std::max(singlet, family_residual<S>(chain.sym->recalc_singlet(all, substruct, t_0.blocks(), 1), {go(t_0)}));
    // The solver recalculates with truncated eigenvectors; here the result for all states is cut.
    const auto cut = [&, &diag = all](const auto &op) { return kept_block(go(op), diag); };
    kept = std::max({kept, family_residual<S>(chain.sym->recalc_doublet(truncated, substruct, old_d), {cut(d_up), cut(d_down)}),
                     family_residual<S>(chain.sym->recalc_triplet(truncated, substruct, old_t), {cut(t_0), cut(t_plus), cut(t_minus)}),
                     family_residual<S>(chain.sym->recalc_singlet(truncated, substruct, t_0.blocks(), 1), {cut(t_0)})});
  }
  check("generic - recalc_doublet, all states", doublet, 0.0);
  check("generic - recalc_triplet, all states", triplet, 0.0);
  check("generic - recalc_singlet, all states", singlet, 0.0);
  check("generic - families, kept-kept block, random operators", kept, 1e-13);
}

TYPED_TEST(MpnrgTransfer, untruncated_chain) {
  using S = TypeParam;
  Chain<S> chain;
  const auto seed = make_anderson_operators(chain.seed_operators, chain.seed, Chain<S>::U);
  Replay<S> replay(*chain.sym, seed.operators, chain.seed);
  const Propagator<S> propagate(*chain.sym);
  for (const auto n : range1(3)) {
    const auto &[diag, kept, substruct, f] = chain.grow();
    const auto before = replay.operators();
    replay.advance(diag, substruct);
    const auto d = [&replay](const Leg &leg) -> const auto & { return replay.at(d_id(leg)); };
    const auto q = [&replay](const Leg &leg) -> const auto & { return replay.at(q_id(leg)); };

    double adjoint_residual = 0;
    for (const auto &[id, op] : before)
      adjoint_residual = std::max(adjoint_residual, max_abs(adjoint(replay.at(id)) - propagate(diag, substruct, adjoint(op))));

    // The creation operators of the last site come from the solver. They must anticommute with those of the impurity: this
    // fixes the sign (-1)^n of fermionic operators, on which the relations between impurity operators do not depend.
    double f_residual = 0;
    const auto f_components = split_by_transfer(f, Parity::odd);
    EXPECT_EQ(f_components.size(), 2u);
    for (const auto &component : f_components | ranges::views::values)
      for (const auto &leg : all_legs) f_residual = std::max(f_residual, max_abs(graded_commutator(d(leg), component)));

    double contact_residual = 0;
    for (const auto &a : all_legs)
      for (const auto &b : all_legs)
        contact_residual = std::max(contact_residual, max_abs(graded_commutator(q(a), d(b)) - replay.at(contact_id(a, b))));

    std::size_t states = 0;
    for (const auto &eig : diag.eigs()) states += eig.getnrall();
    EXPECT_EQ(states, std::size_t{16} << (2 * n));
    const auto label = fmt::format(" (shell {}, {} states)", n, states);
    const double U = Chain<S>::U;
    check("CAR of d, d^dag" + label, car_residual(diag, d), exact);
    check("{d, f_N^dag} = 0" + label, f_residual, exact);
    check("adjoint commutes with propagation" + label, adjoint_residual, exact);
    check("pair d_down d_up, dQ=-2" + label, max_abs(U * product(d(down), d(up)) - replay.at(contact_id(up, down))), exact);
    check("spin flip d_down^dag d_up" + label, max_abs(-U * product(d(down_dag), d(up)) - replay.at(contact_id(up, down_dag))), exact);
    check("density d_up^dag d_up" + label, max_abs(product(d(up_dag), d(up)) - replay.at(n_id(Spin::up))), exact);
    check("q_up = U n_down d_up" + label, max_abs(U * product(replay.at(n_id(Spin::down)), d(up)) - q(up)), exact);
    check("contacts = {q, d}" + label, contact_residual, exact);
    check("{[d_up, H_N], d_down} = {q_up, d_down}" + label, check_interaction(diag, d(up), d(down), replay.at(contact_id(up, down))), exact);
  }
}

// Without the sign (-1)^n, products of impurity operators are still consistent among themselves, but not with the chain.
TYPED_TEST(MpnrgTransfer, fermionic_sign_is_tested) {
  using S = TypeParam;
  Chain<S> chain;
  const auto seed = make_anderson_operators(chain.seed_operators, chain.seed, Chain<S>::U);
  const auto &[diag, kept, substruct, f] = chain.grow();
  const shell::Shell site(shell::Kind::QSZ, 1);
  OperatorSet<S> wrong;
  for (const auto &leg : all_legs) {
    const auto &op = seed.d(leg);
    MatrixElements<S> blocks;
    for (const auto &ket : diag.subspaces())
      shell::recalc_tensor<S>(*chain.sym, site, diag, substruct, op.blocks(), op.transfer().bra(ket), ket, op.transfer().invar(), false, blocks);
    wrong[d_id(leg)] = TransferOperator<S>(op.transfer(), op.parity(), blocks);
  }
  EXPECT_LE(car_residual(diag, [&wrong](const Leg &leg) -> const auto & { return wrong.at(d_id(leg)); }), exact);
  const auto f_up = split_by_transfer(f, Parity::odd).at({1, 1});
  EXPECT_GT(max_abs(graded_commutator(wrong.at(d_id(up)), f_up)), 0.1);
  const auto contact = Propagator<S>(*chain.sym)(diag, substruct, seed.contact(up, down));
  EXPECT_GT(check_interaction(diag, wrong.at(d_id(up)), wrong.at(d_id(down)), contact), 0.01);
}

TYPED_TEST(MpnrgTransfer, truncated_chain) {
  using S = TypeParam;
  Chain<S> chain;
  const auto seed = make_anderson_operators(chain.seed_operators, chain.seed, Chain<S>::U);
  Replay<S> replay(*chain.sym, seed.operators, chain.seed), threaded(*chain.sym, seed.operators, chain.seed, 3);
  // The solver's forward sweep: kept states only
  const auto flip = contact_id(up, down_dag), flip_back = contact_id(down, up_dag);
  auto solver_d = Chain<S>::merge({seed.d(up_dag), seed.d(down_dag)});
  auto solver_q = Chain<S>::merge({seed.q(up_dag), seed.q(down_dag)});
  auto solver_flip = Chain<S>::merge({seed.operators.at(flip), seed.operators.at(flip_back)});
  auto solver_n = seed.n(Spin::up).blocks();
  double d_residual = 0, q_residual = 0, flip_residual = 0, n_residual = 0, truncation = 0, composite_residual = 0;
  TransferOperator<S> composite;
  for (const auto n : range1(4)) {
    const auto &[all, kept, substruct, f] = chain.grow(50);
    std::size_t discarded = 0;
    for (const auto &eig : all.eigs()) discarded += eig.getnrdiscarded();
    EXPECT_GT(discarded, 0u);
    replay.advance(all, substruct);
    threaded.advance(all, substruct); // with application OpenMP: one task for each block
    for (const auto &[id, op] : seed.operators) {
      ASSERT_EQ(threaded.at(id).blocks().size(), replay.at(id).blocks().size()) << id;
      // In the tasks BLAS has one thread. Without tasks it has its own threads, and MKL then rounds differently (6e-17 with two threads).
      EXPECT_LE(max_abs(threaded.at(id) - replay.at(id)), 1e-14) << id;
    }
    const auto cut = [&replay, &diag = all](const OperatorId &id) { return kept_block(replay.at(id), diag); };
    solver_d = chain.sym->recalc_doublet(kept, substruct, solver_d);
    solver_q = chain.sym->recalc_doublet(kept, substruct, solver_q);
    solver_flip = chain.sym->recalc_triplet(kept, substruct, solver_flip);
    solver_n = chain.sym->recalc_singlet(kept, substruct, solver_n, 1);
    d_residual = std::max(d_residual, family_residual<S>(solver_d, {cut(d_id(up_dag)), cut(d_id(down_dag))}));
    q_residual = std::max(q_residual, family_residual<S>(solver_q, {cut(q_id(up_dag)), cut(q_id(down_dag))}));
    flip_residual = std::max(flip_residual, family_residual<S>(solver_flip, {cut(flip), cut(flip_back)}));
    n_residual = std::max(n_residual, family_residual<S>(solver_n, {cut(n_id(Spin::up))}));
    truncation = max_abs(product(replay.at(d_id(up_dag)), replay.at(d_id(up))) - replay.at(n_id(Spin::up)));
    // Composite operators between kept states follow the same path.
    if (n == 1) {
      composite = product(cut(d_id(down)), cut(d_id(up)));
      replay.insert_kept("composite", composite);
      EXPECT_FALSE(replay.operators().contains("composite"));
    } else {
      const auto direct = Propagator<S>(*chain.sym)(all, substruct, composite);
      composite_residual = std::max(composite_residual, max_abs(direct - replay.at("composite")));
      EXPECT_GT(max_abs(direct), 0.0);
      EXPECT_EQ(direct.transfer(), (Transfer{-2, 0}));
      composite = kept_block(direct, all);
    }
  }
  check("d^dag, kept-kept block - recalc_doublet, 4 shells", d_residual, 1e-13);
  check("q^dag, kept-kept block - recalc_doublet, 4 shells", q_residual, 1e-13);
  check("spin flips, kept-kept block - recalc_triplet, 4 shells", flip_residual, 1e-13);
  check("n_up, kept-kept block - recalc_singlet, 4 shells", n_residual, 1e-13);
  check("composite operator, replay - direct propagation", composite_residual, 0.0);
  EXPECT_GT(truncation, 1e-3); // products must not be formed after truncation
}
