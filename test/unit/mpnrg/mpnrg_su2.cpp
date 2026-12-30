// SU(2) spin symmetry of the mpnrg engine (c++/mpnrg/algebra.hpp): the coefficients against their definitions, and all partial spectral
// functions with QS against QSZ on the same chain.

#include <array>
#include <cstdint>
#include <map>
#include <numbers>
#include <string>
#include <tuple>
#include <vector>

#include <Eigen/Dense>

#include <mpnrg/psf_engine.hpp>

#include "mpnrg_chain.hpp"

using namespace mpnrg_test;

namespace {

// Clebsch-Gordan coefficients <j1 m1; j2 m2|J M> from the ladder operators and the Condon-Shortley phase. The arguments are twice the
// values. Independent of SU2Shell::clebsch_gordan(), which uses the Racah formula.
class ClebschGordan {
  std::map<std::tuple<int, int, int>, ::Eigen::VectorXd> states; // (J, M, 0) -> vector in the basis |m1 m2>
  int j1, j2;

  [[nodiscard]] ::Eigen::Index index(const int m1, const int m2) const { return (j1 - m1) / 2 * (j2 + 1) + (j2 - m2) / 2; }
  [[nodiscard]] ::Eigen::VectorXd lower(const ::Eigen::VectorXd &v) const {
    const auto ladder = [](const int j, const int m) { return 0.5 * std::sqrt(double((j + m) * (j - m + 2))); };
    ::Eigen::VectorXd w = ::Eigen::VectorXd::Zero(v.size());
    for (int m1 = -j1; m1 <= j1; m1 += 2)
      for (int m2 = -j2; m2 <= j2; m2 += 2) {
        if (m1 > -j1) w(index(m1 - 2, m2)) += ladder(j1, m1) * v(index(m1, m2));
        if (m2 > -j2) w(index(m1, m2 - 2)) += ladder(j2, m2) * v(index(m1, m2));
      }
    return w;
  }

 public:
  ClebschGordan(const int j1_, const int j2_) : j1(j1_), j2(j2_) {
    for (int J = j1 + j2; J >= std::abs(j1 - j2); J -= 2) {
      // The highest state is orthogonal to those of larger J, and <j1 j1; j2 J-j1|J J> > 0.
      ::Eigen::VectorXd top = ::Eigen::VectorXd::Zero((j1 + 1) * (j2 + 1));
      top(index(j1, J - j1)) = 1;
      for (int repeat = 0; repeat < 2; repeat++)
        for (int K = j1 + j2; K > J; K -= 2) top -= states.at({K, J, 0}).dot(top) * states.at({K, J, 0});
      top.normalize();
      for (int M = J; M >= -J; M -= 2) {
        states[{J, M, 0}] = top;
        top = lower(top);
        if (top.norm() > 0) top.normalize();
      }
    }
  }
  [[nodiscard]] double operator()(const int m1, const int m2, const int J, const int M) const {
    if (m1 + m2 != M || std::abs(m1) > j1 || std::abs(m2) > j2) return 0;
    const auto it = states.find({J, M, 0});
    return it == states.end() ? 0.0 : it->second(index(m1, m2));
  }
};
double cg(const int j1, const int m1, const int j2, const int m2, const int J, const int M) {
  static std::map<std::pair<int, int>, ClebschGordan> cache;
  if ((j1 + m1) % 2 != 0 || (j2 + m2) % 2 != 0) return 0;
  return cache.try_emplace({j1, j2}, j1, j2).first->second(m1, m2, J, M);
}
// <J M|T_m|J' M'> for the reduced matrix element 1
double component(const int J, const int M, const int k, const int m, const int Jp, const int Mp) { return cg(Jp, Mp, k, m, J, M); }

std::vector<int> projections(const int j) {
  std::vector<int> m;
  for (int x = -j; x <= j; x += 2) m.push_back(x);
  return m;
}
double sign(const int twice) { return (twice / 2) % 2 == 0 ? 1.0 : -1.0; }

constexpr int max_spin = 5, max_rank = 4;

} // namespace

TEST(MpnrgAlgebra, ClebschGordan) { // NOLINT
  double difference = 0;
  for (int a = 0; a <= max_spin; a++)
    for (int b = 0; b <= max_rank; b++)
      for (const auto m : projections(a))
        for (const auto n : projections(b))
          for (int J = std::abs(a - b); J <= a + b; J += 2) difference = std::max(difference, std::abs(cg(a, m, b, n, J, m + n) - SU2Shell::clebsch_gordan(a, m, b, n, J, m + n)));
  check("Clebsch-Gordan coefficients, ladder operators - Racah formula", difference, 1e-13);
}

TEST(MpnrgAlgebra, SubspaceFactors) { // NOLINT
  const auto &algebra = algebra_qs();
  double product = 0, trace = 0, adjoint = 0, involution = 0;
  int products = 0;
  for (int J1 = 0; J1 <= max_spin; J1++)
    for (int J2 = 0; J2 <= max_spin; J2++)
      for (int k = std::abs(J1 - J2); k <= std::min(J1 + J2, max_rank); k += 2) {
        // The charges of the subspaces only have to agree with the transfers.
        const Invar I1(0, J1 + 1);
        for (const int charge : {-1, 0, 1}) {
          const Transfer t{charge, k};
          const Invar I2(-charge, J2 + 1);
          // Tr (X x Y)^0
          double sum = 0;
          for (const auto m : projections(k))
            for (const auto M1 : projections(J1))
              for (const auto M2 : projections(J2)) sum += cg(k, m, k, -m, 0, 0) * component(J1, M1, k, m, J2, M2) * component(J2, M2, k, -m, J1, M1);
          trace = std::max(trace, std::abs(sum - algebra.trace(I1, I2, t)));
          // adj T between I2 and I1: <2|(adj T)_m|1> = (-1)^(k+sm) <1|T_-m|2>
          for (const auto m : projections(k))
            for (const auto M1 : projections(J1))
              for (const auto M2 : projections(J2)) {
                const auto definition = sign(k + (charge <= 0 ? m : -m)) * component(J1, M1, k, -m, J2, M2);
                adjoint = std::max(adjoint, std::abs(definition - algebra.adjoint(I2, I1, t) * component(J2, M2, k, m, J1, M1)));
              }
          if ((charge + k) % 2 == 0) {
            involution = std::max(involution, std::abs(algebra.adjoint(I2, I1, t) * algebra.adjoint(I1, I2, algebra.conjugate(t)) - 1));
            for (const auto m : projections(k)) { // (T_m)^dag = factor (adj T)_m', with the definition of adj T
              const auto [other, factor] = algebra.adjoint_component(t, m);
              EXPECT_EQ(other, -m);
              EXPECT_EQ(factor, sign(k + (charge <= 0 ? other : -other)));
            }
          }
        }
        for (int J3 = 0; J3 <= max_spin; J3++)
          for (int b = std::abs(J2 - J3); b <= std::min(J2 + J3, max_rank); b += 2)
            for (int K = std::abs(k - b); K <= k + b; K += 2) {
              const auto factor = algebra.product(I1, Invar(0, J2 + 1), Invar(0, J3 + 1), {0, k}, {0, b}, {0, K});
              for (const auto M1 : projections(J1))
                for (const auto M3 : projections(J3)) {
                  const auto M = M1 - M3;
                  if (std::abs(M) > K) continue;
                  double sum = 0;
                  for (const auto m : projections(k))
                    for (const auto M2 : projections(J2)) sum += cg(k, m, b, M - m, K, M) * component(J1, M1, k, m, J2, M2) * component(J2, M2, b, M - m, J3, M3);
                  product = std::max(product, std::abs(sum - factor * component(J1, M1, K, M, J3, M3)));
                  products++;
                }
            }
      }
  EXPECT_GT(products, 1000);
  check("product of tensors - explicit sums", product, 1e-13);
  check("trace of a product - explicit sums", trace, 1e-13);
  check("adjoint tensor - definition", adjoint, 1e-13);
  check("adj adj T = T", involution, 1e-14);
}

TEST(MpnrgAlgebra, OperatorCouplings) { // NOLINT
  const auto &algebra = algebra_qs();
  double exchange = 0, recoupling = 0, coupling = 0, orthogonality = 0;
  int cases = 0;
  const std::array<int, 3> ranks{0, 1, 2};
  for (const auto a : ranks)
    for (const auto b : ranks) {
      for (int K = std::abs(a - b); K <= a + b; K += 2)
        for (const auto m : projections(a))
          for (const auto n : projections(b))
            exchange = std::max(exchange, std::abs(cg(a, m, b, n, K, m + n) - algebra.exchange({0, a}, {0, b}, {0, K}) * cg(b, n, a, m, K, m + n)));
      for (const auto c : ranks)
        for (const auto d : ranks) {
          const std::vector<Transfer> t{{a % 2, a}, {b % 2, b}, {-(c % 2), c}, {(c % 2) - (a % 2) - (b % 2), d}};
          const auto channels = algebra.channels(t);
          const auto middles = algebra.products(t[1], t[2]);
          for (const auto &K : channels) {
            double norm = 0;
            for (const auto &L : middles) norm += std::pow(algebra.recoupling(t[0], t[1], t[2], t[3], K, L), 2);
            orthogonality = std::max(orthogonality, std::abs(norm - 1));
            for (const auto ma : projections(a))
              for (const auto mb : projections(b))
                for (const auto mc : projections(c)) {
                  const auto md = -ma - mb - mc;
                  if (std::abs(md) > d || (md + d) % 2 != 0) continue;
                  // Coefficient of A_ma B_mb C_mc D_md in ((A x B)^K x (C x D)^K)^0, and in ((A x (B x C)^L)^d x D)^0
                  const auto k = K.spin, M = ma + mb;
                  const auto direct = cg(a, ma, b, mb, k, M) * cg(c, mc, d, md, k, -M) * cg(k, M, k, -M, 0, 0);
                  double sum = 0;
                  for (const auto &L : middles)
                    sum += algebra.recoupling(t[0], t[1], t[2], t[3], K, L) * cg(b, mb, c, mc, L.spin, mb + mc) * cg(a, ma, L.spin, mb + mc, d, -md)
                       * cg(d, -md, d, md, 0, 0);
                  recoupling = std::max(recoupling, std::abs(direct - sum));
                  coupling = std::max(coupling, std::abs(direct - algebra.coupling(t, {ma, mb, mc, md}, K)));
                  cases++;
                }
          }
        }
    }
  // Three operators: ((A x B)^c x C)^0
  for (const auto a : ranks)
    for (const auto b : ranks)
      for (int c = std::abs(a - b); c <= a + b; c += 2)
        for (const auto ma : projections(a))
          for (const auto mb : projections(b)) {
            const auto M = ma + mb;
            if (std::abs(M) > c) continue;
            coupling = std::max(coupling, std::abs(algebra.coupling({{0, a}, {0, b}, {0, c}}, {ma, mb, -M}, {0, c}) - cg(a, ma, b, mb, c, M) * cg(c, M, c, -M, 0, 0)));
          }
  EXPECT_GT(cases, 200);
  check("exchange of two operators - definition", exchange, 1e-13);
  check("recoupling of four operators - Clebsch-Gordan coefficients", recoupling, 1e-13);
  check("sum of the squared recoupling coefficients - 1", orthogonality, 1e-13);
  check("coupling of components - Clebsch-Gordan coefficients", coupling, 1e-13);
}

namespace {

// A chain that starts from the impurity alone, in two forms: with QS, and expanded in the states |S M> with QSZ. The shells have random
// unitary matrices and energies, so that all reduced matrix elements and the density matrices are general (complex for complex S).
// Invar::names belongs to the symmetry object that was created last: the QS part must be used before the QSZ part is made.
template<scalar S> struct RandomChain {
  static constexpr double T = 0.4, U = 0.7;
  Params P;
  Step step;
  DiagInfo<S> seed;
  Operators<S> seed_operators;
  std::vector<ShellData<S>> shells;
  DensMatElements<S> seed_density;

  std::shared_ptr<Symmetry<S>> sym;

  RandomChain(const std::string &symtype, const std::size_t length) : step(P) {
    P.absolute = true;
    sym = set_symmetry<S>(P, symtype, 1);
    P.Nmax = length;
  }

  [[nodiscard]] DiagInfo<S> previous() const {
    if (shells.empty()) return seed;
    auto kept = shells.back().diag;
    kept.truncate_perform();
    return kept;
  }
  void set_seed(const std::vector<std::tuple<Invar, double>> &levels, const std::vector<std::tuple<Invar, Invar, double>> &elements) {
    for (const auto &[I, E] : levels) seed[I] = NRG::Eigen<S>(std::vector<double>{E}, 1.0);
    auto &A_d = seed_operators.opd["A_d"];
    for (const auto &[bra, ket, x] : elements) A_d[Twoinvar(bra, ket)] = Matrix_traits<S>::Constant(1, 1, S(x));
  }
  void add_shell(const std::map<Invar, RawEigen<S>> &raw, SubspaceStructure substruct, const double cutoff) {
    auto &shell = shells.emplace_back();
    shell.N = shells.size() - 1;
    shell.last = shells.size() == P.Nmax;
    shell.substruct = std::move(substruct);
    for (const auto &[I, r] : raw) {
      auto eig = NRG::Eigen<S>(RawEigen<S>(r), step);
      eig.values.set_corr(eig.values.all_rel());
      eig.values.set_scale(1.0);
      eig.values.set_shift(0.0);
      shell.diag[I] = std::move(eig);
    }
    split_in_blocks(shell.diag, shell.substruct);
    for (auto &eig : shell.diag.eigs())
      eig.truncate_prepare(static_cast<std::size_t>(ranges::count_if(eig.values.all_rel(), [&](const double e) { return shell.last || e < cutoff; })));
    step.next();
  }
  // Full density matrix from its definition, with the multiplicities of the subspaces
  void set_density() {
    double Z = 0, environment = std::pow(4.0, double(shells.size() - 1));
    for (auto &shell : shells) {
      for (const auto &[I, eig] : shell.diag) {
        std::vector<double> w(eig.getnrall(), 0.0);
        for (const auto s : eig.Drange()) Z += double(sym->mult(I)) * (w[s] = environment * std::exp(-eig.values.abs_zero(s) / T));
        if (shell.last) {
          auto &rho = shell.rho[I] = zero_matrix<S>(w.size());
          for (const auto s : range0(w.size())) rho(s, s) = w[s];
        } else
          shell.discarded[I] = w;
      }
      environment /= 4.0;
    }
    for (auto &shell : shells) {
      for (auto &rho : shell.rho | ranges::views::values) rho /= Z;
      for (auto &w : shell.discarded | ranges::views::values)
        for (auto &x : w) x /= Z;
    }
    for (auto N = shells.size() - 1; N > 0; N--) shells[N - 1].rho = reduced_density_matrix(shells[N], shells[N - 1].diag, *sym);
    seed_density = reduced_density_matrix(shells[0], seed, *sym);
  }

  // Interface of Snapshot
  [[nodiscard]] std::size_t first() const { return 0; }
  [[nodiscard]] std::size_t last() const { return shells.size() - 1; }
  [[nodiscard]] ShellData<S> shell(const std::size_t N) const { return shells.at(N); }
};

constexpr double E0 = 0.05, E1 = -0.21, E2 = E1 - E0 + E1 + 0.7; // empty, singly and doubly occupied; U = E2 + E0 - 2 E1

template<scalar S> void fill_qs(RandomChain<S> &chain, const std::vector<double> &cutoffs) {
  std::mt19937 gen{4711};
  chain.set_seed({{Invar(-1, 1), E0}, {Invar(0, 2), E1}, {Invar(1, 1), E2}},
                 {{Invar(0, 2), Invar(-1, 1), 1.0}, {Invar(1, 1), Invar(0, 2), -std::numbers::sqrt2}}); // d^dag_down |up> = - d^dag_up |down>
  for (const auto cutoff : cutoffs) {
    const auto previous = chain.previous();
    SubspaceStructure substruct(previous, *chain.sym);
    std::map<Invar, RawEigen<S>> raw;
    double lowest = 1e9;
    for (const auto &[I, layout] : substruct) {
      const auto dim = layout.total();
      if (!dim) continue;
      Matrix_traits<S> m(dim, dim);
      for (const auto i : range0(dim))
        for (const auto j : range0(dim)) m(i, j) = random_scalar<S>(gen);
      const ::Eigen::HouseholderQR<Matrix_traits<S>> qr(m);
      auto &r = raw.try_emplace(I, dim, dim).first->second;
      r.vec = qr.householderQ() * Matrix_traits<S>::Identity(dim, dim);
      for (const auto i : range0(dim)) r.val[i] = 0.5 + 0.5 * random_scalar<double>(gen);
      std::sort(r.val.begin(), r.val.end());
      lowest = std::min(lowest, r.val[0]);
    }
    for (auto &r : raw | ranges::views::values)
      for (auto &e : r.val) e -= lowest;
    chain.add_shell(raw, std::move(substruct), cutoff);
  }
  chain.set_density();
}

// The states |alpha S M> = sum_(S' j m) <S' M-m; j m|S M> |beta S' M-m> |j m> with the coefficients of the multiplets. The phases of the
// states of the added site do not matter for operators of the earlier sites.
template<scalar S> void expand(const RandomChain<S> &qs, RandomChain<S> &qsz, const std::vector<double> &cutoffs) {
  qsz.set_seed({{Invar(-1, 1), E0}, {Invar(0, 2), E1}, {Invar(0, 0), E1}, {Invar(1, 1), E2}},
               {{Invar(0, 2), Invar(-1, 1), 1.0}, {Invar(1, 1), Invar(0, 0), 1.0}, {Invar(0, 0), Invar(-1, 1), 1.0}, {Invar(1, 1), Invar(0, 2), -1.0}});
  const SU2Shell::Shell multiplets(1, true);
  const shell::Shell site(shell::Kind::QSZ, 1);
  struct State {
    double energy;
    Invar I; // of QS
    std::size_t alpha;
  };
  using States = std::map<Invar, std::vector<State>>; // [QSZ subspace], sorted by energy
  const auto expand_states = [](const DiagInfo<S> &diag, const bool only_kept) {
    States states;
    for (const auto &[I, eig] : diag)
      for (const auto M : projections(I.getqn(1) - 1))
        for (const auto a : range0(only_kept ? eig.getnrkept() : eig.getnrall())) states[Invar(I.getqn(0), M + 1)].push_back({eig.values.rel(a), I, static_cast<std::size_t>(a)});
    for (auto &list : states | ranges::views::values) ranges::stable_sort(list, {}, &State::energy);
    return states;
  };
  auto before = expand_states(qs.seed, true);
  for (const auto n : range0(cutoffs.size())) {
    const auto &diag = qs.shells[n].diag;
    const auto previous = qsz.previous();
    SubspaceStructure substruct(previous, *qsz.sym);
    std::map<Invar, RawEigen<S>> raw;
    for (const auto &[label, states] : expand_states(diag, false)) {
      const auto &layout = substruct.at(label);
      ASSERT_EQ(layout.total(), states.size());
      auto &r = raw.try_emplace(label, states.size(), states.size()).first->second;
      r.vec.setZero();
      const auto M = label.getqn(1) - 1;
      for (const auto row : range0(states.size())) {
        const auto &[E, I, alpha] = states[row];
        r.val[row] = E;
        for (const auto i : range0(site.size())) {
          const auto q = site.qn(i + 1).getqn(0), m = site.qn(i + 1).getqn(1);
          if (!before.contains(layout.ancestor(i))) continue;
          const auto &columns = before.at(layout.ancestor(i));
          for (const auto column : range0(columns.size()))
            for (const auto k : range0(multiplets.size())) {
              auto ancestor = I;
              ancestor.combine(multiplets.in(k + 1));
              if (ancestor != columns[column].I || multiplets.qn(k + 1).getqn(0) != q) continue;
              const auto j = multiplets.qn(k + 1).getqn(1) - 1;
              r.vec(row, layout.offset(i) + column) += S(cg(ancestor.getqn(1) - 1, M - m, j, m, I.getqn(1) - 1, M)) * diag.at(I).U.get(k)(alpha, columns[column].alpha);
            }
        }
      }
      EXPECT_LE((r.vec * r.vec.adjoint() - Matrix_traits<S>::Identity(r.vec.rows(), r.vec.rows())).cwiseAbs().maxCoeff(), 1e-12);
    }
    qsz.add_shell(raw, std::move(substruct), cutoffs[n]);
    before = expand_states(diag, true);
  }
  qsz.set_density();
}

// All functions of four legs that conserve charge and spin, with d or q, and functions with pairs, densities and spin flips
std::vector<OperatorTuple> all_requests() {
  std::vector<OperatorTuple> list{{"n_up"}, {"n_down"}, {"contact:q_up,ddag_up"}, {"contact:q_up,ddag_down"}, {"d_up"}};
  const std::string pair = "contact:q_up,d_down", pair_dag = "contact:qdag_up,ddag_down", flip = "contact:q_up,ddag_down", flip_dag = "contact:q_down,ddag_up";
  for (const auto &a : all_legs) {
    const auto b = conjugate(a);
    for (const auto &names : {OperatorTuple{d_id(a), d_id(b)}, {q_id(a), d_id(b)}, {d_id(a), q_id(b)}}) list.push_back(names);
    for (const std::string n : {"n_up", "n_down"})
      for (const auto &names : {OperatorTuple{d_id(a), d_id(b), n}, {q_id(a), n, d_id(b)}, {n, d_id(a), q_id(b)}, {d_id(a), n, n_id(a.spin), q_id(b)}}) list.push_back(names);
  }
  for (const auto &[a, b] : {std::pair{pair, pair_dag}, {pair_dag, pair}, {flip, flip_dag}, {flip_dag, flip}, {std::string("n_up"), std::string("n_down")}}) {
    list.push_back({a, b});
    list.push_back({a, "n_up", b});
    list.push_back({a, b, "n_down"});
    list.push_back({a, "n_up", b, "n_down"});
    list.push_back({a, b, "n_up", "n_up"});
    list.push_back({a, pair, b, pair_dag});
    list.push_back({flip, a, flip_dag, b});
  }
  list.push_back({"n_up", "n_up"});
  list.push_back({flip, "d_down", "ddag_up"});
  list.push_back({"d_down", flip, "qdag_up"});
  list.push_back({"ddag_up", "d_down", flip});
  list.push_back({pair, "ddag_down", "ddag_up"});
  list.push_back({"ddag_down", pair, "qdag_up"});
  list.push_back({"d_up", "d_down", pair_dag});
  list.push_back({flip, "n_up", "d_down", "ddag_up"});
  list.push_back({"d_up", flip_dag, "n_down", "qdag_down"});
  list.push_back({"d_up", "ddag_up", "d_down"}); // vanishes
  std::size_t count = 0;
  for (const auto &a : all_legs)
    for (const auto &b : all_legs)
      for (const auto &c : all_legs)
        for (const auto &d : all_legs) {
          const auto transfers = name_transfers();
          if (transfers.at(d_id(a)) + transfers.at(d_id(b)) + transfers.at(d_id(c)) + transfers.at(d_id(d)) != Transfer{}) continue;
          OperatorTuple names{d_id(a), d_id(b), d_id(c), d_id(d)};
          const std::array legs{a, b, c, d};
          if (count % 5 != 4) names[count % 5] = q_id(legs[count % 5]);
          list.push_back(names);
          count++;
        }
  EXPECT_EQ(count, 36u);
  return list;
}

// 'centred': functions of three operators without the averages of their operators, as in an mpnrg=psf run
template<scalar S>
std::vector<PsfEntry> calculate(const RandomChain<S> &chain, const std::vector<OperatorTuple> &requests, const std::optional<LogGrid> &grid, const std::size_t threads,
                                const bool centred = false) {
  const auto &algebra = Propagator<S>(*chain.sym).algebra();
  auto operators = make_anderson_operators(chain.seed_operators, chain.seed, std::nullopt, seed_tolerance, algebra);
  if (centred) operators.centred = centred_operators(operators.canonical, chain.seed_density, chain.seed);
  EXPECT_NEAR(operators.U, 0.7, 1e-12);
  std::vector<PsfEntry> entries(requests.size());
  std::vector<int> calls(requests.size());
  calculate_psfs<S>(chain, chain.seed, operators, requests, *chain.sym, grid, 1e-9, threads, 4e9, [&](const std::size_t r, PsfEntry e) {
    calls[r]++;
    entries[r] = std::move(e);
  });
  EXPECT_EQ(calls, std::vector<int>(requests.size(), 1));
  return entries;
}

// Largest difference of the weights at one position. Exact energies are the same numbers in both chains up to rounding.
double largest_difference(const PsfEntry &a, const PsfEntry &b) {
  std::map<std::vector<std::int64_t>, cmpl> sum;
  for (const auto &[e, factor] : {std::pair{&a, 1.0}, std::pair{&b, -1.0}})
    for (const auto i : range0(e->peaks())) {
      std::vector<std::int64_t> position;
      for (const auto k : range0(e->axes())) position.push_back(e->bins.empty() ? std::llround(e->energies[i * e->axes() + k] * 1e11) : e->bins[i * e->axes() + k]);
      sum[position] += factor * e->weights[i];
    }
  double largest = 0;
  for (const auto &w : sum | ranges::views::values) largest = std::max(largest, std::abs(w));
  return largest;
}

template<typename S> class MpnrgSU2 : public ::testing::Test {};
using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgSU2, ScalarTypes);

} // namespace

TYPED_TEST(MpnrgSU2, all_functions_agree_with_qsz) {
  using S = TypeParam;
  const auto requests = all_requests();
  for (const auto &[cutoffs, grid] : {std::pair{std::vector<double>{0.6, 0.5, 0.0}, std::optional<LogGrid>(LogGrid(2, 0.02, 2.5))},
                                      std::pair{std::vector<double>{2.0, 0.55, 0.4, 0.0}, std::optional<LogGrid>(LogGrid(1, 0.05, 0.6))}, // weight beyond the grid
                                      std::pair{std::vector<double>{2.0, 0.0}, std::optional<LogGrid>()}}) {
    const std::string label = grid ? fmt::format(", {} shells", cutoffs.size()) : ", exact energies";
    RandomChain<S> qs("QS", cutoffs.size());
    fill_qs(qs, cutoffs);
    const auto reduced = calculate(qs, requests, grid, 1), threads = calculate(qs, requests, grid, 3);
    RandomChain<S> qsz("QSZ", cutoffs.size());
    expand(qs, qsz, cutoffs);
    if (this->HasFatalFailure()) return;
    const auto expected = calculate(qsz, requests, grid, 1);
    std::array<double, 5> difference{}, size{};
    double total = 0, clamped = 0, repeated = 0;
    for (const auto r : range0(requests.size())) {
      const auto length = requests[r].size();
      ASSERT_EQ(reduced[r].operators, requests[r]);
      const auto d = largest_difference(reduced[r], expected[r]);
      if (d > 1e-12) std::cout << fmt::format("  {}: {:.2e}\n", fmt::join(requests[r], " "), d);
      difference[length] = std::max(difference[length], d);
      for (const auto &w : expected[r].weights) size[length] = std::max(size[length], std::abs(w));
      total = std::max(total, std::abs(reduced[r].total_weight - expected[r].total_weight));
      repeated = std::max(repeated, largest_difference(reduced[r], threads[r]));
      for (const auto k : range0(expected[r].clamped_weight.size())) clamped = std::max(clamped, std::abs(reduced[r].clamped_weight.at(k) - expected[r].clamped_weight[k]));
    }
    for (const auto length : range1(4)) {
      check(fmt::format("{} operators, QS - QSZ{}", length, label), difference[length], 1e-12);
      EXPECT_GT(size[length], 1e-3);
    }
    check("total weights, QS - QSZ" + label, total, 1e-12);
    check("weights beyond the grid, QS - QSZ" + label, clamped, 1e-12);
    check("three threads - one thread" + label, repeated, 1e-14);
  }
}

// Functions of three operators without the averages of their operators are the connected functions: with exact energies,
//   S[A, B, C] - <A> S[B, C] at (0, e) - <B> S[A, C] at (e, e) - <C> S[A, B] at (e, 0) + 2 <A><B><C> at (0, 0).
// All other functions are not changed.
TYPED_TEST(MpnrgSU2, connected_functions) {
  using S = TypeParam;
  auto requests = all_requests();
  requests.push_back({"d_up", "ddag_up", "contact:q_up,ddag_up"}); // U times the function of (d_up, ddag_up, n_down), which is requested as well
  requests.push_back({"d_up", "contact:q_up,ddag_up", "ddag_up"});
  const auto transfers = name_transfers();
  const auto has_average = [&](const std::string &name) { return transfers.at(name) == Transfer{}; };
  const auto position_of = [&](const OperatorTuple &names) {
    const auto it = ranges::find(requests, names);
    if (it != requests.end()) return static_cast<std::size_t>(it - requests.begin());
    requests.push_back(names);
    return requests.size() - 1;
  };
  struct Part {
    std::size_t at, average, pair; // position of the operator in the function, and requests
  };
  std::map<std::size_t, std::vector<Part>> parts; // [request of three operators with an average]
  for (const auto r : range0(requests.size())) {
    if (requests[r].size() != 3) continue;
    for (const auto c : range0(std::size_t{3})) {
      const auto names = requests[r]; // a copy: position_of() adds requests
      if (!has_average(names[c])) continue;
      const auto average = position_of({names[c]}), pair = position_of({names[c == 0 ? 1 : 0], names[c == 2 ? 1 : 2]});
      parts[r].push_back({c, average, pair});
    }
  }
  EXPECT_EQ(parts.size(), 36u);
  std::size_t three_averages = 0;

  using Weights = std::map<std::vector<std::int64_t>, cmpl>;
  const auto position = [](const PsfEntry &e, const std::size_t i, const std::size_t k) { return std::llround(e.energies[i * e.axes() + k] * 1e11); };
  for (const auto &[cutoffs, grid] : {std::pair{std::vector<double>{2.0, 0.0}, std::optional<LogGrid>()},
                                      std::pair{std::vector<double>{0.6, 0.5, 0.0}, std::optional<LogGrid>(LogGrid(2, 0.02, 2.5))}}) {
    RandomChain<S> qs("QS", cutoffs.size());
    fill_qs(qs, cutoffs);
    const auto reduced = calculate(qs, requests, grid, 2, true); // before the other chain sets the quantum numbers
    RandomChain<S> qsz("QSZ", cutoffs.size());
    expand(qs, qsz, cutoffs);
    if (this->HasFatalFailure()) return;
    const std::string label = grid ? ", bins" : ", exact energies";
    const auto total = calculate(qsz, requests, grid, 1), connected = calculate(qsz, requests, grid, 1, true);
    double unchanged = 0, sum = 0, distribution = 0, symmetry = 0, largest = 0;
    for (const auto r : range0(requests.size())) {
      const auto it = parts.find(r);
      EXPECT_EQ(connected[r].connected, it != parts.end()) << fmt::format("{}", fmt::join(requests[r], " "));
      EXPECT_EQ(reduced[r].connected, connected[r].connected);
      EXPECT_FALSE(total[r].connected);
      symmetry = std::max(symmetry, largest_difference(reduced[r], connected[r]));
      if (it == parts.end()) {
        unchanged = std::max(unchanged, largest_difference(connected[r], total[r]));
        continue;
      }
      // The disconnected part
      Weights expected;
      cmpl weight = total[r].total_weight, product = 1.0;
      for (const auto &part : it->second) {
        const auto average = total[part.average].weights.at(0);
        const auto &pair   = total[part.pair];
        weight -= average * pair.total_weight;
        product *= average;
        if (grid) continue;
        for (const auto i : range0(pair.peaks())) {
          const auto e = position(pair, i, 0);
          expected[{part.at == 0 ? 0 : e, part.at == 2 ? 0 : e}] -= average * pair.weights[i];
        }
      }
      if (it->second.size() == 3) {
        weight += 2.0 * product;
        expected[{0, 0}] += 2.0 * product;
        three_averages++;
      }
      sum = std::max(sum, std::abs(connected[r].total_weight - weight));
      cmpl added = 0;
      for (const auto &w : connected[r].weights) added += w;
      sum = std::max(sum, std::abs(connected[r].total_weight - added));
      for (const auto &w : total[r].weights) largest = std::max(largest, std::abs(w));
      if (grid) continue;
      for (const auto i : range0(total[r].peaks())) expected[{position(total[r], i, 0), position(total[r], i, 1)}] += total[r].weights[i];
      for (const auto i : range0(connected[r].peaks())) expected[{position(connected[r], i, 0), position(connected[r], i, 1)}] -= connected[r].weights[i];
      for (const auto &w : expected | ranges::views::values) distribution = std::max(distribution, std::abs(w));
    }
    check("other functions, with - without averages" + label, unchanged, grid ? 0.0 : 1e-14); // exact energies: other order of the sums
    check("total weights of the connected functions" + label, sum, 1e-12);
    check("connected functions, QS - QSZ" + label, symmetry, 1e-12);
    if (!grid) check("connected functions - functions without their disconnected parts", distribution, 1e-12);
    EXPECT_GT(largest, 1e-3);
  }
  EXPECT_GT(three_averages, 0u);
}

// Tensors of all ranks and signs against the solver's own recalculation
TYPED_TEST(MpnrgSU2, propagation) {
  using S = TypeParam;
  const std::vector<double> cutoffs{2.0, 0.6, 0.0};
  RandomChain<S> chain("QS", 3);
  fill_qs(chain, cutoffs);
  const auto &shell = chain.shells.back();
  auto previous = chain.shells[1].diag;
  previous.truncate_perform();
  const Propagator<S> propagate(*chain.sym);
  std::mt19937 gen{99};
  const auto random = [&](const Transfer t, const Parity parity) {
    TransferOperator<S> op(t, parity, algebra_qs());
    for (const auto &[ket, eig] : previous)
      for (const auto &bra : algebra_qs().bras(t, ket)) {
        const auto it = previous.find(bra);
        if (it == previous.end() || !it->second.getnrstored() || !eig.getnrstored()) continue;
        Matrix_traits<S> m(it->second.getnrstored(), eig.getnrstored());
        for (const auto i : range0(size1(m)))
          for (const auto j : range0(size2(m))) m(i, j) = random_scalar<S>(gen);
        op.add(bra, ket, m);
      }
    return op;
  };
  const auto residual = [&](const MatrixElements<S> &solver, const TransferOperator<S> &op) {
    const auto ours = propagate(shell.diag, shell.substruct, op);
    double r = 0;
    std::size_t common = 0;
    for (const auto &[sectors, m] : solver) {
      const auto *x = ours.find(sectors.first, sectors.second);
      if (x) common++;
      r = std::max(r, double((x ? Matrix_traits<S>(m - *x) : m).cwiseAbs().maxCoeff()));
    }
    EXPECT_GT(common, 4u);
    EXPECT_EQ(common, ours.blocks().size());
    return r;
  };
  const auto d = random({1, 1}, Parity::odd), t = random({0, 2}, Parity::even), n = random({0, 0}, Parity::even);
  check("doublet - recalc_doublet", residual(chain.sym->recalc_doublet(shell.diag, shell.substruct, d.blocks()), d), 1e-13);
  check("triplet - recalc_triplet", residual(chain.sym->recalc_triplet(shell.diag, shell.substruct, t.blocks()), t), 1e-13);
  check("singlet - recalc_singlet", residual(chain.sym->recalc_singlet(shell.diag, shell.substruct, n.blocks(), 1), n), 1e-13);
  // The solver has no tensors with other charges. The adjoint tensor must be propagated consistently with the tensor.
  double adjoints = 0;
  for (const auto &op : {d, t, random({-2, 2}, Parity::even), random({-2, 0}, Parity::even), random({0, 4}, Parity::even)})
    adjoints = std::max(adjoints, max_abs(adjoint(propagate(shell.diag, shell.substruct, op)) - propagate(shell.diag, shell.substruct, adjoint(op))));
  check("adjoint tensor, before - after the propagation", adjoints, 1e-13);
}

TYPED_TEST(MpnrgSU2, seed_operators) {
  using S = TypeParam;
  RandomChain<S> chain("QS", 1);
  fill_qs(chain, {0.0});
  const auto &A_d = chain.seed_operators.opd.at("A_d");
  const auto ops = make_anderson_tensors(A_d, chain.seed);
  EXPECT_DOUBLE_EQ(ops.U, 0.7);
  check("CAR", ops.car_residual, 1e-14);
  check("{[d, H], d}", ops.interaction_residual, 1e-14);
  EXPECT_EQ(ops.canonical.size(), 5u);
  for (const auto &[id, t] : tensor_transfers()) EXPECT_EQ(ops.canonical.at(id).transfer(), t);
  check("adj adj d = d", max_abs(adjoint(adjoint(ops.canonical.at(d_tensor_id))) - ops.canonical.at(d_tensor_id)), 1e-14);
  check("adj spin = -spin", max_abs(adjoint(ops.canonical.at(spin_tensor_id)) + ops.canonical.at(spin_tensor_id)), 1e-14);
  auto wrong_sign = A_d; // a relative sign of the two reduced matrix elements is a gauge, their ratio is not
  wrong_sign.begin()->second *= S(1.01);
  EXPECT_THROW(static_cast<void>(make_anderson_tensors(wrong_sign, chain.seed)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(make_anderson_tensors(A_d, chain.seed, 0.71)), std::invalid_argument);
}
