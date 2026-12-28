// Symmetry algebra of the multipoint NRG (mpnrg) engine: everything that depends on the symmetry type.
//
// The engine works with blocks <bra||O||ket> of operators between invariant subspaces. An Algebra knows which blocks an operator can
// have, and the factors with which blocks are combined in products, traces, adjoints, and in the propagation to the next shell. The
// contraction code applies these factors to whole blocks and contains no reference to a symmetry type. QSZ: U(1) charge and U(1) spin
// projection, all factors are 1. QS: U(1) charge and SU(2) spin.
//
// Conventions for QS. All spins and ranks in the code are twice the (half-)integer values. J, M: spin of a subspace and its projection.
//
// - Reduced matrix elements, as in the solver (su2_shell.hpp): <J M|T_m|J' M'> = <J' M'; k m | J M> <J||T||J'> for the component m
//   of a tensor operator T of rank k. A scalar (k = 0) has the reduced matrix elements <J M|T|J M>.
// - Products are coupled in the order of the operators: (A x B)^K_M = sum <a m_a; b m_b | K M> A_ma B_mb.
// - Adjoint tensors: (adj T)_m = (-1)^(k + s m) (T_-m)^dag with s = +1 if T does not increase the charge and s = -1 otherwise, so that
//   adj adj T = T for operators with a charge; those with half-integer rank have one, because the charge fixes the parity.
// - The functions are Tr[rho (X x Y)^0_0]. The density matrix is a scalar, its elements are weights of single states.

#ifndef _mpnrg_algebra_hpp_
#define _mpnrg_algebra_hpp_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <compare>
#include <cstddef>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "../abelian_shell.hpp"
#include "../invar.hpp"
#include "../recalc.hpp"
#include "../su2_shell.hpp"
#include "../symmetry/su2-tables.hpp"

namespace NRG::mpnrg {

// Behaviour of an operator under the symmetry. QSZ: change of the quantum numbers (Q, 2S_z) from ket to bra. QS: change of Q, and
// twice the rank of the tensor operator. The arithmetic operators and bra() are those of QSZ; code for all types uses Algebra.
struct Transfer {
  int charge = 0;
  int spin   = 0; // Delta(2S_z), or twice the rank

  [[nodiscard]] constexpr auto operator<=>(const Transfer &) const = default;
  [[nodiscard]] constexpr Transfer operator+(const Transfer &other) const { return {charge + other.charge, spin + other.spin}; }
  [[nodiscard]] constexpr Transfer operator-() const { return {-charge, -spin}; }
  [[nodiscard]] Invar invar() const { return Invar(charge, spin); }
  [[nodiscard]] Invar bra(Invar ket) const {
    ket.combine(invar());
    return ket;
  }
  // The label SSZ is 2S_z+1; the constant cancels.
  [[nodiscard]] static Transfer between(const Invar &bra, const Invar &ket) {
    return {bra.getqn(0) - ket.getqn(0), bra.getqn(1) - ket.getqn(1)};
  }
  [[nodiscard]] std::string str() const { return fmt::format("(dQ={}, d2Sz={})", charge, spin); }
};

// Sites added to the chain in one shell: coefficients for operators of the earlier sites
class AddedSites {
 public:
   // <bra||O||ket> += factor U_bra(i) <anc_i||O||anc_j> U_ket(j)^dagger for the combinations i = bra, j = ket, numbered from 0
   struct Row {
     std::size_t bra, ket;
     double factor;
   };
   virtual ~AddedSites() = default;
   [[nodiscard]] virtual std::size_t size() const = 0;               // number of combinations
   [[nodiscard]] virtual const Invar &in(std::size_t i) const = 0;   // the ancestor of I is I.combine(in(i))
   // The reference remains valid. Can be called from several threads.
   [[nodiscard]] virtual const std::vector<Row> &rows(const Invar &bra, const Transfer &t, const Invar &ket, bool fermionic) const = 0;
};

class Algebra {
 public:
   Algebra() = default;
   Algebra(const Algebra &) = delete;
   Algebra &operator=(const Algebra &) = delete;
   virtual ~Algebra() = default;

   [[nodiscard]] virtual std::string symtype() const = 0;
   [[nodiscard]] virtual std::unique_ptr<AddedSites> added_sites(std::size_t channels) const = 0;

   // Labels
   [[nodiscard]] virtual int multiplicity(const Invar &I) const = 0;
   [[nodiscard]] virtual Invar invar(const Transfer &t) const = 0; // in the form used by Symmetry::triangle_inequality()
   [[nodiscard]] virtual bool possible(const Transfer &t, bool fermionic) const = 0;
   [[nodiscard]] virtual std::vector<Invar> bras(const Transfer &t, const Invar &ket) const = 0; // all bra with <bra||T||ket> != 0
   [[nodiscard]] virtual bool connects(const Invar &bra, const Transfer &t, const Invar &ket) const = 0;
   [[nodiscard]] virtual Transfer conjugate(const Transfer &t) const = 0;                         // of the adjoint operator
   [[nodiscard]] virtual std::vector<Transfer> products(const Transfer &a, const Transfer &b) const = 0;
   [[nodiscard]] std::vector<Invar> kets(const Transfer &t, const Invar &bra) const { return bras(conjugate(t), bra); }
   // For operators and products with a single possibility
   [[nodiscard]] Invar only_bra(const Transfer &t, const Invar &ket) const { return only(bras(t, ket)); }
   [[nodiscard]] Transfer only_product(const Transfer &a, const Transfer &b) const { return only(products(a, b)); }

   // Factors
   // <1||(A x B)^ab||3> = sum_2 product(1, 2, 3, a, b, ab) <1||A||2> <2||B||3>
   [[nodiscard]] virtual double product(const Invar &I1, const Invar &I2, const Invar &I3, const Transfer &a, const Transfer &b, const Transfer &ab) const = 0;
   // Tr[rho (X x Y)^0] = sum_12 trace(1, 2, x) tr(rho_1 <1||X||2> <2||Y||1>), where x is the transfer of X, and that of Y is its conjugate.
   // With the multiplicity of 1.
   [[nodiscard]] virtual double trace(const Invar &I1, const Invar &I2, const Transfer &x) const = 0;
   // <bra||adj T||ket> = adjoint(bra, ket, t) <ket||T||bra>^dagger, where t is the transfer of T
   [[nodiscard]] virtual double adjoint(const Invar &bra, const Invar &ket, const Transfer &t) const = 0;
   // sum <a m_a; b m_b | ab> B_mb A_ma = exchange(a, b, ab) (B x A)^ab
   [[nodiscard]] virtual double exchange(const Transfer &a, const Transfer &b, const Transfer &ab) const = 0;
   // ((A x B)^ab x (C x D))^0 = sum_bc recoupling(a, b, c, d, ab, bc) ((A x (B x C)^bc) x D)^0
   [[nodiscard]] virtual double recoupling(const Transfer &a, const Transfer &b, const Transfer &c, const Transfer &d, const Transfer &ab,
                                           const Transfer &bc) const = 0;
   // Component m of T (twice the value; not used in QSZ): (T_m)^dag = factor (adj T)_component
   struct Component {
     int m;
     double factor;
   };
   [[nodiscard]] virtual Component adjoint_component(const Transfer &t, int m) const = 0;
   // Coefficient of Tr[rho F] in Tr[rho O_1 ... O_l] for the components m of the operators, where F is the function with this coupling
   // channel: O_1, (O_1 x O_2)^0, ((O_1 x O_2) x O_3)^0 or ((O_1 x O_2) x (O_3 x O_4))^0, and channel is the transfer of (O_1 x O_2).
   [[nodiscard]] virtual double coupling(const std::vector<Transfer> &t, const std::vector<int> &m, const Transfer &channel) const = 0;

   // All channels of a function of these operators; none if it vanishes by symmetry. For a single operator the channel is not used.
   [[nodiscard]] std::vector<Transfer> channels(const std::vector<Transfer> &t) const {
     const Transfer zero;
     if (t.size() == 1) return t.front() == zero ? std::vector<Transfer>{zero} : std::vector<Transfer>{};
     auto result = products(t.at(0), t.at(1));
     std::erase_if(result, [&](const Transfer &x) {
       if (t.size() == 2) return x != zero;
       if (t.size() == 3) return x != conjugate(t[2]);
       const auto others = products(t.at(2), t.at(3));
       return std::find(others.begin(), others.end(), conjugate(x)) == others.end();
     });
     return result;
   }

 private:
   template<typename T> [[nodiscard]] static T only(const std::vector<T> &list) {
     if (list.size() != 1) throw std::logic_error("mpnrg: the transfer does not determine the subspace or the product.");
     return list.front();
   }
};

// U(1) charge x U(1) spin projection. The components of operators have different transfers, and all factors are 1.
class AlgebraQSZ final : public Algebra {
 private:
   class Sites final : public AddedSites {
     AbelianShell::Shell shell;
     std::array<std::vector<Row>, 2> tables; // [fermionic]

    public:
     explicit Sites(const std::size_t channels) : shell(AbelianShell::Kind::QSZ, channels) {
       for (const bool fermionic : {false, true})
         for (const auto &[i, ip, factor] : shell.recalc_rows(fermionic)) tables[fermionic].push_back({i - 1, ip - 1, factor});
     }
     [[nodiscard]] std::size_t size() const override { return shell.size(); }
     [[nodiscard]] const Invar &in(const std::size_t i) const override { return shell.in(i + 1); }
     [[nodiscard]] const std::vector<Row> &rows(const Invar &, const Transfer &, const Invar &, const bool fermionic) const override { return tables[fermionic]; }
   };

 public:
   [[nodiscard]] std::string symtype() const override { return "QSZ"; }
   [[nodiscard]] std::unique_ptr<AddedSites> added_sites(const std::size_t channels) const override { return std::make_unique<Sites>(channels); }
   [[nodiscard]] int multiplicity(const Invar &) const override { return 1; }
   [[nodiscard]] Invar invar(const Transfer &t) const override { return t.invar(); }
   // The charge fixes the fermion parity; a contradictory parity would give wrong fermionic signs.
   [[nodiscard]] bool possible(const Transfer &t, const bool fermionic) const override {
     return (t.charge % 2 != 0) == fermionic && (t.charge + t.spin) % 2 == 0;
   }
   [[nodiscard]] std::vector<Invar> bras(const Transfer &t, const Invar &ket) const override { return {t.bra(ket)}; }
   [[nodiscard]] bool connects(const Invar &bra, const Transfer &t, const Invar &ket) const override { return Transfer::between(bra, ket) == t; }
   [[nodiscard]] Transfer conjugate(const Transfer &t) const override { return -t; }
   [[nodiscard]] std::vector<Transfer> products(const Transfer &a, const Transfer &b) const override { return {a + b}; }
   [[nodiscard]] double product(const Invar &, const Invar &, const Invar &, const Transfer &, const Transfer &, const Transfer &) const override { return 1; }
   [[nodiscard]] double trace(const Invar &, const Invar &, const Transfer &) const override { return 1; }
   [[nodiscard]] double adjoint(const Invar &, const Invar &, const Transfer &) const override { return 1; }
   [[nodiscard]] double exchange(const Transfer &, const Transfer &, const Transfer &) const override { return 1; }
   [[nodiscard]] double recoupling(const Transfer &, const Transfer &, const Transfer &, const Transfer &, const Transfer &, const Transfer &) const override { return 1; }
   [[nodiscard]] Component adjoint_component(const Transfer &, const int m) const override { return {m, 1.0}; }
   [[nodiscard]] double coupling(const std::vector<Transfer> &, const std::vector<int> &, const Transfer &) const override { return 1; }
};

// Wigner 6j symbol {j1 j2 j3; j4 j5 j6} by the Racah formula; the arguments are twice the values.
[[nodiscard]] inline double six_j(const int j1, const int j2, const int j3, const int j4, const int j5, const int j6) {
  static const auto factorials = [] {
    std::array<double, 171> f{1.0};
    for (std::size_t n = 1; n < f.size(); n++) f[n] = f[n - 1] * double(n);
    return f;
  }();
  const auto fact = [](const int twice) { return factorials.at(static_cast<std::size_t>(twice / 2)); };
  double norm = 1;
  const std::array<std::array<int, 3>, 4> triads{{{j1, j2, j3}, {j1, j5, j6}, {j4, j2, j6}, {j4, j5, j3}}};
  for (const auto &[a, b, c] : triads) {
    if (a < 0 || b < 0 || c < std::abs(a - b) || c > a + b || (a + b + c) % 2 != 0) return 0;
    norm *= std::sqrt(fact(a + b - c) * fact(a - b + c) * fact(-a + b + c) / fact(a + b + c + 2));
  }
  int first = 0;
  for (const auto &[a, b, c] : triads) first = std::max(first, a + b + c);
  const std::array<int, 3> upper{j1 + j2 + j4 + j5, j2 + j3 + j5 + j6, j3 + j1 + j6 + j4};
  double sum = 0;
  for (int t = first; t <= *std::min_element(upper.begin(), upper.end()); t += 2) {
    double term = fact(t + 2);
    for (const auto &[a, b, c] : triads) term /= fact(t - a - b - c);
    for (const auto u : upper) term /= fact(u - t);
    sum += (t / 2) % 2 == 0 ? term : -term;
  }
  return norm * sum;
}

// U(1) charge x SU(2) spin. The conventions are at the beginning of this file. The label of a subspace is (Q, 2S+1).
class AlgebraQS final : public Algebra {
 private:
   class Sites final : public AddedSites {
     SU2Shell::Shell shell;
     SU2Shell::Cache<std::tuple<int, int, int, bool>, std::vector<Row>> tables; // 2S of the bra, twice the rank, 2S of the ket, fermionic

    public:
     explicit Sites(const std::size_t channels) : shell(channels, true) {}
     [[nodiscard]] std::size_t size() const override { return shell.size(); }
     [[nodiscard]] const Invar &in(const std::size_t i) const override { return shell.in(i + 1); }
     [[nodiscard]] const std::vector<Row> &rows(const Invar &bra, const Transfer &t, const Invar &ket, const bool fermionic) const override {
       const std::tuple key{twice_spin(bra), t.spin, twice_spin(ket), fermionic};
       return tables.get(key, [&] {
         std::vector<Row> r;
         for (const auto &[i, ip, factor] : shell.recalc_tensor(t.spin, twice_spin(bra), twice_spin(ket), fermionic)) r.push_back({i - 1, ip - 1, factor});
         return r;
       });
     }
   };

   [[nodiscard]] static int twice_spin(const Invar &I) { return I.getqn(1) - 1; }
   // (-1)^(n/2) for an even n
   [[nodiscard]] static double sign(const int n) {
     if (n % 2 != 0) throw std::logic_error("mpnrg: half-integer power of -1.");
     return n % 4 == 0 ? 1.0 : -1.0;
   }
   [[nodiscard]] static bool triangle(const int a, const int b, const int c) { return c >= std::abs(a - b) && c <= a + b && (a + b + c) % 2 == 0; }

 public:
   [[nodiscard]] std::string symtype() const override { return "QS"; }
   [[nodiscard]] std::unique_ptr<AddedSites> added_sites(const std::size_t channels) const override { return std::make_unique<Sites>(channels); }
   [[nodiscard]] int multiplicity(const Invar &I) const override { return I.getqn(1); }
   [[nodiscard]] Invar invar(const Transfer &t) const override { return Invar(t.charge, t.spin + 1); }
   [[nodiscard]] bool possible(const Transfer &t, const bool fermionic) const override {
     return t.spin >= 0 && (t.charge % 2 != 0) == fermionic && (t.charge + t.spin) % 2 == 0;
   }
   [[nodiscard]] std::vector<Invar> bras(const Transfer &t, const Invar &ket) const override {
     std::vector<Invar> result;
     const auto j = twice_spin(ket);
     for (int i = std::abs(j - t.spin); i <= j + t.spin; i += 2) result.emplace_back(ket.getqn(0) + t.charge, i + 1);
     return result;
   }
   [[nodiscard]] bool connects(const Invar &bra, const Transfer &t, const Invar &ket) const override {
     return bra.getqn(0) == ket.getqn(0) + t.charge && triangle(twice_spin(bra), twice_spin(ket), t.spin);
   }
   [[nodiscard]] Transfer conjugate(const Transfer &t) const override { return {-t.charge, t.spin}; }
   [[nodiscard]] std::vector<Transfer> products(const Transfer &a, const Transfer &b) const override {
     std::vector<Transfer> result;
     for (int k = std::abs(a.spin - b.spin); k <= a.spin + b.spin; k += 2) result.push_back({a.charge + b.charge, k});
     return result;
   }

   // With the definitions, <J1 M1|A_ma B_mb|J3 M3> = sum_2 <J2 M2; a m_a|J1 M1> <J3 M3; b m_b|J2 M2> <1||A||2> <2||B||3>: the ket is coupled
   // first to b and then to a. Coupling b and a first gives the operator of rank K, up to the order in <a m_a; b m_b|K M>:
   //   factor = (-1)^(a+b-K) <((J3 b)J2 a)J1|(J3 (b a)K)J1> = (-1)^(a+b-K) (-1)^(J3+b+a+J1) sqrt((2J2+1)(2K+1)) {J3 b J2; a J1 K}.
   [[nodiscard]] double product(const Invar &I1, const Invar &I2, const Invar &I3, const Transfer &a, const Transfer &b, const Transfer &ab) const override {
     if (!connects(I1, a, I2) || !connects(I2, b, I3) || !connects(I1, ab, I3) || !triangle(a.spin, b.spin, ab.spin)) return 0;
     const auto J1 = twice_spin(I1), J2 = twice_spin(I2), J3 = twice_spin(I3);
     return sign(a.spin + b.spin - ab.spin) * sign(J3 + b.spin + a.spin + J1) * std::sqrt(double(J2 + 1) * double(ab.spin + 1))
        * six_j(J3, b.spin, J2, a.spin, J1, ab.spin);
   }
   // (2J1+1) product(1, 2, 1, k, k, 0), with {J1 k J2; k J1 0} = (-1)^(J1+k+J2) / sqrt((2J1+1)(2k+1)):
   //   (-1)^(J2-J1+k) sqrt((2J1+1)(2J2+1)/(2k+1))
   [[nodiscard]] double trace(const Invar &I1, const Invar &I2, const Transfer &x) const override {
     if (!connects(I1, x, I2)) return 0;
     const auto J1 = twice_spin(I1), J2 = twice_spin(I2);
     return sign(J2 - J1 + x.spin) * std::sqrt(double(J1 + 1) * double(J2 + 1) / double(x.spin + 1));
   }
   // From <J M; k -m|J' M'> = (-1)^(k-m) (-1)^(J'+k-J) sqrt((2J'+1)/(2J+1)) <J' M'; k m|J M>, J = bra, J' = ket. The two phases of the
   // definition of adj T differ by (-1)^(2m) = (-1)^(2k).
   [[nodiscard]] double adjoint(const Invar &bra, const Invar &ket, const Transfer &t) const override {
     const auto J = twice_spin(bra), Jp = twice_spin(ket);
     return (t.charge <= 0 ? sign(2 * t.spin) : 1.0) * sign(Jp + t.spin - J) * std::sqrt(double(Jp + 1) / double(J + 1));
   }
   // <a m_a; b m_b|K M> = (-1)^(a+b-K) <b m_b; a m_a|K M>
   [[nodiscard]] double exchange(const Transfer &a, const Transfer &b, const Transfer &ab) const override { return sign(a.spin + b.spin - ab.spin); }
   // <((a b)ab c)d|(a (b c)bc)d> = (-1)^(a+b+c+d) sqrt((2ab+1)(2bc+1)) {a b ab; c d bc}. The step from ((a b)ab (c d)ab)0 to
   // (((a b)ab c)d d)0 has the coefficient (-1)^(2(ab+c+d)) = 1.
   [[nodiscard]] double recoupling(const Transfer &a, const Transfer &b, const Transfer &c, const Transfer &d, const Transfer &ab,
                                   const Transfer &bc) const override {
     return sign(a.spin + b.spin + c.spin + d.spin) * std::sqrt(double(ab.spin + 1) * double(bc.spin + 1))
        * six_j(a.spin, b.spin, ab.spin, c.spin, d.spin, bc.spin);
   }
   [[nodiscard]] Component adjoint_component(const Transfer &t, const int m) const override { return {-m, sign(t.charge <= 0 ? t.spin - m : t.spin + m)}; }
   // Only the scalar part of a product has an average, so that each operator product is replaced by its Clebsch-Gordan series.
   [[nodiscard]] double coupling(const std::vector<Transfer> &t, const std::vector<int> &m, const Transfer &channel) const override {
     using SU2Shell::clebsch_gordan;
     if (t.size() == 1) return t[0].spin == 0 ? 1.0 : 0.0;
     const auto K = channel.spin, M = m.at(0) + m.at(1);
     const auto first = clebsch_gordan(t.at(0).spin, m[0], t.at(1).spin, m[1], K, M);
     if (t.size() == 2) return K == 0 ? first : 0.0;
     const auto second = t.size() == 3 ? (t[2].spin == K && m.at(2) == -M ? 1.0 : 0.0) : clebsch_gordan(t.at(2).spin, m.at(2), t.at(3).spin, m.at(3), K, -M);
     return first * second * clebsch_gordan(K, M, K, -M, 0, 0);
   }
};

[[nodiscard]] inline const Algebra &algebra_qsz() {
  static const AlgebraQSZ algebra;
  return algebra;
}
[[nodiscard]] inline const Algebra &algebra_qs() {
  static const AlgebraQS algebra;
  return algebra;
}
[[nodiscard]] inline const Algebra &algebra_of(const std::string &symtype) {
  for (const auto *algebra : {&algebra_qsz(), &algebra_qs()})
    if (algebra->symtype() == symtype) return *algebra;
  throw std::invalid_argument(fmt::format("mpnrg supports only the symmetry types QSZ and QS, not {}.", symtype));
}

} // namespace NRG::mpnrg

#endif
