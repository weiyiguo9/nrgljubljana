// Seed operators of the symmetric improved estimators for the single-orbital Anderson model (Lihm et al., arXiv:2310.12098).
//
// The interaction is H_int = U n_up n_down, without the particle-hole shift: U (n_up - 1/2)(n_down - 1/2) has the same
// quartic part, but a different split into H_int and one-body terms and thus different q. With s' the spin opposite to s,
//   q_s = [d_s, H_int] = U n_s' d_s,      q^dag_s = (q_s)^dag = [H_int, d^dag_s],
//   {q_s, d^dag_s} = U n_s',  {q_s, d^dag_s'} = -U d^dag_s' d_s,  {q_s, d_s'} = U d_s' d_s,  {q_s, d_s} = 0,
// and the contacts with q^dag are the adjoints. All of them are computed as products of matrices, which requires the
// complete basis of the seed. They must not be recomputed in this way in later, truncated shells.

#ifndef _mpnrg_registry_hpp_
#define _mpnrg_registry_hpp_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <range/v3/all.hpp>

#include "operator_names.hpp"
#include "types.hpp"
#include "abelian_transfer.hpp"

namespace NRG::mpnrg {

inline constexpr double seed_tolerance = 1e-10;

// Changes of (Q, 2S_z) by the operators of adjoint_names(), for all symmetry types
[[nodiscard]] inline std::map<OperatorId, Transfer> name_transfers() {
  std::map<OperatorId, Transfer> result{{n_id(Spin::up), {}}, {n_id(Spin::down), {}}};
  const auto transfer = [](const Leg &leg) { return leg.dagger ? Transfer{1, leg.spin == Spin::up ? 1 : -1} : Transfer{-1, leg.spin == Spin::up ? -1 : 1}; };
  for (const auto &a : all_legs) {
    result[d_id(a)] = result[q_id(a)] = transfer(a);
    for (const auto &b : all_legs) result[contact_id(a, b)] = transfer(a) + transfer(b);
  }
  return result;
}

template<scalar S>
struct AndersonOperators {
  static constexpr const char *interaction = "H_int = U n_up n_down";
  double U = 0;
  double car_residual = 0;         // largest deviation from the canonical anticommutation relations of d, d^dag
  double interaction_residual = 0; // see check_interaction()
  OperatorSet<S> operators;        // QSZ only: d, q (4 each), n (2) and contacts (16), see d_id(), q_id(), n_id(), contact_id()
  OperatorSet<S> canonical;        // QSZ: the eight operators of canonical_forms(); QS: the five tensors of tensor_forms()
  CanonicalForms forms;            // all operators in terms of the canonical ones
  OperatorSet<S> centred;          // result of centred_operators(), or empty: then no averages are subtracted

  // Functions of three operators are calculated from the operators without their averages, where 'centred' has them. They are then
  // the connected functions: S[A - <A>, B - <B>, C - <C>] is S[A, B, C] without its disconnected part.
  [[nodiscard]] bool subtracts_average(const OperatorId &canonical_id, const std::size_t operators_of_function) const {
    return operators_of_function == 3 && centred.contains(centred_id(canonical_id));
  }
  [[nodiscard]] const auto &factor(const OperatorId &canonical_id, const std::size_t operators_of_function) const {
    return subtracts_average(canonical_id, operators_of_function) ? centred.at(centred_id(canonical_id)) : canonical.at(canonical_id);
  }

  [[nodiscard]] const auto &d(const Leg &leg) const { return operators.at(d_id(leg)); }
  [[nodiscard]] const auto &q(const Leg &leg) const { return operators.at(q_id(leg)); }
  [[nodiscard]] const auto &n(const Spin spin) const { return operators.at(n_id(spin)); }
  [[nodiscard]] const auto &contact(const Leg &a, const Leg &b) const { return operators.at(contact_id(a, b)); }
};

// Largest deviation of {d_a, d_b} from the canonical values, for all pairs of legs. 'd' returns the operator of a leg.
template<scalar S, typename F> [[nodiscard]] double car_residual(const DiagInfo<S> &diag, F &&d) {
  double residual = 0;
  for (const auto &a : all_legs)
    for (const auto &b : all_legs) {
      auto deviation = graded_commutator<S>(d(a), d(b));
      if (a.spin == b.spin && a.dagger != b.dagger) deviation -= identity(diag);
      const double value = max_abs(deviation);
      if (!(value <= residual)) residual = value; // keeps NaN
    }
  return residual;
}

// Commutator [O, H] with the Hamiltonian of the shell, H = diag(E), in the units of Eigen::values.abs().
template<scalar S> [[nodiscard]] TransferOperator<S> commutator_with_energy(const TransferOperator<S> &op, const DiagInfo<S> &diag) {
  TransferOperator<S> result(op.transfer(), op.parity(), op.algebra());
  for (const auto &[sectors, matrix] : op.blocks()) {
    const auto &bra = diag.at(sectors.first).values;
    const auto &ket = diag.at(sectors.second).values;
    auto block = matrix;
    for (const auto i : range0(size1(block)))
      for (const auto j : range0(size2(block))) block(i, j) *= ket.abs(j) - bra.abs(i);
    result.add(sectors.first, sectors.second, std::move(block));
  }
  return result;
}

// One-body terms of H contribute only multiples of the unit operator to {[d_up, H], d_down}, and by charge conservation
// they do not contribute at all. The anticommutator with the full H thus equals {q_up, d_down}. This tests U, its units
// and the absence of other interactions of the impurity against the energies. Returns the largest deviation.
template<scalar S>
[[nodiscard]] double check_interaction(const DiagInfo<S> &diag, const TransferOperator<S> &d_up, const TransferOperator<S> &d_down,
                                       const TransferOperator<S> &contact) {
  return max_abs(graded_commutator(commutator_with_energy(d_up, diag), d_down) - contact);
}

// Largest absolute energy of the seed, at least 1: the unit of the rounding errors of commutators with the Hamiltonian.
template<scalar S> [[nodiscard]] double seed_energy_scale(const DiagInfo<S> &diag) {
  double scale = 1.0;
  for (const auto &eig : diag.eigs())
    for (const auto i : range0(eig.values.size())) scale = std::max(scale, std::abs(eig.values.abs(i)));
  return scale;
}

// The value of U for which 'anticommutator' = U 'pair' holds best (least squares), with {[d_up, H], d_down} = U d_down d_up, see
// check_interaction(). The seed itself thus determines U; whether H_int has the form U n_up n_down at all is tested by the residual of the identity. U is
// rounded to 12 digits, which removes the rounding errors: seeds that differ only in the bath, e.g. in z, give the same U.
template<scalar S>
[[nodiscard]] double interaction_from_seed(const DiagInfo<S> &diag, const TransferOperator<S> &anticommutator, const TransferOperator<S> &pair,
                                           const double tolerance = seed_tolerance) {
  double overlap = 0, norm = 0;
  for (const auto &[sectors, matrix] : pair.blocks()) {
    norm += matrix.squaredNorm();
    if (const auto *x = anticommutator.find(sectors.first, sectors.second)) overlap += std::real(matrix.conjugate().cwiseProduct(*x).sum());
  }
  if (!(norm > 0)) throw std::invalid_argument("mpnrg: d_down d_up vanishes in the seed.");
  const auto U = overlap / norm;
  if (std::abs(U) <= tolerance * seed_energy_scale(diag)) return 0.0; // without interaction only rounding errors remain
  return std::stod(fmt::format("{:.12g}", U));
}

// The impurity and chain sites of the seed have 4 states each. 'diag' must contain all of them.
template<scalar S> void check_complete_seed(const DiagInfo<S> &diag, const Algebra &algebra) {
  std::size_t states = 0;
  for (const auto &[I, eig] : diag) {
    if (eig.getnrkept() != eig.getnrall() || eig.getnrstored() != eig.getnrall())
      throw std::invalid_argument(fmt::format("mpnrg: the seed is truncated in subspace ({}).", I.str()));
    states += eig.getnrall() * static_cast<std::size_t>(algebra.multiplicity(I));
  }
  if (states < 4 || !std::has_single_bit(states) || std::countr_zero(states) % 2 != 0)
    throw std::invalid_argument(fmt::format("mpnrg: the seed has {} states, which is not a power of 4; its basis is incomplete.", states));
}

template<scalar S> void check_residuals(const AndersonOperators<S> &ops, const DiagInfo<S> &diag, const double tolerance) {
  if (!(ops.car_residual <= tolerance))
    throw std::invalid_argument(fmt::format("mpnrg: A_d violates the canonical anticommutation relations by {}. The seed basis is incomplete or the "
                                            "normalization of A_d is wrong.", ops.car_residual));
  const double scale = std::max(seed_energy_scale(diag), std::abs(ops.U));
  if (!(ops.interaction_residual <= tolerance * scale))
    throw std::invalid_argument(fmt::format("mpnrg: the energies of the seed are not consistent with {} for U={} (deviation {}). The "
                                            "impurity must have a single orbital without other interactions.",
                                            AndersonOperators<S>::interaction, ops.U, ops.interaction_residual));
}

// Build all operators from the creation operator of the impurity level in the seed, the doublet A_d in 'data'. 'diag' is the seed
// eigensystem. U is in the units of the parameters of the model (half-bandwidth), i.e. of Eigen::values.abs(). Without U it is
// determined from the seed.
template<scalar S>
[[nodiscard]] AndersonOperators<S> make_anderson_operators(const MatrixElements<S> &A_d, const DiagInfo<S> &diag,
                                                           const std::optional<double> given_U = std::nullopt,
                                                           const double tolerance = seed_tolerance) {
  if (given_U && !std::isfinite(*given_U)) throw std::invalid_argument("mpnrg: U is not finite.");
  check_complete_seed(diag, algebra_qsz());
  auto components = split_by_transfer(A_d, Parity::odd);
  const Transfer create_up{1, 1}, create_down{1, -1};
  if (components.size() != 2 || !components.contains(create_up) || !components.contains(create_down))
    throw std::invalid_argument("mpnrg: A_d must have the two components d^dag_up and d^dag_down, with transfers (1,1) and (1,-1).");
  for (const auto &component : components | ranges::views::values) check_basis(component, shell_dims(diag), &SectorDims::all);

  AndersonOperators<S> result;
  auto &ops = result.operators;
  for (const auto spin : both_spins) {
    auto &creation = components.at(spin == Spin::up ? create_up : create_down);
    ops[d_id({spin, false})] = adjoint(creation);
    ops[d_id({spin, true})] = std::move(creation);
  }
  result.car_residual = car_residual(diag, [&result](const Leg &leg) -> const auto & { return result.d(leg); });
  check_residuals(result, diag, tolerance);

  const Leg up{Spin::up, false}, down{Spin::down, false};
  const auto U = given_U ? *given_U : interaction_from_seed(diag, graded_commutator(commutator_with_energy(result.d(up), diag), result.d(down)),
                                                            product(result.d(down), result.d(up)), tolerance);
  result.U = U;
  for (const auto spin : both_spins) ops[n_id(spin)] = product(result.d({spin, true}), result.d({spin, false}));
  for (const auto spin : both_spins) {
    auto q = S(U) * product(result.n(spin == Spin::up ? Spin::down : Spin::up), result.d({spin, false}));
    ops[q_id({spin, true})] = adjoint(q);
    ops[q_id({spin, false})] = std::move(q);
  }
  for (const auto &a : all_legs)
    for (const auto &b : all_legs) {
      auto contact = graded_commutator(result.q(a), result.d(b));
      // Contacts that vanish identically have no blocks, instead of rounding errors that would be propagated.
      if (max_abs(contact) <= tolerance * std::abs(U)) contact = TransferOperator<S>(contact.transfer(), contact.parity());
      ops[contact_id(a, b)] = std::move(contact);
    }

  for (const auto spin : both_spins)
    for (const auto &id : {d_id({spin, false}), q_id({spin, false}), n_id(spin)}) result.canonical[id] = ops.at(id);
  result.canonical[pair_id] = product(result.d(down), result.d(up));
  result.canonical[flip_id] = product(result.d({Spin::down, true}), result.d(up));

  result.interaction_residual = check_interaction(diag, result.d(up), result.d(down), result.contact(up, down));
  check_residuals(result, diag, tolerance);
  for (const auto &[id, form] : canonical_forms(U)) result.forms[id] = {form};
  return result;
}

// QS. The creation operators (d^dag_up, d^dag_down) are the components (1/2, -1/2) of the tensor in 'data', and with the definitions of
// algebra.hpp the canonical operators are
//   d = adj d^dag:  d_1/2 = d_down,  d_-1/2 = -d_up;     q = [d, H_int], with the same signs;
//   n = n_up + n_down = -sqrt(2) (d^dag x d)^0;          pair = d_down d_up = -(d x d)^0 / sqrt(2);
//   spin = (d^dag x d)^1:  spin_1 = d^dag_up d_down,  spin_0 = (n_down - n_up)/sqrt(2),  spin_-1 = -d^dag_down d_up;  adj spin = -spin.
[[nodiscard]] inline std::map<OperatorId, Transfer> tensor_transfers() {
  return {{d_tensor_id, {-1, 1}}, {q_tensor_id, {-1, 1}}, {n_tensor_id, {0, 0}}, {spin_tensor_id, {0, 2}}, {pair_id, {-2, 0}}};
}

// All names of adjoint_names() as components of these tensors
[[nodiscard]] inline CanonicalForms tensor_forms(const double U) {
  const auto r = std::sqrt(0.5);
  const CanonicalForms components{{d_id({Spin::up, false}), {{d_tensor_id, false, -1, -1}}},
                                  {d_id({Spin::down, false}), {{d_tensor_id, false, 1, 1}}},
                                  {q_id({Spin::up, false}), {{q_tensor_id, false, -1, -1}}},
                                  {q_id({Spin::down, false}), {{q_tensor_id, false, 1, 1}}},
                                  {n_id(Spin::up), {{n_tensor_id, false, 0.5, 0}, {spin_tensor_id, false, -r, 0}}},
                                  {n_id(Spin::down), {{n_tensor_id, false, 0.5, 0}, {spin_tensor_id, false, r, 0}}},
                                  {pair_id, {{pair_id, false, 1, 0}}},
                                  {flip_id, {{spin_tensor_id, false, -1, -2}}}};
  const auto transfers = tensor_transfers();
  CanonicalForms forms;
  for (const auto &[name, form] : canonical_forms(U)) {
    auto &list = forms[name];
    for (auto f : components.at(form.id)) {
      f.coefficient *= form.coefficient;
      if (form.adjoint) {
        const auto [m, factor] = algebra_qs().adjoint_component(transfers.at(f.id), f.component);
        f.component = m;
        f.coefficient *= factor;
        if (f.id == spin_tensor_id)
          f.coefficient = -f.coefficient;
        else
          f.adjoint = true;
      }
      list.push_back(f);
    }
  }
  return forms;
}

// The same as make_anderson_operators() for QS. A_d contains the reduced matrix elements of the solver.
template<scalar S>
[[nodiscard]] AndersonOperators<S> make_anderson_tensors(const MatrixElements<S> &A_d, const DiagInfo<S> &diag,
                                                         const std::optional<double> given_U = std::nullopt, const double tolerance = seed_tolerance) {
  if (given_U && !std::isfinite(*given_U)) throw std::invalid_argument("mpnrg: U is not finite.");
  const auto &algebra = algebra_qs();
  check_complete_seed(diag, algebra);
  const TransferOperator<S> ddag({1, 1}, Parity::odd, A_d, algebra);
  check_basis(ddag, shell_dims(diag), &SectorDims::all);
  const auto d = adjoint(ddag);
  const Transfer scalar{0, 0}, vector{0, 2}, pair_scalar{-2, 0}, pair_vector{-2, 2};
  const S root2(std::sqrt(2.0));

  // {d^dag, d}^0 = -sqrt(2); {d^dag, d}^1 and {d, d}^1 vanish. {d, d}^0 vanishes identically.
  AndersonOperators<S> result;
  result.car_residual = std::max({max_abs(graded_commutator(ddag, d, scalar) + root2 * identity(diag, algebra)), max_abs(graded_commutator(ddag, d, vector)),
                                  max_abs(graded_commutator(d, d, pair_vector))});
  check_residuals(result, diag, tolerance);

  auto &ops = result.canonical;
  const auto n = -root2 * product(ddag, d, scalar);
  ops[pair_id] = S(-std::sqrt(0.5)) * product(d, d, pair_scalar);
  // {[d, H], d}^0 = ({q_up, d_down} - {q_down, d_up})/sqrt(2) = sqrt(2) U pair, and {[d, H], d}^1 = 0
  const auto with_energy = commutator_with_energy(d, diag);
  const auto anticommutator = graded_commutator(with_energy, d, pair_scalar), unit = root2 * ops.at(pair_id);
  const auto U = given_U ? *given_U : interaction_from_seed(diag, anticommutator, unit, tolerance);
  result.U = U;
  result.interaction_residual = std::max(max_abs(anticommutator - S(U) * unit), max_abs(graded_commutator(with_energy, d, pair_vector)));
  check_residuals(result, diag, tolerance);

  ops[q_tensor_id] = graded_commutator(d, S(U / 2) * (product(n, n) - n)); // H_int = U (n^2 - n)/2
  ops[spin_tensor_id] = product(ddag, d, vector);
  ops[n_tensor_id] = n;
  ops[d_tensor_id] = d;
  result.forms = tensor_forms(U);
  return result;
}

template<scalar S>
[[nodiscard]] AndersonOperators<S> make_anderson_operators(const Operators<S> &seed, const DiagInfo<S> &diag,
                                                           const std::optional<double> U = std::nullopt, const double tolerance = seed_tolerance,
                                                           const Algebra &algebra = algebra_qsz()) {
  const auto it = seed.opd.find("A_d");
  if (it == seed.opd.end()) throw std::invalid_argument("mpnrg: the doublet A_d is missing in data. Add A_d to ops and generate data again.");
  return &algebra == &algebra_qs() ? make_anderson_tensors(it->second, diag, U, tolerance) : make_anderson_operators(it->second, diag, U, tolerance);
}

} // namespace NRG::mpnrg

#endif
