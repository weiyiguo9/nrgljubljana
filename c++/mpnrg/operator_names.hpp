// Names of the impurity operators of the multipoint NRG (mpnrg) engine, as used in requests and in PSF files.
//
// d_up, d_down, ddag_up, ddag_down    annihilation and creation operators of the impurity level
// q_up, ..., qdag_down                q_s = [d_s, H_int] and its adjoint, see registry.hpp
// n_up, n_down                        occupancies
// contact:q_up,ddag_up, ...           {q_a, d_b} for the legs a and b, here {q_up, d^dag_up}

#ifndef _mpnrg_operator_names_hpp_
#define _mpnrg_operator_names_hpp_

#include <array>
#include <map>
#include <string>
#include <vector>

#include "../abelian_shell.hpp"

namespace NRG::mpnrg {

using OperatorId = std::string; // a label only, never interpreted

using AbelianShell::both_spins;
using AbelianShell::Spin;

// External leg: d_s or d^dag_s, and correspondingly q_s or q^dag_s.
struct Leg {
  Spin spin;
  bool dagger;
};

inline constexpr std::array<Leg, 4> all_legs{Leg{Spin::up, false}, Leg{Spin::down, false}, Leg{Spin::up, true}, Leg{Spin::down, true}};

[[nodiscard]] inline std::string leg_suffix(const Leg &leg) {
  return std::string(leg.dagger ? "dag" : "") + (leg.spin == Spin::up ? "_up" : "_down");
}
[[nodiscard]] inline OperatorId d_id(const Leg &leg) { return "d" + leg_suffix(leg); }
[[nodiscard]] inline OperatorId q_id(const Leg &leg) { return "q" + leg_suffix(leg); }
[[nodiscard]] inline OperatorId n_id(const Spin spin) { return spin == Spin::up ? "n_up" : "n_down"; }
[[nodiscard]] inline OperatorId contact_id(const Leg &a, const Leg &b) { return "contact:" + q_id(a) + "," + d_id(b); } // {q_a, d_b}


[[nodiscard]] inline Leg conjugate(const Leg &leg) { return {leg.spin, !leg.dagger}; }

// Names of all operators, each with the name of its adjoint.
[[nodiscard]] inline std::map<OperatorId, OperatorId> adjoint_names() {
  std::map<OperatorId, OperatorId> names;
  for (const auto &a : all_legs) {
    names[d_id(a)] = d_id(conjugate(a));
    names[q_id(a)] = q_id(conjugate(a));
    for (const auto &b : all_legs) names[contact_id(a, b)] = contact_id(conjugate(a), conjugate(b));
  }
  for (const auto spin : both_spins) names[n_id(spin)] = n_id(spin);
  return names;
}

// All operators are multiples of eight canonical ones or of their adjoints: d_s, q_s, n_s and
inline const OperatorId pair_id = "pair"; // d_down d_up
inline const OperatorId flip_id = "flip"; // d^dag_down d_up
// These two names are internal; they are not accepted in a request.
// In QS the canonical operators are tensors: d and q with the rank 1/2, the spin with the rank 1, see make_anderson_tensors(), and the
// scalars n = n_up + n_down and pair.
inline const OperatorId d_tensor_id = "d", q_tensor_id = "q", n_tensor_id = "n", spin_tensor_id = "spin";
// A canonical operator without its average, O - <O>: see centred_operators(). This name is internal as well.
[[nodiscard]] inline OperatorId centred_id(const OperatorId &canonical) { return canonical + "-average"; }
[[nodiscard]] inline bool is_hermitian(const OperatorId &canonical) {
  return canonical == n_id(Spin::up) || canonical == n_id(Spin::down) || canonical == n_tensor_id;
}

// O = coefficient C or O = coefficient C^dag, where C is the canonical operator 'id'. The coefficients are real. In QS, C and C^dag are
// tensors, and O is this multiple of their component m (twice the value).
struct CanonicalForm {
  OperatorId id;
  bool adjoint = false;
  double coefficient = 1;
  int component = 0;
};
using CanonicalForms = std::map<OperatorId, std::vector<CanonicalForm>>; // each operator is a sum of canonical forms

// The canonical forms of all names of adjoint_names(). From q_s = U n_s' d_s, with s' opposite to s, follows
//   {q_s, d^dag_s} = U n_s',  {q_s, d_s'} = +-U d_down d_up and {q_s, d^dag_s'} = -U d^dag_s' d_s,  {q_s, d_s} = 0,
// with the upper sign for s = up, and {q^dag_a, d^dag_b} = {q_a, d_b}^dag.
[[nodiscard]] inline std::map<OperatorId, CanonicalForm> canonical_forms(const double U) {
  std::map<OperatorId, CanonicalForm> forms;
  for (const auto spin : both_spins) {
    const bool up = spin == Spin::up;
    const auto other = up ? Spin::down : Spin::up;
    const Leg d{spin, false};
    forms[n_id(spin)] = {n_id(spin), false, 1.0};
    for (const bool dagger : {false, true}) {
      const auto a = dagger ? conjugate(d) : d;
      forms[d_id(a)] = {d_id(d), dagger, 1.0};
      forms[q_id(a)] = {q_id(d), dagger, 1.0};
      forms[contact_id(a, a)] = {n_id(other), false, 0.0};
      forms[contact_id(a, conjugate(a))] = {n_id(other), false, U};
      forms[contact_id(a, {other, dagger})] = {pair_id, dagger, up ? U : -U};
      forms[contact_id(a, {other, !dagger})] = {flip_id, up == dagger, -U}; // d^dag_up d_down = flip^dag
    }
  }
  return forms;
}

} // namespace NRG::mpnrg

#endif
