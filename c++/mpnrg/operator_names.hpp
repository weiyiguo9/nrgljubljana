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

} // namespace NRG::mpnrg

#endif
