// correlators.hpp - which correlators, and thus which partial spectral functions, an evaluation needs
//
// This file is the only place that knows the PSFs of an evaluation. Legs, channels and spin configurations follow Lihm et al.,
// arXiv:2310.12098: the vertex belongs to G[d_1, d^dag_2, d_3, d^dag_4], each number standing for a spin.

#ifndef _nrg_mpvertex_correlators_hpp_
#define _nrg_mpvertex_correlators_hpp_

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include <mpnrg/operator_names.hpp>

namespace NRG::Mpvertex {

using mpnrg::Leg;
using mpnrg::Spin;
using mpnrg::both_spins;
using mpnrg::contact_id;
using mpnrg::d_id;
using mpnrg::q_id;

// The interaction that defines the operators q, as written by the solver to PSF files. The contacts, the bare vertex and the
// Hartree term below are those of this interaction.
inline constexpr const char *supported_interaction = "H_int = U n_up n_down";

struct Operator {
  std::string name;
  bool odd; // changes the fermion parity
};

using OperatorNames = std::vector<std::string>; // operators of one PSF in the order of the trace
using Correlator    = std::vector<Operator>;    // operators of the time-ordered correlator G[O_1, ..., O_l]

// One term of the time-ordered product: the PSF S[O_p1, ..., O_pl] and the sign of the permutation of the odd operators.
struct Ordering {
  OperatorNames operators;
  int sign;
  std::vector<std::size_t> positions; // p1, ..., pl, counted from 0
};

// All l! orderings, starting with that of the correlator.
[[nodiscard]] inline std::vector<Ordering> orderings(const Correlator &correlator) {
  std::vector<std::size_t> permutation(correlator.size());
  std::iota(permutation.begin(), permutation.end(), std::size_t{0});
  std::vector<Ordering> result;
  do {
    Ordering ordering{{}, 1, permutation};
    for (std::size_t i = 0; i < permutation.size(); i++) {
      const auto &op = correlator[permutation[i]];
      ordering.operators.push_back(op.name);
      for (std::size_t j = 0; j < i; j++)
        if (permutation[j] > permutation[i] && op.odd && correlator[permutation[j]].odd) ordering.sign = -ordering.sign;
    }
    result.push_back(std::move(ordering));
  } while (std::next_permutation(permutation.begin(), permutation.end()));
  return result;
}

// Parities of the first 1, ..., l-1 operators of an ordering of a correlator: true if they change the fermion parity.
[[nodiscard]] inline std::vector<bool> partial_parities(const Correlator &correlator, const std::vector<std::size_t> &positions) {
  std::vector<bool> odd;
  bool sum = false;
  for (std::size_t i = 0; i + 1 < positions.size(); i++) {
    sum = sum != correlator[positions[i]].odd;
    odd.push_back(sum);
  }
  return odd;
}

[[nodiscard]] inline std::string spin_name(const Spin spin) { return spin == Spin::up ? "up" : "down"; }

// Two-point correlators of the self-energy for one spin, Eqs. (98): G[d,d^dag], F_L = G[q,d^dag], F_R = G[d,q^dag], I = G[q,q^dag].
struct SelfEnergyCorrelators {
  Correlator G, F_L, F_R, I;
  std::string hartree; // the operator with the expectation value H
};

[[nodiscard]] inline SelfEnergyCorrelators self_energy_correlators(const Spin spin) {
  const Leg d{spin, false}, ddag{spin, true};
  const Operator op_d{d_id(d), true}, op_ddag{d_id(ddag), true}, op_q{q_id(d), true}, op_qdag{q_id(ddag), true};
  return {{op_d, op_ddag}, {op_q, op_ddag}, {op_d, op_qdag}, {op_q, op_qdag}, contact_id(d, ddag)};
}

// Spins of the legs 1, 2, 3, 4 of the vertex.
using SpinConfiguration = std::array<Spin, 4>;

// The configurations that conserve S_z. The vertex vanishes for all others.
inline constexpr std::array<SpinConfiguration, 6> spin_configurations{{
  {Spin::up, Spin::up, Spin::up, Spin::up},
  {Spin::down, Spin::down, Spin::down, Spin::down},
  {Spin::up, Spin::up, Spin::down, Spin::down},
  {Spin::down, Spin::down, Spin::up, Spin::up},
  {Spin::up, Spin::down, Spin::down, Spin::up},
  {Spin::down, Spin::up, Spin::up, Spin::down},
}};

// For example "up,up,down,down".
[[nodiscard]] inline std::string configuration_name(const SpinConfiguration &spins) {
  return fmt::format("{},{},{},{}", spin_name(spins[0]), spin_name(spins[1]), spin_name(spins[2]), spin_name(spins[3]));
}

// Short name for the command line, e.g. "uudd".
[[nodiscard]] inline std::string short_name(const SpinConfiguration &spins) {
  std::string name;
  for (const auto spin : spins) name += spin == Spin::up ? 'u' : 'd';
  return name;
}

// Selected spin components of the vertex, as positions in spin_configurations in increasing order.
using Components = std::vector<std::size_t>;
inline const Components all_components{0, 1, 2, 3, 4, 5};

// Bare vertex without the factor 1/2 of the Keldysh components, Eqs. (93) and (101).
[[nodiscard]] inline double bare_vertex(const SpinConfiguration &s, const double U) {
  if (s[0] == s[1] && s[2] == s[3] && s[0] != s[2]) return U;
  if (s[0] == s[3] && s[1] == s[2] && s[0] != s[1]) return -U;
  return 0.0;
}

// Channels with the names of Eq. (138).
enum class Channel { t, p, a };
inline constexpr std::array<Channel, 3> all_channels{Channel::t, Channel::p, Channel::a};
[[nodiscard]] inline std::string channel_name(const Channel channel) { return channel == Channel::t ? "t" : channel == Channel::p ? "p" : "a"; }

// The class K_1^r of the asymptotic vertex: a sign times G[{q_i, d_j}, {q_k, d_l}] with the pairs (12)(34), (13)(24) and (14)(23)
// in the channels t, p and a. The signs are those of Eq. (131) with zeta = -1.
struct K1Correlator {
  std::array<std::array<std::size_t, 2>, 2> pairs; // positions of the legs, from 0
  double sign;
};

[[nodiscard]] constexpr K1Correlator k1_correlator(const Channel channel) {
  switch (channel) {
    case Channel::t: return {{{{0, 1}, {2, 3}}}, 1.0};
    case Channel::p: return {{{{0, 2}, {1, 3}}}, 1.0};
    default: return {{{{0, 3}, {1, 2}}}, -1.0};
  }
}

[[nodiscard]] inline Leg vertex_leg(const SpinConfiguration &spins, const std::size_t position) { return {spins.at(position), position % 2 == 1}; }

// {q_s, d_s} and its adjoint are zero.
[[nodiscard]] inline bool contact_vanishes(const Leg &a, const Leg &b) { return a.spin == b.spin && a.dagger == b.dagger; }

// The two contact operators of a channel; empty if the correlator vanishes identically.
[[nodiscard]] inline Correlator k1_operators(const Channel channel, const SpinConfiguration &spins) {
  const auto pairs = k1_correlator(channel).pairs;
  Correlator result;
  int charge = 0, spin = 0; // conserved by the thermal average
  for (const auto &pair : pairs) {
    const auto a = vertex_leg(spins, pair[0]), b = vertex_leg(spins, pair[1]);
    if (contact_vanishes(a, b)) return {};
    for (const auto &leg : {a, b}) {
      charge += leg.dagger ? 1 : -1;
      spin += (leg.dagger ? 1 : -1) * (leg.spin == Spin::up ? 1 : -1);
    }
    result.push_back({contact_id(a, b), false});
  }
  if (charge != 0 || spin != 0) return {};
  return result;
}

// Only operators that conserve charge and spin have an expectation value, here {q_s, d^dag_s} and its adjoint.
[[nodiscard]] inline bool has_expectation_value(const std::string &name) {
  for (const auto spin : both_spins)
    for (const bool dagger : {false, true})
      if (name == contact_id({spin, dagger}, {spin, !dagger})) return true;
  return false;
}

// The class K_2^r(nu_r, omega_r) or, if 'primed', K_2'^r(nu'_r, omega_r): a sign times the connected correlator of the contact of two legs
// with the other two legs, each amputated according to Eq. (118). Leg 1 has the frequency nu_r in all channels, so K_2 contains the
// contact without leg 1. The signs are those of Eqs. (131) and (139) with zeta = -1.
struct K2Correlator {
  std::array<std::size_t, 2> contact, legs; // positions of the legs, from 0
  double sign;
};

[[nodiscard]] constexpr K2Correlator k2_correlator(const Channel channel, const bool primed) {
  const auto pairs = k1_correlator(channel).pairs;
  return {pairs[primed ? 0 : 1], pairs[primed ? 1 : 0], channel == Channel::t || primed ? 1.0 : -1.0};
}

// The operator of an external leg: d or, if 'composite', q.
[[nodiscard]] inline Operator leg_operator(const Leg &leg, const bool composite) { return {composite ? q_id(leg) : d_id(leg), true}; }

// Contact and legs of K_2. Bit i of 'composite' replaces d of the i-th leg by q. Empty if the contact is zero. All other correlators conserve
// charge and spin, because the configurations do.
[[nodiscard]] inline Correlator k2_operators(const K2Correlator &k2, const SpinConfiguration &spins, const unsigned composite) {
  const auto a = vertex_leg(spins, k2.contact[0]), b = vertex_leg(spins, k2.contact[1]);
  if (contact_vanishes(a, b)) return {};
  Correlator result{{contact_id(a, b), false}};
  for (unsigned i = 0; i < 2; i++) result.push_back(leg_operator(vertex_leg(spins, k2.legs[i]), ((composite >> i) & 1) != 0));
  return result;
}

// The four legs of the core, Eq. (132), with the bits of 'composite' as above.
[[nodiscard]] inline Correlator core_operators(const SpinConfiguration &spins, const unsigned composite) {
  Correlator result;
  for (unsigned i = 0; i < 4; i++) result.push_back(leg_operator(vertex_leg(spins, i), ((composite >> i) & 1) != 0));
  return result;
}

// Largest number of operators in the PSFs of an evaluation: 2 for K_1, 3 also for K_2 and K_2', 4 for the complete vertex.
inline constexpr int smallest_rank = 2, largest_rank = 4;

// All PSFs with at most 'rank' operators that the evaluation needs for the given spin components of the vertex, without repetitions, in the
// order of the number of operators. PSFs are not omitted if they follow from others by the adjoint or by a cyclic permutation, because the
// solver fulfils these relations only approximately, or if they are multiples of each other, because the solver recognizes that.
[[nodiscard]] inline std::vector<OperatorNames> required_psfs(const int rank = smallest_rank, const Components &components = all_components) {
  if (rank < smallest_rank || rank > largest_rank)
    throw std::invalid_argument(fmt::format("The largest number of operators in a PSF is {} to {}, not {}.", smallest_rank, largest_rank, rank));
  std::vector<OperatorNames> result;
  std::set<OperatorNames> known;
  const auto add = [&result, &known](const OperatorNames &names) {
    if (known.insert(names).second) result.push_back(names);
  };
  std::vector<Correlator> correlators;
  for (const auto spin : both_spins) {
    const auto c = self_energy_correlators(spin);
    add({c.hartree});
    for (const auto &correlator : {c.G, c.F_L, c.F_R, c.I}) correlators.push_back(correlator);
  }
  for (const auto channel : all_channels)
    for (const auto c : components)
      if (const auto correlator = k1_operators(channel, spin_configurations.at(c)); !correlator.empty()) correlators.push_back(correlator);
  for (const auto &correlator : correlators)
    for (const auto &op : correlator)
      if (has_expectation_value(op.name)) add({op.name});
  if (rank >= 3)
    for (const auto c : components)
      for (const auto channel : all_channels)
        for (const bool primed : {false, true})
          for (unsigned composite = 0; composite < 4; composite++)
            if (const auto correlator = k2_operators(k2_correlator(channel, primed), spin_configurations.at(c), composite); !correlator.empty())
              correlators.push_back(correlator);
  if (rank >= 4)
    for (const auto c : components)
      for (unsigned composite = 0; composite < 16; composite++) correlators.push_back(core_operators(spin_configurations.at(c), composite));
  for (const auto &correlator : correlators)
    for (const auto &ordering : orderings(correlator)) add(ordering.operators);
  return result;
}

// One PSF per line, operators in the order of the trace.
inline void write_request(const std::string &path, const int rank = smallest_rank, const Components &components = all_components) {
  const auto psfs = required_psfs(rank, components);
  std::vector<std::string> spins;
  for (const auto c : components) spins.push_back(short_name(spin_configurations.at(c)));
  std::ofstream file(path);
  file << "# PSFs for nrg-mpvertex, at most " << rank << " operators, " << supported_interaction << ", spin components "
       << fmt::format("{}", fmt::join(spins, ",")) << "\n"
       << "# One PSF per line, operators in the order of the trace. A single operator requests its expectation value.\n";
  for (const auto &names : psfs) file << fmt::format("{}\n", fmt::join(names, " "));
  file.close();
  if (!file) throw std::runtime_error("Cannot write " + path);
}

} // namespace NRG::Mpvertex

#endif
