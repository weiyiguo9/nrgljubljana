// estimators.hpp - self-energy estimators and the two-point part of the four-point vertex
//
// Equation numbers refer to Lihm et al., arXiv:2310.12098. All formulas are written in the Keldysh form; in the Matsubara formalism
// the blocks are 1x1 and X = P = 1.

#ifndef _nrg_mpvertex_estimators_hpp_
#define _nrg_mpvertex_estimators_hpp_

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#include "correlators.hpp"
#include "two_point.hpp"

namespace NRG::Mpvertex {

// Unit matrix in the Matsubara formalism, Pauli matrix X of Eq. (71) in the Keldysh formalism.
[[nodiscard]] inline Block contour_metric(const ::Eigen::Index size) {
  Block X(size, size);
  if (size == 1)
    X << 1.0;
  else
    X << 0.0, 1.0, 1.0, 0.0;
  return X;
}

// The component with the information of the Matsubara function, G^R = G^21.
[[nodiscard]] inline Complex retarded_part(const Block &correlator) { return correlator(correlator.rows() - 1, 0); }

struct SelfEnergy {
  Block symmetric, left, right; // Sigma_S, Sigma_L, Sigma_R; in the Keldysh formalism Sigma^12 = Sigma^R, Sigma^21 = Sigma^A, Sigma^11 = Sigma^K
  double condition = 1.0;       // cancellation in the retarded part of Sigma_S: (|H| + |I| + |F_L F_R/G|)/|Sigma_S|
};

// Eqs. (105) and (108):
//   Sigma_L = X F_L G^-1,  Sigma_R = G^-1 F_R X,  Sigma_S = X I X + H X - X F_L G^-1 F_R X.
// No regularization: at a zero of G the result is large or not finite, and the condition numbers of G and Sigma_S show it.
[[nodiscard]] inline SelfEnergy estimate_self_energy(const Block &G, const Block &F_L, const Block &F_R, const Block &I, const Complex H) {
  const Block X = contour_metric(G.rows());
  Block inverse(G.rows(), G.cols());
  if (G.rows() == 1)
    inverse(0, 0) = 1.0 / G(0, 0);
  else // G^11 = 0
    inverse << -G(1, 1) / (G(0, 1) * G(1, 0)), 1.0 / G(1, 0), 1.0 / G(0, 1), 0.0;
  SelfEnergy result;
  result.left        = X * F_L * inverse;
  result.right       = inverse * F_R * X;
  const Block direct = X * I * X + H * X, reducible = result.left * F_R * X;
  result.symmetric   = direct - reducible;
  const auto product = retarded_part(F_L) * retarded_part(F_R) / retarded_part(G);
  result.condition =
    amplification(std::abs(H) + std::abs(retarded_part(I)) + std::abs(product), std::abs(H + retarded_part(I) - product));
  return result;
}

// Frequencies of the legs, sum = 0. The vertex is evaluated on a lattice, so that the bosonic frequencies are exact integers:
// multiples of pi T in the Matsubara formalism and of the mesh spacing in the Keldysh formalism.
using LegFrequencies = std::array<int, 4>;

// Eq. (138): the frequencies of the legs from nu_r, nu'_r and the transfer omega_r of the channel r.
[[nodiscard]] constexpr LegFrequencies leg_frequencies(const Channel channel, const int nu, const int nu_prime, const int omega) {
  switch (channel) {
    case Channel::t: return {nu, -nu - omega, nu_prime + omega, -nu_prime};
    case Channel::p: return {nu, -nu_prime, -nu - omega, nu_prime + omega};
    default: return {nu, -nu_prime, nu_prime + omega, -nu - omega};
  }
}

// Transfer omega_r of any channel: the first pair of legs of the channel has the total frequency -omega_r.
[[nodiscard]] constexpr int transfer_frequency(const Channel channel, const LegFrequencies &legs) {
  const auto pair = k1_correlator(channel).pairs[0];
  return -(legs[pair[0]] + legs[pair[1]]);
}

// nu'_r of any channel: the legs with the frequency -nu'_r are 4, 2 and 2 in the channels t, p and a.
[[nodiscard]] constexpr int nu_prime_frequency(const Channel channel, const LegFrequencies &legs) { return -legs[channel == Channel::t ? 3 : 1]; }

// Keldysh indices of the legs, from 0 (k = 1) to 1 (k = 2), or all 0 in the Matsubara formalism.
using LegIndices = std::array<int, 4>;

// Contribution of one channel to the vertex, Eqs. (72), (100) and (131). 'k1' is the 2x2 matrix sign * G[{q_i,d_j},{q_k,d_l}](-omega_r)
// in the Keldysh indices of the two contacts. The tensor P is 1/sqrt(2) if k_i + k_j + k_ij is odd and 0 otherwise.
[[nodiscard]] inline Complex k1_component(const Block &k1, const Channel channel, const LegIndices &k) {
  if (k1.rows() == 1) return k1(0, 0);
  const auto pairs = k1_correlator(channel).pairs;
  const auto contact_index = [&k](const std::array<std::size_t, 2> &pair) { return (k[pair[0]] + k[pair[1]]) % 2; }; // even sum: k_ij = 1
  return 0.5 * k1(contact_index(pairs[0]), contact_index(pairs[1]));
}

// Positions of the Keldysh components of the correlators in K_2 (contact and two legs) and in the core. The tensor P, Eq. (72), connects the
// indices of the two legs in the contact with that of the contact: it is contact_factor if their sum is odd and 0 otherwise.
inline constexpr double contact_factor = 1.0 / std::numbers::sqrt2;
[[nodiscard]] inline std::size_t k2_component(const K2Correlator &k2, const LegIndices &k) {
  const int contact = (k[k2.contact[0]] + k[k2.contact[1]]) % 2; // of the indices from 0; even: k_ij = 1
  return static_cast<std::size_t>(4 * contact + 2 * k[k2.legs[0]] + k[k2.legs[1]]);
}
[[nodiscard]] inline std::size_t core_component(const LegIndices &k) { return static_cast<std::size_t>(8 * k[0] + 4 * k[1] + 2 * k[2] + k[3]); }

// Eq. (101): nonzero for an odd sum of the Keldysh indices k = 1, 2, i.e. for an odd number of indices k = 2 (of the four).
[[nodiscard]] inline double bare_vertex_component(const SpinConfiguration &spins, const double U, const bool keldysh, const LegIndices &k) {
  if (!keldysh) return bare_vertex(spins, U);
  return (k[0] + k[1] + k[2] + k[3]) % 2 == 1 ? 0.5 * bare_vertex(spins, U) : 0.0;
}

// The Keldysh components of the vertex in the order 1111, 1112, ..., 2222, or a single one in the Matsubara formalism.
[[nodiscard]] inline std::vector<LegIndices> vertex_components(const bool keldysh) {
  if (!keldysh) return {LegIndices{0, 0, 0, 0}};
  std::vector<LegIndices> result;
  for (int n = 0; n < 16; n++) result.push_back({(n >> 3) & 1, (n >> 2) & 1, (n >> 1) & 1, n & 1});
  return result;
}

[[nodiscard]] inline std::string component_name(const LegIndices &k) {
  return fmt::format("{}{}{}{}", k[0] + 1, k[1] + 1, k[2] + 1, k[3] + 1);
}

} // namespace NRG::Mpvertex

#endif
