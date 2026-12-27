// Four-point vertex and related functions of a small Anderson model from their definitions: time-ordered correlators of the exact eigenstates,
// connected part, division by the Green functions. It shares no code with nrg-mpvertex.
//
// The correlator (-1)^(l-1) <T O_1(tau_1) ... O_l(0)> is integrated over the imaginary times. For each order of the times, the integral
// over the time that the system spends in each of the l states is beta^(l-1) times the divided difference of the exponential function
// with the nodes y_j = -beta E_j + i beta (sum of the frequencies before the state j). It is regular for equal nodes, so vanishing
// frequencies and degenerate states need no special treatment. Detailed balance is not used.

#ifndef _test_exact_vertex_hpp_
#define _test_exact_vertex_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

#include "small_siam.hpp"

namespace SmallSiam {

  // Divided difference of exp for up to four nodes.
  inline Complex divided_difference(const std::vector<Complex> &y) {
    const auto n    = y.size();
    double smallest = 1e300, largest = 0.0;
    for (std::size_t i = 0; i < n; i++)
      for (std::size_t j = 0; j < i; j++) {
        smallest = std::min(smallest, std::abs(y[i] - y[j]));
        largest  = std::max(largest, std::abs(y[i] - y[j]));
      }
    if (smallest > 0.5) {
      Complex sum = 0.0;
      for (std::size_t i = 0; i < n; i++) {
        Complex term = std::exp(y[i]);
        for (std::size_t j = 0; j < n; j++)
          if (j != i) term /= y[i] - y[j];
        sum += term;
      }
      return sum;
    }
    // The corner element of exp(A) for the bidiagonal matrix A with the nodes on the diagonal and 1 above it. The first node is subtracted.
    using Small             = Eigen::Matrix<Complex, Eigen::Dynamic, Eigen::Dynamic, 0, 4, 4>;
    const auto size         = static_cast<Eigen::Index>(n);
    const auto largest_node = *std::max_element(y.begin(), y.end(), [](const Complex a, const Complex b) { return a.real() < b.real(); });
    int squarings           = 0;
    while (std::ldexp(largest + 1.0, -squarings) > 0.25) squarings++;
    Small A = Small::Zero(size, size);
    for (Eigen::Index i = 0; i < size; i++) {
      A(i, i) = std::ldexp(1.0, -squarings) * (y[static_cast<std::size_t>(i)] - largest_node);
      if (i + 1 < size) A(i, i + 1) = std::ldexp(1.0, -squarings);
    }
    Small result = Small::Identity(size, size), power = result;
    for (int k = 1; k < 16; k++) {
      power = Small(power * A) / static_cast<double>(k);
      result += power;
    }
    for (int k = 0; k < squarings; k++) result = Small(result * result);
    return std::exp(largest_node) * result(0, size - 1);
  }

  struct ExactOperator {
    std::string name;
    bool odd;
    int frequency; // in units of pi T
  };

  class ExactFunctions {
    public:
    ExactFunctions(const Solution &solution, const double T) : solution_(solution), beta_(1.0 / T) {}

    // Total correlator, including the disconnected part. The frequencies must add up to zero.
    [[nodiscard]] Complex total(const std::vector<ExactOperator> &ops) const {
      const auto l = ops.size();
      std::vector<const Matrix *> matrices;
      for (const auto &op : ops) matrices.push_back(&solution_.op(op.name));
      const auto &E      = solution_.energies();
      const double scale = solution_.rho()(0) * std::pow(-beta_, static_cast<double>(l - 1)); // exp(-beta E_0)/Z with E_0 as the origin
      std::vector<std::size_t> p(l);
      std::iota(p.begin(), p.end(), std::size_t{0});
      Complex sum = 0.0;
      do { // the last operator has the smallest time
        double sign = 1.0;
        for (std::size_t i = 0; i < l; i++)
          for (std::size_t j = 0; j < i; j++)
            if (p[j] > p[i] && ops[p[i]].odd && ops[p[j]].odd) sign = -sign;
        std::vector<Complex> nodes(l);
        const auto extend = [&](const auto &self, const std::size_t position, const Eigen::Index first, const Eigen::Index state, const int frequency,
                                const Complex product) -> void {
          nodes[position]      = {-beta_ * (E(state) - E(0)), std::numbers::pi * frequency};
          const Matrix &matrix = *matrices[p[position]];
          if (position + 1 == l) {
            const Complex element = matrix(state, first);
            if (std::abs(element) > 1e-15) sum += sign * product * element * divided_difference(nodes);
            return;
          }
          for (Eigen::Index next = 0; next < E.size(); next++)
            if (std::abs(matrix(state, next)) > 1e-15)
              self(self, position + 1, first, next, frequency + ops[p[position]].frequency, product * matrix(state, next));
        };
        for (Eigen::Index first = 0; first < E.size(); first++) extend(extend, 0, first, first, 0, 1.0);
      } while (std::next_permutation(p.begin(), p.end() - 1));
      return scale * sum;
    }

    // G[a_s, b^dag_s](i omega) with a and b = 'd' or 'q'
    [[nodiscard]] Complex pair(const char a, const char b, const Spin spin, const int n) const {
      const std::string suffix = spin == Spin::up ? "_up" : "_down";
      return total({{a + suffix, true, n}, {b + ("dag" + suffix), true, -n}});
    }

    [[nodiscard]] Complex expectation_value(const std::string &name) const { return solution_.expectation_value(name); }

    // Connected G[x_1, x^dag_2, x_3, x^dag_4] with x = 'd' or 'q' for each leg. The disconnected parts are the products of <T x x^dag>.
    [[nodiscard]] Complex connected(const std::array<Spin, 4> &spins, const std::array<int, 4> &n, const std::array<char, 4> &x) const {
      std::vector<ExactOperator> ops;
      for (std::size_t i = 0; i < 4; i++)
        ops.push_back({x[i] + std::string(i % 2 == 0 ? "" : "dag") + (spins[i] == Spin::up ? "_up" : "_down"), true, n[i]});
      Complex value = total(ops);
      if (n[0] + n[1] == 0 && spins[0] == spins[1]) value += beta_ * pair(x[0], x[1], spins[0], n[0]) * pair(x[2], x[3], spins[2], n[2]);
      if (n[0] + n[3] == 0 && spins[0] == spins[3]) value -= beta_ * pair(x[0], x[3], spins[0], n[0]) * pair(x[2], x[1], spins[2], n[2]);
      return value;
    }

    // Eq. (95) of arXiv:2310.12098
    [[nodiscard]] Complex vertex(const std::array<Spin, 4> &spins, const std::array<int, 4> &n) const {
      Complex value = connected(spins, n, {'d', 'd', 'd', 'd'});
      for (std::size_t i = 0; i < 4; i++) value /= pair('d', 'd', spins[i], i % 2 == 0 ? n[i] : -n[i]);
      return value;
    }

    private:
    const Solution &solution_;
    double beta_;
  };

} // namespace SmallSiam

#endif
