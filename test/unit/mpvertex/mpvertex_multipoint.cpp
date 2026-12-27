// Matsubara correlators of three and four operators from partial spectral functions, against exact diagonalization.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <string>
#include <vector>

#include "../../../tools/nrg-mpvertex/multipoint.hpp"
#include "exact_vertex.hpp"

namespace {
  using namespace NRG::Mpvertex;
  using SmallSiam::ExactFunctions;
  using SmallSiam::ExactOperator;
  using SmallSiam::Solution;

  // The sum over all orders of the operators, with the sign for the exchange of fermionic ones.
  Complex correlator(const Solution &solution, const std::vector<ExactOperator> &ops, const double T) {
    std::vector<std::size_t> p(ops.size());
    std::iota(p.begin(), p.end(), std::size_t{0});
    Complex sum = 0.0;
    do {
      double sign = 1.0;
      OperatorNames names;
      PartialSums partial{};
      int frequency = 0;
      for (std::size_t i = 0; i < p.size(); i++) {
        names.push_back(ops[p[i]].name);
        frequency += ops[p[i]].frequency;
        if (i + 1 < p.size()) partial[i] = frequency;
        for (std::size_t j = 0; j < i; j++)
          if (p[j] > p[i] && ops[p[j]].odd && ops[p[i]].odd) sign = -sign;
      }
      sum += sign * matsubara_terms(solution.psf_entry(names), {partial}, T)[0];
    } while (std::next_permutation(p.begin(), p.end()));
    return sum;
  }

  // Vanishing and finite bosonic frequencies, with and without degenerate states. The correlators contain the disconnected parts.
  TEST(MatsubaraTerms, EqualTheExactCorrelators) {
    for (const double T : {0.02, 0.3}) {
      auto degenerate = SmallSiam::generic_model(0.6, T, true, 1);
      for (auto &h : degenerate.h) {
        h(0, 0) = -0.3;
        h(1, 1) = 0.0;
      }
      for (const auto &model : {SmallSiam::generic_model(0.4, T, true, 1), degenerate}) {
        const Solution solution(model);
        const ExactFunctions exact(solution, T);
        for (const auto &n : std::vector<std::array<int, 4>>{{1, -1, 1, -1}, {1, -1, 3, -3}, {1, -3, 3, -1}, {1, -3, -1, 3}, {5, -1, -3, -1}}) {
          const std::vector<ExactOperator> ops{{"d_up", true, n[0]}, {"qdag_up", true, n[1]}, {"d_down", true, n[2]}, {"ddag_down", true, n[3]}};
          const auto expected = exact.total(ops);
          EXPECT_LT(std::abs(correlator(solution, ops, T) - expected), 1e-11 * (1.0 + std::abs(expected))) << T << testing::PrintToString(n);
        }
        for (const auto &n : std::vector<std::array<int, 3>>{{0, 1, -1}, {0, -3, 3}, {2, 1, -3}, {-2, 1, 1}}) {
          const std::vector<ExactOperator> ops{{"n_down", false, n[0]}, {"d_up", true, n[1]}, {"ddag_up", true, n[2]}};
          const auto expected = exact.total(ops);
          EXPECT_LT(std::abs(correlator(solution, ops, T) - expected), 1e-11 * (1.0 + std::abs(expected))) << T << testing::PrintToString(n);
        }
      }
    }
  }

  // Many peaks, in parts of the same size for each number of threads. The order of the peaks does not matter.
  TEST(MatsubaraTerms, ThreadsAndOrder) {
    for (const std::size_t axes : {2, 3}) {
      PsfEntry sorted, reversed;
      sorted.operators.assign(axes + 1, "d_up");
      reversed.operators = sorted.operators;
      std::vector<std::vector<double>> peaks;
      for (int i = 0; i < 60; i++)
        for (int j = 0; j < 40; j++)
          for (int k = 0; k < (axes == 3 ? 30 : 1); k++) {
            std::vector<double> peak{0.1 * (i - 30), 0.07 * (j - 20)};
            if (axes == 3) peak.push_back(0.05 * (k - 15));
            peaks.push_back(peak);
          }
      const auto fill = [](PsfEntry &entry, const std::vector<double> &peak) {
        double phase = 0.0;
        for (const double e : peak) phase = 1.7 * phase + e;
        entry.energies.insert(entry.energies.end(), peak.begin(), peak.end());
        entry.weights.emplace_back(std::cos(31.0 * phase), std::sin(17.0 * phase));
      };
      for (const auto &peak : peaks) fill(sorted, peak);
      std::reverse(peaks.begin(), peaks.end());
      for (std::size_t i = 0; i + 1 < peaks.size(); i += 2) std::swap(peaks[i], peaks[peaks.size() - 1 - i]);
      for (const auto &peak : peaks) fill(reversed, peak);
      const std::vector<PartialSums> sums = axes == 3 ? std::vector<PartialSums>{{-1, 0, 1}, {1, 2, 3}, {3, 0, -5}, {1, -2, 3}} :
                                                        std::vector<PartialSums>{{0, 1}, {1, 0}, {1, 3}, {2, -1}, {-1, 2}};
      const auto one = matsubara_terms(sorted, sums, 0.05, 1), three = matsubara_terms(sorted, sums, 0.05, 3),
                 other = matsubara_terms(reversed, sums, 0.05, 2);
      for (std::size_t i = 0; i < sums.size(); i++) {
        EXPECT_EQ(one[i], three[i]);
        EXPECT_LT(std::abs(one[i] - other[i]), 1e-11 * std::abs(one[i]));
      }
    }
  }

  TEST(MatsubaraTerms, RejectsWrongFrequencies) {
    const Solution solution(SmallSiam::generic_model(0.4, 0.1, true, 0));
    const auto four = solution.psf_entry({"d_up", "ddag_up", "d_down", "ddag_down"}), three = solution.psf_entry({"n_down", "d_up", "ddag_up"});
    EXPECT_THROW(static_cast<void>(matsubara_terms(four, {{1, 1, 1}}, 0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matsubara_terms(three, {{2, 2}}, 0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matsubara_terms(solution.psf_entry({"d_up", "ddag_up"}), {{1}}, 0.1)), std::invalid_argument);
  }

} // namespace
