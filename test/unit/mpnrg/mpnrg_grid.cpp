#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <mpnrg/grid.hpp>

namespace {
using namespace NRG::mpnrg;

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr double nan_value = std::numeric_limits<double>::quiet_NaN();

TEST(LogGrid, SizeAndPoints) {
  struct Case {
    int n_dec;
    double eps_min, eps_max;
    int M;
  };
  for (const auto &c : {Case{8, 1e-3, 1.0, 25}, Case{1, 1e-3, 1.0, 4}, Case{10, 1e-6, 1.0, 61}, Case{3, 1e-8, 10.0, 28},
                        Case{8, 0.5, 0.5, 1}, Case{1, 1e-3, 1e-3, 1}, Case{8, 1e-3, 1.5, 27}, Case{8, 1e-3, 1.000001, 26},
                        Case{8, 1e-3, 0.999999, 25}, Case{4, 1.0, 1.01, 2}}) {
    SCOPED_TRACE(c.eps_max);
    SCOPED_TRACE(c.n_dec);
    const LogGrid grid(c.n_dec, c.eps_min, c.eps_max);
    ASSERT_EQ(grid.M(), c.M);
    EXPECT_EQ(grid.num_bins(), static_cast<std::size_t>(2 * c.M + 1));
    EXPECT_EQ(grid.n_dec(), c.n_dec);
    EXPECT_EQ(grid.eps_min(), c.eps_min);
    EXPECT_EQ(grid.energy(0), 0.0);
    EXPECT_EQ(grid.energy(1), c.eps_min);
    for (int m = 1; m <= c.M; m++) {
      const double expected = c.eps_min * std::pow(10.0, static_cast<double>(m - 1) / c.n_dec);
      EXPECT_DOUBLE_EQ(grid.energy(m), expected);
      EXPECT_EQ(grid.energy(-m), -grid.energy(m));
    }
    EXPECT_THROW(static_cast<void>(grid.energy(c.M + 1)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(grid.energy(-c.M - 1)), std::out_of_range);
  }
}

TEST(LogGrid, ExactDecadeRatios) {
  for (int decades = 0; decades <= 12; decades++)
    for (int n_dec = 1; n_dec <= 64; n_dec++) {
      const LogGrid down(n_dec, std::pow(10.0, -decades), 1.0), up(n_dec, 1.0, std::pow(10.0, decades));
      EXPECT_EQ(down.M(), decades * n_dec + 1) << decades << " " << n_dec;
      EXPECT_EQ(up.M(), decades * n_dec + 1) << decades << " " << n_dec;
    }
}

TEST(LogGrid, InvalidParameters) {
  EXPECT_THROW(LogGrid(0, 1e-3, 1.0), std::invalid_argument);
  EXPECT_THROW(LogGrid(-2, 1e-3, 1.0), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, 0.0, 1.0), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, -1e-3, 1.0), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, nan_value, 1.0), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, inf, inf), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, 1.0, 0.5), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, 1e-3, nan_value), std::invalid_argument);
  EXPECT_THROW(LogGrid(8, 1e-3, inf), std::invalid_argument);
  EXPECT_THROW(LogGrid(1000000000, 1e-3, 1.0), std::invalid_argument);
  const LogGrid grid(8, 1e-3, 1.0);
  EXPECT_THROW(static_cast<void>(grid.locate(nan_value, 0.0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(grid.locate(0.1, -1.0)), std::invalid_argument);
  EXPECT_THROW(static_cast<void>(grid.locate(0.1, nan_value)), std::invalid_argument);
}

void expect_single(const LogGrid::Location &loc, const int bin, const bool clamped = false) {
  ASSERT_EQ(loc.size, 1u);
  EXPECT_EQ(loc[0].bin, bin);
  EXPECT_EQ(loc[0].fraction, 1.0);
  EXPECT_EQ(loc.clamped, clamped);
}

void expect_pair(const LogGrid::Location &loc, const int bin1, const double f1, const int bin2) {
  ASSERT_EQ(loc.size, 2u);
  EXPECT_EQ(loc[0].bin, bin1);
  EXPECT_NEAR(loc[0].fraction, f1, 1e-15);
  EXPECT_EQ(loc[1].bin, bin2);
  EXPECT_NEAR(loc[1].fraction, 1.0 - f1, 1e-15);
  EXPECT_FALSE(loc.clamped);
}

// Grid points 0, +-1, +-10, +-100.
TEST(LogGrid, FourCases) {
  const LogGrid grid(1, 1.0, 100.0);
  ASSERT_EQ(grid.M(), 3);
  const double zero_tol = 0.01;
  for (const int s : {1, -1}) {
    SCOPED_TRACE(s);
    // 1: zero slot
    expect_single(grid.locate(s * 0.0, zero_tol), 0);
    expect_single(grid.locate(s * 0.005, zero_tol), 0);
    expect_single(grid.locate(s * zero_tol, zero_tol), 0);
    // 2: below the grid
    expect_single(grid.locate(s * std::nextafter(zero_tol, 1.0), zero_tol), s);
    expect_single(grid.locate(s * 0.5, zero_tol), s);
    expect_single(grid.locate(s * 1e-300, 0.0), s);
    // 3: clamped
    expect_single(grid.locate(s * 100.0, zero_tol), 3 * s, true);
    expect_single(grid.locate(s * 1234.0, zero_tol), 3 * s, true);
    expect_single(grid.locate(s * inf, zero_tol), 3 * s, true);
    // 4: interior
    expect_pair(grid.locate(s * 2.0, zero_tol), s, 0.69897000433601880, 2 * s); // 1 - log10(2)
    expect_pair(grid.locate(s * std::sqrt(10.0), zero_tol), s, 0.5, 2 * s);
    expect_pair(grid.locate(s * 50.0, zero_tol), 2 * s, 0.30102999566398120, 3 * s); // log10(2)
    expect_single(grid.locate(s * 1.0, zero_tol), s);
    expect_single(grid.locate(s * 10.0, zero_tol), 2 * s);
  }
  // zero_tol takes precedence over the other cases.
  expect_single(grid.locate(2.0, 5.0), 0);
  expect_single(grid.locate(-200.0, 200.0), 0);
}

TEST(LogGrid, FractionsAndLogMoment) {
  std::mt19937_64 gen(1);
  for (const int n_dec : {1, 4, 8, 64}) {
    const LogGrid grid(n_dec, 1e-8, 10.0);
    std::uniform_real_distribution<double> log_energy(std::log(grid.energy(1)), std::log(grid.energy(grid.M())));
    for (int i = 0; i < 10000; i++) {
      const double E   = std::exp(log_energy(gen));
      const auto loc   = grid.locate(E, 0.0);
      double sum       = 0.0;
      double log_moment = 0.0;
      for (const auto &[bin, f] : loc) {
        EXPECT_GE(f, 0.0);
        EXPECT_LE(f, 1.0);
        sum += f;
        log_moment += f * std::log(grid.energy(bin));
      }
      EXPECT_NEAR(sum, 1.0, 1e-15);
      EXPECT_NEAR(log_moment, std::log(E), 1e-14) << E;
      if (loc.size == 2) {
        EXPECT_EQ(loc[1].bin, loc[0].bin + 1);
        EXPECT_LE(grid.energy(loc[0].bin), E);
        EXPECT_LT(E, grid.energy(loc[1].bin));
      }
    }
  }
}

double fraction_on(const LogGrid::Location &loc, const int bin) {
  double sum = 0.0;
  for (const auto &entry : loc)
    if (entry.bin == bin) sum += entry.fraction;
  return sum;
}

TEST(LogGrid, Continuity) {
  const LogGrid grid(8, 1e-3, 1.0);
  for (int m = 1; m <= grid.M(); m++)
    for (const int s : {1, -1}) {
      const double point = grid.energy(m);
      expect_single(grid.locate(s * point, 0.0), s * m, m == grid.M());
      for (const double E : {std::nextafter(point, 0.0), point * (1.0 - 1e-13), std::nextafter(point, inf), point * (1.0 + 1e-13)})
        EXPECT_NEAR(fraction_on(grid.locate(s * E, 0.0), s * m), 1.0, 1e-11) << m << " " << E;
    }
  // Just below eps_min versus exactly eps_min, and just below versus at eps[M].
  expect_single(grid.locate(std::nextafter(grid.eps_min(), 0.0), 0.0), 1);
  expect_single(grid.locate(grid.eps_min(), 0.0), 1);
  const double last = grid.energy(grid.M());
  const auto below  = grid.locate(std::nextafter(last, 0.0), 0.0);
  EXPECT_FALSE(below.clamped);
  EXPECT_NEAR(fraction_on(below, grid.M()), 1.0, 1e-13);
  expect_single(grid.locate(last, 0.0), grid.M(), true);
}

TEST(LogGrid, SignSymmetry) {
  const LogGrid grid(5, 1e-4, 3.0);
  std::mt19937_64 gen(2);
  std::uniform_real_distribution<double> exponent(-8.0, 2.0);
  for (int i = 0; i < 10000; i++) {
    const double E = std::pow(10.0, exponent(gen));
    const auto p = grid.locate(E, 1e-6), n = grid.locate(-E, 1e-6);
    ASSERT_EQ(p.size, n.size);
    EXPECT_EQ(p.clamped, n.clamped);
    for (std::size_t j = 0; j < p.size; j++) {
      EXPECT_EQ(n[j].bin, -p[j].bin);
      EXPECT_EQ(n[j].fraction, p[j].fraction);
    }
  }
}

// Pseudo-random energy covering all four cases for zero_tol = 1e-9 on a grid [1e-6, 1].
double random_energy(std::mt19937_64 &gen) {
  std::uniform_real_distribution<double> exponent(-11.0, 1.0);
  const double E = std::pow(10.0, exponent(gen));
  return gen() % 2 ? E : -E;
}

template <std::size_t Rank> Energies<Rank> random_energies(std::mt19937_64 &gen) {
  Energies<Rank> energies;
  for (auto &E : energies) E = random_energy(gen);
  return energies;
}

template <std::size_t Rank, typename Weight>
void expect_near(const SparseHistogram<Rank, Weight> &a, const SparseHistogram<Rank, Weight> &b, const double tolerance) {
  const auto x = a.sorted_bins(), y = b.sorted_bins();
  ASSERT_EQ(x.size(), y.size());
  for (std::size_t i = 0; i < x.size(); i++) {
    EXPECT_EQ(x[i].first, y[i].first);
    EXPECT_NEAR(std::abs(x[i].second - y[i].second), 0.0, tolerance);
  }
  EXPECT_NEAR(std::abs(a.total_weight() - b.total_weight()), 0.0, tolerance);
  EXPECT_NEAR(std::abs(a.clamped_weight() - b.clamped_weight()), 0.0, tolerance);
}

TEST(SparseHistogram, ProductWeights) {
  const LogGrid grid(1, 1.0, 100.0);
  const double f = 0.69897000433601880; // fraction of E=2 on bin 1
  SparseHistogram<2> two(grid);
  two.add({2.0, -std::sqrt(10.0)}, 4.0, 0.0);
  ASSERT_EQ(two.size(), 4u);
  EXPECT_NEAR(two.value({1, -1}), 2.0 * f, 1e-14);
  EXPECT_NEAR(two.value({1, -2}), 2.0 * f, 1e-14);
  EXPECT_NEAR(two.value({2, -1}), 2.0 * (1 - f), 1e-14);
  EXPECT_NEAR(two.value({2, -2}), 2.0 * (1 - f), 1e-14);
  EXPECT_EQ(two.value({0, 0}), 0.0);

  SparseHistogram<3> three(grid);
  three.add({2.0, 2.0, 2.0}, 1.0, 0.0);
  ASSERT_EQ(three.size(), 8u);
  EXPECT_NEAR(three.value({1, 1, 1}), f * f * f, 1e-15);
  EXPECT_NEAR(three.value({2, 1, 2}), (1 - f) * f * (1 - f), 1e-15);
  EXPECT_NEAR(three.value({2, 2, 2}), (1 - f) * (1 - f) * (1 - f), 1e-15);
}

TEST(SparseHistogram, ClampedWeightAndDirectBins) {
  const LogGrid grid(1, 1.0, 100.0);
  SparseHistogram<3> h(grid);
  h.add({200.0, 2.0, 2.0}, 1.0, 0.0);
  h.add({2.0, -300.0, 500.0}, 2.0, 0.0);
  h.add({2.0, 2.0, 2.0}, 4.0, 0.0);
  EXPECT_EQ(h.clamped_weight(), 3.0); // each peak once
  EXPECT_EQ(h.total_weight(), 7.0);
  EXPECT_EQ(h.marginal(0).clamped_weight(), 2.0);
  EXPECT_EQ(h.marginal(1).clamped_weight(), 3.0);
  EXPECT_EQ(h.marginal(0).marginal(1).clamped_weight(), 2.0); // axis 1 remains, on which the second peak is clamped
  EXPECT_EQ(h.marginal(1).marginal(1).clamped_weight(), 1.0); // axis 0 remains, on which the first peak is clamped
}

TEST(SparseHistogram, DirectBins) {
  const LogGrid grid(1, 1.0, 100.0);
  SparseHistogram<2> h(grid);
  h.add_bins({3, -3}, 1.5);
  h.add_bins({3, -3}, 0.25);
  h.add_bins({0, 0}, 0.0); // zero weight is kept
  EXPECT_EQ(h.size(), 2u);
  EXPECT_EQ(h.value({3, -3}), 1.75);
  EXPECT_EQ(h.total_weight(), 1.75);
  EXPECT_EQ(h.clamped_weight(), 0.0);
  EXPECT_THROW(h.add_bins({4, 0}, 1.0), std::out_of_range);
  EXPECT_THROW(h.add_bins({0, -4}, 1.0), std::out_of_range);
  EXPECT_THROW(static_cast<void>(h.value({4, 0})), std::out_of_range);
  EXPECT_THROW(static_cast<void>(h.marginal(2)), std::out_of_range);
  // A failed add leaves the histogram unchanged.
  EXPECT_THROW(h.add({2.0, nan_value}, 1.0, 0.0), std::invalid_argument);
  EXPECT_EQ(h.size(), 2u);
  EXPECT_EQ(h.total_weight(), 1.75);
}

template <std::size_t Rank> void check_conservation_and_marginals() {
  const LogGrid grid(3, 1e-6, 1.0);
  SparseHistogram<Rank> full(grid);
  std::vector<SparseHistogram<Rank - 1>> lower(Rank, SparseHistogram<Rank - 1>(grid));
  std::mt19937_64 gen(1234);
  std::uniform_real_distribution<double> weight(0.0, 1.0);
  double sum = 0.0;
  for (int i = 0; i < 5000; i++) {
    const auto E   = random_energies<Rank>(gen);
    const double w = weight(gen);
    sum += w;
    full.add(E, w, 1e-9);
    for (std::size_t axis = 0; axis < Rank; axis++) {
      Energies<Rank - 1> reduced;
      for (std::size_t j = 0, k = 0; j < Rank; j++)
        if (j != axis) reduced[k++] = E[j];
      lower[axis].add(reduced, w, 1e-9);
    }
  }
  double binned = 0.0;
  for (const auto &[index, w] : full.sorted_bins()) binned += w;
  EXPECT_NEAR(binned, sum, 1e-10);
  EXPECT_NEAR(full.total_weight(), sum, 1e-10);
  EXPECT_GT(full.clamped_weight(), 0.0);
  for (std::size_t axis = 0; axis < Rank; axis++) {
    SCOPED_TRACE(axis);
    expect_near(full.marginal(axis), lower[axis], 1e-10);
  }
}

TEST(SparseHistogram, ConservationAndMarginals) {
  check_conservation_and_marginals<2>();
  check_conservation_and_marginals<3>();
}

TEST(SparseHistogram, MarginalOfRankOne) {
  SparseHistogram<1, std::complex<double>> h(LogGrid(1, 1.0, 100.0));
  h.add({2.0}, {1.0, -1.0}, 0.0);
  h.add({-200.0}, {0.5, 2.0}, 0.0);
  EXPECT_EQ(h.marginal(0), std::complex<double>(1.5, 1.0));
}

TEST(SparseHistogram, MergeAndSortedOrder) {
  const LogGrid grid(3, 1e-6, 1.0);
  std::mt19937_64 gen(7);
  std::uniform_real_distribution<double> weight(-1.0, 1.0);
  using Weight = std::complex<double>;
  PoleList<3, Weight> poles;
  for (int i = 0; i < 3000; i++) {
    const auto E = random_energies<3>(gen);
    poles.add(E, Weight{weight(gen), weight(gen)});
  }
  SparseHistogram<3, Weight> all(grid), reversed(grid), a(grid), b(grid), c(grid);
  const auto &list = poles.poles();
  for (std::size_t i = 0; i < list.size(); i++) {
    all.add(list[i].energies, list[i].weight, 1e-9);
    const auto &r = list[list.size() - 1 - i];
    reversed.add(r.energies, r.weight, 1e-9);
    (i % 3 == 0 ? a : i % 3 == 1 ? b : c).add(list[i].energies, list[i].weight, 1e-9);
  }
  auto abc = a, cba = c;
  abc.merge(b);
  abc.merge(c);
  cba.merge(b);
  cba.merge(a);
  expect_near(abc, cba, 1e-12);
  expect_near(abc, all, 1e-12);
  expect_near(reversed, all, 1e-12);
  const auto bins = reversed.sorted_bins();
  ASSERT_GT(bins.size(), 1u);
  EXPECT_TRUE(std::is_sorted(bins.begin(), bins.end(), [](const auto &x, const auto &y) { return x.first < y.first; }));
  EXPECT_LT(bins.front().first[0], 0); // negative indices come first

  // The pole list gives the same result as direct binning.
  expect_near(poles.bin(grid, 1e-9), all, 0.0);
  EXPECT_EQ(poles.size(), 3000u);

  auto doubled = a;
  doubled.merge(doubled);
  EXPECT_EQ(doubled.total_weight(), 2.0 * a.total_weight());
  EXPECT_EQ(doubled.size(), a.size());
}

// The same peaks one by one, in rows with shared positions, and in the sparse histogram
TEST(DenseHistogram, EqualsSparseHistogram) {
  using Weight = std::complex<double>;
  const LogGrid grid(3, 1e-6, 1.0);
  const double zero_tol = 1e-9;
  std::mt19937_64 gen(99);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  SparseHistogram<1, Weight> sparse(grid);
  DenseHistogram<Weight> single(grid), rows(grid);
  EXPECT_TRUE(rows.bins().empty());
  LocatedEnergies located;
  for (int row = 0; row < 50; row++) {
    // All kinds of positions: inside, at grid points, below the grid, zero, beyond the grid; the length of the rows varies.
    std::vector<double> E{0.0, 1e-10, -3e-8, grid.energy(4), grid.energy(-7), 1.5, -2.0};
    std::vector<Weight> w;
    for (int i = 0; i < row; i++) E.push_back(random_energies<1>(gen)[0]);
    for (std::size_t i = 0; i < E.size(); i++) w.emplace_back(uniform(gen), uniform(gen));
    located.locate(grid, E, zero_tol);
    rows.add(located, [&w](const std::size_t i) { return w[i]; });
    for (std::size_t i = 0; i < E.size(); i++) {
      sparse.add({E[i]}, w[i], zero_tol);
      single.add(E[i], w[i], zero_tol);
    }
  }
  EXPECT_GT(std::abs(sparse.clamped_weight()), 0.1);
  for (const auto &h : {single, rows}) {
    EXPECT_NEAR(std::abs(h.total_weight() - sparse.total_weight()), 0.0, 1e-12);
    EXPECT_NEAR(std::abs(h.clamped_weight() - sparse.clamped_weight()), 0.0, 1e-12);
    const auto bins = h.bins();
    const auto expected = sparse.sorted_bins();
    ASSERT_EQ(bins.size(), expected.size());
    for (std::size_t i = 0; i < bins.size(); i++) {
      EXPECT_EQ(bins[i].first, expected[i].first[0]);
      EXPECT_NEAR(std::abs(bins[i].second - expected[i].second), 0.0, 1e-12);
    }
  }
}

// Positions found from the preceding energy against the search for each energy alone
TEST(LocatedEnergies, EqualsLocate) {
  const LogGrid grid(7, 1e-5, 3.0);
  const double zero_tol = 1e-9;
  std::mt19937_64 gen(5);
  std::uniform_real_distribution<double> exponent(-10.0, 1.0);
  std::vector<double> E;
  for (int i = 0; i < 500; i++) E.push_back((i % 2 ? 1 : -1) * std::pow(10.0, exponent(gen)));
  for (int b = -grid.M(); b <= grid.M(); b++) E.push_back(grid.energy(b));
  LocatedEnergies located;
  for (const bool sorted : {false, true}) {
    if (sorted) std::sort(E.begin(), E.end());
    located.locate(grid, E, zero_tol);
    ASSERT_EQ(located.positions().size(), E.size());
    std::vector<std::size_t> clamped;
    for (std::size_t i = 0; i < E.size(); i++) {
      const auto l  = grid.locate(E[i], zero_tol);
      const auto &p = located.positions()[i];
      EXPECT_EQ(static_cast<int>(p.lower) - grid.M(), l[0].bin) << E[i];
      EXPECT_EQ(static_cast<int>(p.upper) - grid.M(), l[l.size - 1].bin) << E[i];
      EXPECT_NEAR(p.lower_fraction, l[0].fraction, 1e-13) << E[i];
      EXPECT_NEAR(p.lower_fraction + p.upper_fraction, 1.0, 1e-15) << E[i];
      if (l.clamped) clamped.push_back(i);
    }
    EXPECT_FALSE(clamped.empty());
    EXPECT_EQ(located.clamped(), clamped);
  }
  EXPECT_THROW(located.locate(grid, {1.0, nan_value}, zero_tol), std::invalid_argument);
  EXPECT_THROW(located.locate(grid, {1.0}, -1.0), std::invalid_argument);
  located.locate(grid, {}, zero_tol);
  EXPECT_TRUE(located.positions().empty());
}

TEST(DenseHistogram, OccupiedBins) {
  const LogGrid grid(1, 1.0, 100.0); // points 1, 10, 100
  DenseHistogram<double> h(grid);
  h.add(5.0, 0.0, 0.0); // a zero weight does not occupy a bin
  h.add(-1.0, 2.0, 0.0);
  h.add(-1.0, -2.0, 0.0); // a sum of zero does
  h.add(10.0, 3.0, 0.0);
  EXPECT_EQ(h.bins(), (std::vector<std::pair<int, double>>{{-1, 0.0}, {2, 3.0}}));
}

TEST(SparseHistogram, MergeRequiresSameGrid) {
  SparseHistogram<1> h(LogGrid(8, 1e-3, 1.0));
  for (const auto &other : {LogGrid(4, 1e-3, 1.0), LogGrid(8, 1e-4, 1.0), LogGrid(8, 1e-3, 2.0)})
    EXPECT_THROW(h.merge(SparseHistogram<1>(other)), std::invalid_argument);
  // Another eps_max that gives the same points is the same grid.
  EXPECT_NO_THROW(h.merge(SparseHistogram<1>(LogGrid(8, 1e-3, 0.99))));
}

} // namespace
