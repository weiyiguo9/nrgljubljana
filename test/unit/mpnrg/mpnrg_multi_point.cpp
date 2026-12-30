// Partial spectral functions of three and four operators (c++/mpnrg/multi_point.hpp, sliced.hpp) against a literal implementation of the
// expansion, sector by sector with composite operators sliced in up to two energies, on chains with complex density matrices.
// Comparisons with another program on chains solved by nrg: test/scientific/validate_mpnrg_multipoint.py.

#include <array>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpnrg/multi_point.hpp>
#include <mpnrg/psf_engine.hpp>

#include "mpnrg_chain.hpp"

using namespace mpnrg_test;

namespace {

// Shells with the interface of Snapshot
template<scalar S> struct ShellSource {
  const std::vector<ShellData<S>> &shells;
  [[nodiscard]] std::size_t first() const { return 0; }
  [[nodiscard]] std::size_t last() const { return shells.size() - 1; }
  [[nodiscard]] ShellData<S> shell(const std::size_t N) const { return shells.at(N); }
};

// Eqs. (56)-(71) of the paper. The names of the functions and variables are those of test/scientific/mpnrg_oracle/expansion.py.
template<scalar S> class Reference {
 public:
   static constexpr int unset = 1 << 20;
   using Labels = std::array<int, 4>; // slices of eps1, eps2, eps3, and eps2-eps1
   static constexpr std::size_t difference = 3;
   using Sliced = std::map<Labels, TransferOperator<S>>;
   std::map<std::vector<int>, S> bins;
   std::vector<S> clamped;

   Reference(const Shells<S> &data_, const SliceGrid &grid_, const std::vector<TransferOperator<S>> &ops) :
     clamped(ops.size() - 1), data(data_), grid(grid_), propagate(*data_.chain.sym), axes(ops.size() - 1) {
     std::vector<Sliced> O;
     for (const auto &op : ops) O.push_back({{{unset, unset, unset, unset}, op}});
     if (ops.size() == 3)
       expand3(O[0], O[1], O[2], 0, 1, 0);
     else
       expand4(O[0], O[1], O[2], O[3]);
   }

 private:
   const Shells<S> &data;
   const SliceGrid &grid;
   Propagator<S> propagate;
   std::size_t axes;

   [[nodiscard]] Sliced at_shell(const Sliced &op, const std::size_t n) const {
     Sliced r;
     for (const auto &[l, m] : op) r.emplace(l, propagate(data.shells[n].diag, data.shells[n].substruct, m));
     return r;
   }
   // Block with the rows in X and the columns in Y, in the basis of all states (the others are zero)
   [[nodiscard]] Sliced block(const Sliced &op, const std::size_t n, const char X, const char Y) const {
     const auto &diag = data.shells[n].diag;
     const auto outside = [&diag](const Invar &I, const std::size_t i, const char Z) { return (i < diag.at(I).Krange().size()) != (Z == 'K'); };
     Sliced r;
     for (const auto &[l, m] : op) {
       TransferOperator<S> part(m.transfer(), m.parity());
       for (auto [sectors, matrix] : m.blocks()) {
         for (const auto i : range0(size1(matrix)))
           for (const auto j : range0(size2(matrix)))
             if (outside(sectors.first, i, X) || outside(sectors.second, j, Y)) matrix(i, j) = S{};
         part.add(sectors.second, matrix);
       }
       r.emplace(l, std::move(part));
     }
     return r;
   }
   [[nodiscard]] Sliced KK(const Sliced &op, const std::size_t n) const {
     Sliced r;
     for (const auto &[l, m] : op) r.emplace(l, kept_block(m, data.shells[n].diag));
     return r;
   }
   [[nodiscard]] Sliced times_rho(const Sliced &op, const std::size_t n, const char X) const {
     const auto &shell = data.shells[n];
     Sliced r;
     for (const auto &[l, m] : op) {
       TransferOperator<S> result(m.transfer(), m.parity());
       for (const auto &[sectors, matrix] : m.blocks()) {
         const auto &I = sectors.first;
         Matrix_traits<S> rho = zero_matrix<S>(size1(matrix));
         if (shell.last)
           rho = shell.rho.at(I);
         else if (const auto k = shell.diag.at(I).Krange().size(); X == 'K')
           rho.topLeftCorner(k, k) = shell.rho.at(I);
         else
           for (auto s = k; s < size1(matrix); s++) rho(s, s) = shell.discarded.at(I)[s];
         result.add(sectors.second, rho * matrix);
       }
       r.emplace(l, std::move(result));
     }
     return r;
   }
   // O^eps (sign = 1) or O^(-eps) (sign = -1)
   [[nodiscard]] Sliced resolve(const Sliced &op, const std::size_t n, const int sign, const std::size_t axis) const {
     Sliced r;
     for (const auto &[l, m] : op)
       for (const auto &[sectors, matrix] : m.blocks())
         for (const auto i : range0(size1(matrix)))
           for (const auto j : range0(size2(matrix))) {
             if (matrix(i, j) == S{}) continue;
             const auto &diag = data.shells[n].diag;
             const auto E = sign * (diag.at(sectors.second).values.abs_zero(j) - diag.at(sectors.first).values.abs_zero(i));
             for (const auto &[slice, fraction] : grid.split(E)) {
               auto labels = l;
               labels[axis] = slice;
               auto &target = r.try_emplace(labels, m.transfer(), m.parity()).first->second;
               if (!target.find(sectors.second)) target.add(sectors.second, zero_matrix<S>(size1(matrix), size2(matrix)));
               auto element = zero_matrix<S>(size1(matrix), size2(matrix));
               element(i, j) = matrix(i, j) * fraction;
               TransferOperator<S> one(m.transfer(), m.parity());
               one.add(sectors.second, element);
               target += one;
             }
           }
     return r;
   }
   [[nodiscard]] static Labels combine(const Labels &a, const Labels &b) {
     Labels l;
     for (const auto k : range0(l.size())) l[k] = std::min(a[k], b[k]);
     return l;
   }
   [[nodiscard]] static Sliced multiply(const Sliced &a, const Sliced &b) {
     Sliced r;
     for (const auto &[la, ma] : a)
       for (const auto &[lb, mb] : b)
         if (auto m = product(ma, mb); max_abs(m) > 0) r.emplace(combine(la, lb), std::move(m));
     return r;
   }
   void add(const Labels &l, const S &w) {
     std::vector<int> index;
     for (const auto k : range0(axes)) {
       if (grid.clamped(l[k])) clamped[k] += w;
       index.push_back(grid.bin(l[k]));
     }
     bins[index] += w;
   }
   void trace(const Sliced &a, const Sliced &b) {
     for (const auto &[la, ma] : a)
       for (const auto &[lb, mb] : b) {
         S w{};
         for (const auto &[sectors, matrix] : ma.blocks())
           if (const auto *other = mb.find(sectors.first); other && mb.transfer().bra(sectors.first) == sectors.second)
             w += matrix.cwiseProduct(other->transpose()).sum();
         if (w == S{}) continue;
         auto l = combine(la, lb);
         if (l[difference] == unset)
           add(l, w);
         else
           for (const auto &[slice, fraction] : grid.split(grid.energy(l[0]) + grid.energy(l[difference]))) {
             l[1] = slice;
             add(l, w * fraction);
           }
       }
   }
   void expand2(Sliced A, Sliced B, const std::size_t eps1, const std::size_t first) {
     for (auto n = first; n < data.shells.size(); n++) {
       A = at_shell(A, n);
       B = at_shell(B, n);
       for (const std::string x : {"DD", "DK", "KD"})
         trace(resolve(times_rho(block(A, n, x[0], x[1]), n, x[0]), n, 1, eps1), block(B, n, x[1], x[0]));
       A = KK(A, n);
       B = KK(B, n);
     }
   }
   void expand3(Sliced A, Sliced B, Sliced C, const std::size_t eps1, const std::size_t eps2, const std::size_t first) {
     for (auto n = first; n < data.shells.size(); n++) {
       A = at_shell(A, n);
       B = at_shell(B, n);
       C = at_shell(C, n);
       for (const std::string x : {"DDD", "DDK", "DKD", "DKK", "KDD"})
         trace(multiply(resolve(times_rho(block(A, n, x[0], x[1]), n, x[0]), n, 1, eps1), block(B, n, x[1], x[2])),
               resolve(block(C, n, x[2], x[0]), n, -1, eps2));
       if (n + 1 == data.shells.size()) return;
       const auto A_KK = KK(A, n), C_KK = KK(C, n);
       expand2(A_KK, KK(multiply(block(B, n, 'K', 'D'), resolve(block(C, n, 'D', 'K'), n, -1, eps2)), n), eps1, n + 1);
       expand2(KK(multiply(resolve(block(A, n, 'K', 'D'), n, 1, eps1), block(B, n, 'D', 'K')), n), C_KK, eps2, n + 1);
       A = A_KK;
       B = KK(B, n);
       C = C_KK;
     }
   }
   void expand4(Sliced A, Sliced B, Sliced C, Sliced D) {
     for (const auto n : range0(data.shells.size())) {
       for (auto *op : {&A, &B, &C, &D}) *op = at_shell(*op, n);
       for (const std::string x : {"DDDD", "DDDK", "DDKD", "DDKK", "DKDD", "DKDK", "DKKD", "DKKK", "KDDD"}) {
         const auto rho_AB = multiply(resolve(times_rho(block(A, n, x[0], x[1]), n, x[0]), n, 1, 0), block(B, n, x[1], x[2]));
         trace(multiply(resolve(rho_AB, n, 1, 1), block(C, n, x[2], x[3])), resolve(block(D, n, x[3], x[0]), n, -1, 2));
       }
       if (n + 1 == data.shells.size()) return;
       const auto A_KK = KK(A, n), B_KK = KK(B, n), C_KK = KK(C, n), D_KK = KK(D, n);
       const auto A_sliced = resolve(block(A, n, 'K', 'D'), n, 1, 0), D_sliced = resolve(block(D, n, 'D', 'K'), n, -1, 2);
       const auto AB = KK(multiply(A_sliced, block(B, n, 'D', 'K')), n), CD = KK(multiply(block(C, n, 'K', 'D'), D_sliced), n);
       expand2(A_KK, KK(multiply(block(B, n, 'K', 'D'), resolve(multiply(block(C, n, 'D', 'D'), D_sliced), n, -1, 1)), n), 0, n + 1);
       expand2(AB, CD, 1, n + 1);
       expand2(KK(multiply(resolve(multiply(A_sliced, block(B, n, 'D', 'D')), n, 1, 1), block(C, n, 'D', 'K')), n), D_KK, 2, n + 1);
       expand3(A_KK, B_KK, CD, 0, 1, n + 1);
       expand3(A_KK, KK(multiply(resolve(block(B, n, 'K', 'D'), n, 1, difference), block(C, n, 'D', 'K')), n), D_KK, 0, 2, n + 1);
       expand3(AB, C_KK, D_KK, 1, 2, n + 1);
       A = A_KK;
       B = B_KK;
       C = C_KK;
       D = D_KK;
     }
   }
};

const std::vector<OperatorTuple> requests{{"d_up", "ddag_up", "n_down"},
                                          {"q_up", "n_up", "ddag_up"}, // blocks of q vanish that do not vanish in its duals
                                          {"contact:q_up,d_down", "ddag_down", "ddag_up"},
                                          {"contact:qdag_down,d_down", "n_up", "contact:q_up,ddag_up"},
                                          {"d_up", "ddag_up", "d_down"}, // vanishes
                                          {"d_up", "ddag_up", "d_down", "ddag_down"},
                                          {"ddag_down", "q_up", "qdag_up", "d_down"},
                                          {"d_up", "contact:qdag_up,ddag_down", "ddag_up", "contact:q_up,d_down"},
                                          {"q_up", "n_up", "n_down", "ddag_up"},
                                          {"n_up", "n_down", "n_down", "n_up"}};

template<scalar S> std::vector<CoupledTuple> coupled(const OperatorSet<S> &operators, const std::vector<OperatorTuple> &names) {
  std::vector<CoupledTuple> result;
  for (const auto &tuple : names) result.push_back({tuple, operators.at(tuple[0]).transfer() + operators.at(tuple[1]).transfer()});
  return result;
}

template<scalar S>
std::vector<PsfEntry> calculate(const Shells<S> &data, const OperatorSet<S> &operators, const SliceGrid &grid, const std::vector<OperatorTuple> &names,
                                MultiPointOptions options) {
  options.verbose = false;
  std::vector<PsfEntry> entries(names.size());
  std::vector<int> calls(names.size());
  const ShellSource<S> source{data.shells};
  MultiPoint<S, ShellSource<S>>(source, data.chain.seed, operators, coupled(operators, names), *data.chain.sym, grid, options).run([&](const std::size_t k, PsfEntry e) {
    calls[k]++;
    entries[k] = std::move(e);
  });
  EXPECT_EQ(calls, std::vector<int>(names.size(), 1));
  return entries;
}

double largest_difference(const PsfEntry &a, const PsfEntry &b) {
  std::map<std::vector<int>, cmpl> sum;
  for (const auto &[e, sign] : {std::pair{&a, 1.0}, std::pair{&b, -1.0}})
    for (const auto i : range0(e->peaks())) {
      const auto first = e->bins.begin() + static_cast<std::ptrdiff_t>(i * e->axes());
      sum[std::vector<int>(first, first + static_cast<std::ptrdiff_t>(e->axes()))] += sign * e->weights[i];
    }
  double largest = 0;
  for (const auto &w : sum | ranges::views::values) largest = std::max(largest, std::abs(w));
  return largest;
}

} // namespace

template<typename S> class MpnrgMultiPoint : public ::testing::Test {};
using ScalarTypes = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgMultiPoint, ScalarTypes);

TYPED_TEST(MpnrgMultiPoint, expansion) {
  using S = TypeParam;
  const Shells<S> data({14, 12, 16, 0});
  if constexpr (is_complex<S>::value) {
    double imaginary = 0;
    for (const auto &rho : data.shells[1].rho | ranges::views::values)
      if (rho.size()) imaginary = std::max(imaginary, rho.imag().cwiseAbs().maxCoeff());
    EXPECT_GT(imaginary, 1e-3);
  }
  const auto operators = make_anderson_operators(data.chain.seed_operators, data.chain.seed).operators;
  const SliceGrid grid(LogGrid(1, 0.05, 0.8), 1e-9), narrow(LogGrid(2, 0.1, 0.5), 1e-9);
  for (const auto &g : {grid, narrow}) {
    const auto entries = calculate(data, operators, g, requests, {});
    double bins = 0, clamped = 0, total = 0, order = 0, largest_clamped = 0;
    for (const auto k : range0(requests.size())) {
      const auto &e = entries[k];
      ASSERT_EQ(e.operators, requests[k]);
      total = std::max(total, std::abs(e.total_weight - cmpl(seed_average(data.seed_density, operators, requests[k]))));
      Transfer sum;
      std::vector<TransferOperator<S>> ops;
      for (const auto &name : requests[k]) {
        ops.push_back(operators.at(name));
        sum = sum + ops.back().transfer();
      }
      if (sum != Transfer{}) {
        EXPECT_EQ(e.peaks(), 0u);
        continue;
      }
      const Reference<S> reference(data, g, ops);
      PsfEntry expected;
      expected.operators = requests[k];
      double largest = 0;
      for (const auto &[index, w] : reference.bins) {
        expected.bins.insert(expected.bins.end(), index.begin(), index.end());
        expected.weights.push_back(w);
        largest = std::max(largest, std::abs(w));
      }
      EXPECT_GT(largest, 1e-3);
      bins = std::max(bins, largest_difference(e, expected));
      for (const auto axis : range0(e.axes())) {
        clamped = std::max(clamped, std::abs(e.clamped_weight.at(axis) - cmpl(reference.clamped[axis])));
        largest_clamped = std::max(largest_clamped, std::abs(reference.clamped[axis]));
      }
      for (std::size_t i = e.axes(); i < e.bins.size(); i += e.axes()) {
        const auto at = [&e](const std::size_t p) { return std::vector<int>(&e.bins[p], &e.bins[p] + e.axes()); };
        order += at(i - e.axes()) < at(i) ? 0 : 1;
      }
    }
    check("bins - literal expansion", bins, 1e-13);
    check("weights beyond the grid - literal expansion", clamped, 1e-13);
    check("sum of the weights - average with the density matrix of the seed", total, 1e-13);
    EXPECT_EQ(order, 0) << "the bins are not sorted";
    if (g.grid().n_dec() == 2) { EXPECT_GT(largest_clamped, 1e-3); }
  }
}

// Threads, repeated calculation of the duals, and the division in several passes do not change the results.
TYPED_TEST(MpnrgMultiPoint, resources) {
  using S = TypeParam;
  const Shells<S> data({14, 12, 16, 12, 0});
  const auto operators = make_anderson_operators(data.chain.seed_operators, data.chain.seed).operators;
  const SliceGrid grid(LogGrid(6, 0.01, 5.0), 1e-9);
  const auto simple = calculate(data, operators, grid, requests, {});
  const auto compare = [&](const std::string &what, const std::vector<PsfEntry> &entries) {
    double difference = 0;
    for (const auto k : range0(requests.size())) difference = std::max(difference, largest_difference(simple[k], entries[k]));
    check(what, difference, 1e-14);
  };
  compare("three threads - one thread", calculate(data, operators, grid, requests, {.threads = 3}));
  compare("duals calculated in segments - stored", calculate(data, operators, grid, requests, {.store_all_duals = false}));
  // The smallest limit that suffices for each function alone is less than the memory for all of them.
  const auto fails = [&](const double memory) {
    try {
      static_cast<void>(calculate(data, operators, grid, requests, {.memory = memory}));
      return std::string();
    } catch (const std::runtime_error &e) { return std::string(e.what()); }
  };
  double limit = 1e9;
  while (fails(limit / 1.5).empty()) limit /= 1.5;
  EXPECT_LT(limit, 1e8);
  compare("several passes - one pass", calculate(data, operators, grid, requests, {.memory = limit}));
  EXPECT_NE(fails(1e4).find("Reduce mpnrg_bins, or increase mpnrg_memory"), std::string::npos);
}

// The division of the functions between MPI ranks
TYPED_TEST(MpnrgMultiPoint, partition) {
  using S = TypeParam;
  const Shells<S> data({14, 12, 16, 12, 0});
  const auto operators = make_anderson_operators(data.chain.seed_operators, data.chain.seed).operators;
  const SliceGrid grid(LogGrid(6, 0.01, 5.0), 1e-9);
  const ShellSource<S> source{data.shells};
  MultiPointOptions options;
  options.verbose = false;
  const auto all = [](const std::size_t size) {
    std::vector<std::size_t> indices(size);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
  };
  // Each function is calculated by one part, with the numbers of a calculation of all functions together.
  {
    const auto simple = calculate(data, operators, grid, requests, {});
    const MultiPoint<S, ShellSource<S>> engine(source, data.chain.seed, operators, coupled(operators, requests), *data.chain.sym, grid, options);
    EXPECT_GT(engine.work(all(requests.size())), 0.0);
    EXPECT_EQ(engine.work({4}), 0.0); // vanishes
    for (const std::size_t parts : {1, 2, 3, 16}) {
      const auto division = engine.partition(parts);
      ASSERT_EQ(division.size(), parts);
      std::vector<int> calls(requests.size());
      double difference = 0;
      for (const auto &part : division)
        engine.run(part, [&](const std::size_t k, PsfEntry e) {
          calls[k]++;
          difference = std::max(difference, largest_difference(simple[k], e));
        });
      EXPECT_EQ(calls, std::vector<int>(requests.size(), 1)) << parts << " parts";
      EXPECT_EQ(difference, 0.0) << parts << " parts";
    }
  }
  // Many functions: the parts have about the same estimated work, and together not much more than one calculation of everything.
  {
    const std::vector<OperatorId> names{"d_up", "ddag_up", "d_down", "ddag_down", "n_up", "n_down"};
    std::vector<OperatorTuple> many;
    for (const auto &a : names)
      for (const auto &b : names)
        for (const auto &c : names) {
          many.push_back({a, b, c});
          for (const auto &d : names) many.push_back({a, b, c, d});
        }
    const MultiPoint<S, ShellSource<S>> engine(source, data.chain.seed, operators, coupled(operators, many), *data.chain.sym, grid, options);
    const double total = engine.work(all(many.size()));
    std::size_t functions = 0; // that do not vanish
    for (const auto k : range0(many.size())) functions += engine.work({k}) > 0 ? 1 : 0;
    ASSERT_GT(functions, 100u);
    ASSERT_LT(functions, 300u);
    for (const std::size_t parts : {2, 4, 8, 32, 100, 300}) {
      std::vector<double> estimated;
      const auto division = engine.partition(parts, &estimated);
      ASSERT_EQ(estimated.size(), parts);
      std::vector<int> calls(many.size());
      std::size_t busy = 0;
      double largest = 0, sum = 0;
      for (const auto r : range0(parts)) {
        for (const auto k : division[r]) calls[k]++;
        const double work = engine.work(division[r]);
        EXPECT_NEAR(estimated[r], work, 1e-12 * work) << parts << " parts";
        busy += work > 0 ? 1 : 0;
        largest = std::max(largest, work);
        sum += work;
      }
      EXPECT_EQ(calls, std::vector<int>(many.size(), 1)) << parts << " parts";
      EXPECT_EQ(busy, std::min(parts, functions)) << parts << " parts"; // no rank is idle if there are enough functions
      // With one or two functions for each part the balance is that of the single functions.
      if (parts <= 32) { EXPECT_LT(largest * double(busy), 1.3 * sum) << parts << " parts"; } // 1.003 to 1.12 here
      EXPECT_LT(sum, 1.25 * total) << parts << " parts";                                      // 1.005 to 1.09 here
    }
  }
}

// Tr[Y X'] = Tr[Y' X] for the propagation X' of X and the dual Y' of Y, which are restricted to some of the states
TYPED_TEST(MpnrgMultiPoint, dual_propagation) {
  using S = TypeParam;
  Chain<S> chain;
  chain.grow(14);
  chain.grow();
  const auto &before = chain.shells[0].kept, &after = chain.shells[1].all;
  const SlicedPropagator<S> propagate(*chain.sym);
  for (const auto &[transfer, parity] : {std::pair{Transfer{1, -1}, Parity::odd}, std::pair{Transfer{0, 2}, Parity::even}}) {
    const auto sliced = [&](const DiagInfo<S> &diag, const Transfer t) {
      SlicedOperator<S> result{t, parity == Parity::odd, {2, 4}, {}};
      for (const int k : {2, 3}) {
        const auto op = chain.random_operator(diag, t, parity);
        for (const auto &[sectors, m] : op.blocks()) {
          auto &block = result.blocks.try_emplace(sectors, size1(m), size2(m), result.range).first->second;
          std::copy_n(m.data(), m.size(), block.slice(k));
        }
      }
      return result;
    };
    const auto X = sliced(before, transfer), Y = sliced(after, -transfer);
    const auto Y_before = propagate.backward(after, Y);
    // Sums over the pairs (k, k') of slices
    std::array<S, 4> direct{}, dual{};
    const auto add = [](std::array<S, 4> &sum, const SlicedMatrix<S> &y, const SlicedMatrix<S> &x) {
      for (const int k : {2, 3})
        for (const int l : {2, 3})
          for (const auto i : range0(y.rows))
            for (const auto j : range0(y.columns)) sum[static_cast<std::size_t>(2 * (k - 2) + l - 2)] += y.slice(k)[i * y.columns + j] * x.slice(l)[j * x.columns + i];
    };
    for (const auto &[sectors, y] : Y.blocks) add(direct, y, propagate.forward(after, X, sectors.second, sectors.first, y.columns, y.rows));
    for (const auto &[sectors, y] : Y_before.blocks)
      if (const auto *x = X.find(sectors.second, sectors.first)) add(dual, y, *x);
    for (const auto i : range0(direct.size())) {
      EXPECT_GT(std::abs(direct[i]), 1e-3);
      check("trace after - before the propagation", std::abs(direct[i] - dual[i]), 1e-11);
    }
  }
}

TYPED_TEST(MpnrgMultiPoint, exact_energies) {
  using S = TypeParam;
  const Shells<S> data({0, 0});
  const auto operators = make_anderson_operators(data.chain.seed_operators, data.chain.seed).operators;
  const SliceGrid grid(LogGrid(2, 0.02, 10.0), 1e-9);
  const std::vector<OperatorTuple> names(requests.begin(), requests.begin() + 7);
  const auto binned = calculate(data, operators, grid, names, {});
  double difference = 0, total = 0;
  std::size_t peaks = 0;
  const ShellSource<S> source{data.shells};
  exact_multi_point<S>(source, data.chain.seed, operators, coupled(operators, names), *data.chain.sym, 1e10, [&](const std::size_t k, const PsfEntry &e) {
    total = std::max(total, std::abs(e.total_weight - cmpl(seed_average(data.seed_density, operators, names[k]))));
    peaks += e.peaks();
    std::map<std::vector<int>, cmpl> bins;
    for (const auto p : range0(e.peaks())) {
      std::vector<std::pair<std::vector<int>, cmpl>> parts{{{}, e.weights[p]}};
      for (const auto axis : range0(e.axes())) {
        std::vector<std::pair<std::vector<int>, cmpl>> next;
        for (const auto &[index, w] : parts)
          for (const auto &[slice, fraction] : grid.split(e.energies[p * e.axes() + axis])) {
            next.emplace_back(index, w * fraction);
            next.back().first.push_back(grid.bin(slice));
          }
        parts = std::move(next);
      }
      for (const auto &[index, w] : parts) bins[index] += w;
    }
    PsfEntry result;
    result.operators = names[k];
    for (const auto &[index, w] : bins) {
      result.bins.insert(result.bins.end(), index.begin(), index.end());
      result.weights.push_back(w);
    }
    difference = std::max(difference, largest_difference(result, binned[k]));
  });
  EXPECT_GT(peaks, 1000u);
  check("exact energies on the grid - bins", difference, 1e-13);
  check("sum of the weights - average with the density matrix of the seed", total, 1e-13);

  const auto exact = [&](const Shells<S> &shells, const double memory) {
    exact_multi_point<S>(ShellSource<S>{shells.shells}, shells.chain.seed, operators, coupled(operators, names), *shells.chain.sym, memory, [](std::size_t, const PsfEntry &) {});
  };
  EXPECT_THROW(exact(data, 1000), std::runtime_error);
  EXPECT_THROW(exact(Shells<S>({14, 0}), 1e10), std::invalid_argument);
}
