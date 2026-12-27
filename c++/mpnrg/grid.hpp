// grid.hpp - signed logarithmic frequency grid, barycentric binning and sparse histograms for partial spectral functions

#ifndef _mpnrg_grid_hpp_
#define _mpnrg_grid_hpp_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <Eigen/Dense>

namespace NRG::mpnrg {

// Signed logarithmic grid: eps[0] = 0, eps[+-m] = +-eps_min 10^((m-1)/n_dec) for m = 1..M, where M is the smallest
// integer with eps[M] >= eps_max. The binning rule is shared with a reference implementation; do not change it.
class LogGrid {
 public:
  // Largest supported M. Histograms pack each axis of a bin index into 21 bits.
  static constexpr int max_M = (1 << 20) - 1;
  // eps[M] may fall short of eps_max by this relative amount, which absorbs rounding for exact ratios.
  static constexpr double M_rounding_tolerance = 1e-12;

  struct Entry {
    int bin;
    double fraction;
  };
  struct Location {
    std::array<Entry, 2> entries;
    std::size_t size; // 1 or 2
    bool clamped;     // |E| >= eps[M]
    [[nodiscard]] const Entry *begin() const { return entries.data(); }
    [[nodiscard]] const Entry *end() const { return entries.data() + size; }
    [[nodiscard]] const Entry &operator[](const std::size_t i) const { return entries[i]; }
  };

  LogGrid(const int n_dec, const double eps_min, const double eps_max) : n_dec_(n_dec) {
    if (n_dec < 1) throw std::invalid_argument("LogGrid: n_dec must be at least 1");
    if (!(std::isfinite(eps_min) && eps_min > 0.0)) throw std::invalid_argument("LogGrid: eps_min must be positive and finite");
    if (!(std::isfinite(eps_max) && eps_max >= eps_min)) throw std::invalid_argument("LogGrid: eps_max must be finite and not below eps_min");
    const double steps = n_dec * (std::log10(eps_max) - std::log10(eps_min));
    if (!(steps < max_M)) throw std::invalid_argument("LogGrid: too many grid points");
    const auto point = [=](const int m) { return eps_min * std::pow(10.0, static_cast<double>(m - 1) / n_dec); };
    const double target = eps_max * (1.0 - M_rounding_tolerance);
    int M = std::max(1, static_cast<int>(std::floor(steps))); // not above the answer
    while (point(M) < target) ++M;
    if (M > max_M) throw std::invalid_argument("LogGrid: too many grid points");
    auto table = std::make_shared<Table>();
    table->eps.reserve(M);
    table->log_eps.reserve(M);
    for (int m = 1; m <= M; m++) {
      table->eps.push_back(point(m));
      table->log_eps.push_back(std::log(table->eps.back()));
    }
    if (!std::isfinite(table->eps.back())) throw std::invalid_argument("LogGrid: the largest grid point overflows");
    table_ = std::move(table);
  }

  [[nodiscard]] int n_dec() const { return n_dec_; }
  [[nodiscard]] double eps_min() const { return table_->eps.front(); }
  [[nodiscard]] int M() const { return static_cast<int>(table_->eps.size()); }
  [[nodiscard]] std::size_t num_bins() const { return 2 * table_->eps.size() + 1; }

  // Grid point of the signed bin index b in [-M, M].
  [[nodiscard]] double energy(const int b) const {
    check_bin(b);
    if (b == 0) return 0.0;
    return b > 0 ? table_->eps[b - 1] : -table_->eps[-b - 1];
  }

  void check_bin(const int b) const {
    if (b < -M() || b > M()) throw std::out_of_range("LogGrid: bin index out of range");
  }

  // Bins and fractions of one delta peak at energy E. zero_tol is an absolute tolerance.
  [[nodiscard]] Location locate(const double E, const double zero_tol) const {
    if (std::isnan(E)) throw std::invalid_argument("LogGrid: the energy is NaN");
    if (!(zero_tol >= 0.0)) throw std::invalid_argument("LogGrid: zero_tol must be non-negative");
    const auto &eps = table_->eps;
    const double a  = std::abs(E);
    const int sign  = E < 0.0 ? -1 : 1;
    if (a <= zero_tol) return single(0, false);
    if (a < eps.front()) return single(sign, false);
    if (a >= eps.back()) return single(sign * M(), true);
    const int m = static_cast<int>(std::upper_bound(eps.begin(), eps.end(), a) - eps.begin());
    return between(sign, a, std::log(a), m);
  }

  // The same for a sequence of energies: log_a = ln|E| is given, and m is the result of the search for the preceding energy (at first any
  // number from 1 to M). Consecutive energies that are close to each other need no search.
  [[nodiscard]] Location locate_next(const double E, const double log_a, const double zero_tol, int &m) const {
    const auto &eps = table_->eps;
    const double a  = std::abs(E);
    const int sign  = E < 0.0 ? -1 : 1;
    if (a <= zero_tol) return single(0, false);
    if (a < eps.front()) return single(sign, false);
    if (a >= eps.back()) return single(sign * M(), true);
    while (a < eps[m - 1]) m--;
    while (a >= eps[m]) m++;
    return between(sign, a, log_a, m);
  }

  // Grids are equal if they have the same points, even if constructed with different eps_max.
  [[nodiscard]] bool operator==(const LogGrid &other) const {
    return n_dec_ == other.n_dec_ && eps_min() == other.eps_min() && M() == other.M();
  }

 private:
  struct Table {
    std::vector<double> eps, log_eps; // m = 1..M
  };
  [[nodiscard]] static Location single(const int bin, const bool clamped) { return {{{{bin, 1.0}, {0, 0.0}}}, 1, clamped}; }
  // For eps[m] <= a < eps[m+1], with eps[m] stored at position m-1
  [[nodiscard]] Location between(const int sign, const double a, const double log_a, const int m) const {
    if (a == table_->eps[m - 1]) return single(sign * m, false);
    const auto &log_eps = table_->log_eps;
    const double f      = (log_eps[m] - log_a) / (log_eps[m] - log_eps[m - 1]);
    return {{{{sign * m, f}, {sign * (m + 1), 1.0 - f}}}, 2, false};
  }
  int n_dec_;
  std::shared_ptr<const Table> table_; // shared so that copies held by histograms are cheap
};

template <std::size_t Rank> using Energies   = std::array<double, Rank>;
template <std::size_t Rank> using BinIndices = std::array<int, Rank>;

// Sparse histogram on the Rank-fold product of a LogGrid. Bins are never pruned.
template <std::size_t Rank, typename Weight = double> class SparseHistogram {
  static_assert(Rank >= 1 && Rank <= 3, "SparseHistogram supports 1, 2 or 3 axes");

 public:
  using Index = BinIndices<Rank>;

  explicit SparseHistogram(LogGrid grid) : grid_(std::move(grid)) {}

  [[nodiscard]] const LogGrid &grid() const { return grid_; }
  [[nodiscard]] std::size_t size() const { return bins_.size(); } // number of occupied bins

  // Bins one peak, each axis independently.
  void add(const Energies<Rank> &energies, const Weight &weight, const double zero_tol) {
    std::array<LogGrid::Location, Rank> loc;
    unsigned clamped_axes = 0;
    std::size_t n_entries = 1;
    for (std::size_t axis = 0; axis < Rank; axis++) {
      loc[axis] = grid_.locate(energies[axis], zero_tol);
      if (loc[axis].clamped) clamped_axes |= 1u << axis;
      n_entries *= loc[axis].size;
    }
    for (std::size_t n = 0; n < n_entries; n++) {
      Index index;
      double fraction  = 1.0;
      std::size_t rest = n;
      for (std::size_t axis = 0; axis < Rank; axis++) {
        const auto &entry = loc[axis][rest % loc[axis].size];
        rest /= loc[axis].size;
        index[axis] = entry.bin;
        fraction *= entry.fraction;
      }
      bins_[pack(index)] += weight * fraction;
    }
    total_ += weight;
    if (clamped_axes) clamped_[clamped_axes] += weight;
  }

  // Adds weight directly to one bin.
  void add_bins(const Index &index, const Weight &weight) {
    for (const int b : index) grid_.check_bin(b);
    bins_[pack(index)] += weight;
    total_ += weight;
  }

  // Weight of one bin; zero if the bin is not occupied.
  [[nodiscard]] Weight value(const Index &index) const {
    for (const int b : index) grid_.check_bin(b);
    const auto it = bins_.find(pack(index));
    return it == bins_.end() ? Weight{} : it->second;
  }

  [[nodiscard]] Weight total_weight() const { return total_; }

  // Total weight of the added peaks that were clamped on at least one axis, each counted once.
  [[nodiscard]] Weight clamped_weight() const {
    Weight sum{};
    for (const auto &w : clamped_) sum += w;
    return sum;
  }

  // Occupied bins in lexicographic order of the bin indices.
  [[nodiscard]] std::vector<std::pair<Index, Weight>> sorted_bins() const {
    std::vector<std::pair<std::uint64_t, Weight>> packed(bins_.begin(), bins_.end());
    std::sort(packed.begin(), packed.end(), [](const auto &x, const auto &y) { return x.first < y.first; });
    std::vector<std::pair<Index, Weight>> result;
    result.reserve(packed.size());
    for (const auto &[key, w] : packed) result.emplace_back(unpack(key), w);
    return result;
  }

  // Sums over the given axis. Returns the histogram of the remaining axes, or the total weight if Rank = 1.
  [[nodiscard]] auto marginal(const std::size_t axis) const {
    if (axis >= Rank) throw std::out_of_range("SparseHistogram: marginal over a non-existent axis");
    if constexpr (Rank == 1) {
      return total_;
    } else {
      SparseHistogram<Rank - 1, Weight> result(grid_);
      for (const auto &[index, w] : sorted_bins()) {
        BinIndices<Rank - 1> reduced;
        for (std::size_t i = 0, j = 0; i < Rank; i++)
          if (i != axis) reduced[j++] = index[i];
        result.bins_[result.pack(reduced)] += w;
      }
      result.total_ = total_;
      // Peaks that were clamped only on the summed axis are not clamped in the marginal.
      const unsigned below = (1u << axis) - 1;
      for (unsigned mask = 1; mask < clamped_.size(); mask++) {
        const unsigned reduced_mask = (mask & below) | ((mask >> 1) & ~below);
        if (reduced_mask) result.clamped_[reduced_mask] += clamped_[mask];
      }
      return result;
    }
  }

  void merge(const SparseHistogram &other) {
    if (!(grid_ == other.grid_)) throw std::invalid_argument("SparseHistogram: cannot merge histograms on different grids");
    for (const auto &[key, w] : other.bins_) bins_[key] += w;
    total_ += other.total_;
    for (std::size_t mask = 0; mask < clamped_.size(); mask++) clamped_[mask] += other.clamped_[mask];
  }

 private:
  template <std::size_t, typename> friend class SparseHistogram;

  static constexpr int bits_per_axis = 21;

  // The first axis is the most significant, so the order of the keys is the lexicographic order of the indices.
  [[nodiscard]] std::uint64_t pack(const Index &index) const {
    std::uint64_t key = 0;
    for (const int b : index) key = (key << bits_per_axis) | static_cast<std::uint64_t>(b + grid_.M());
    return key;
  }
  [[nodiscard]] Index unpack(std::uint64_t key) const {
    Index index;
    for (std::size_t i = Rank; i-- > 0;) {
      index[i] = static_cast<int>(key & ((std::uint64_t{1} << bits_per_axis) - 1)) - grid_.M();
      key >>= bits_per_axis;
    }
    return index;
  }

  LogGrid grid_;
  std::unordered_map<std::uint64_t, Weight> bins_;
  Weight total_{};
  std::array<Weight, std::size_t{1} << Rank> clamped_{}; // indexed by the set of clamped axes (element 0 unused)
};

// Positions of several energies on the grid, shared by all peaks at these energies
class LocatedEnergies {
 public:
  struct Position {
    std::uint32_t lower, upper; // position in the array of all bins, b + M; equal if the peak is not divided
    double lower_fraction, upper_fraction;
  };

  void locate(const LogGrid &grid, const std::vector<double> &energies, const double zero_tol) {
    if (!(zero_tol >= 0.0)) throw std::invalid_argument("LocatedEnergies: zero_tol must be non-negative");
    const auto size = static_cast<::Eigen::Index>(energies.size());
    const ::Eigen::Map<const ::Eigen::ArrayXd> E(energies.data(), size);
    if (E.isNaN().any()) throw std::invalid_argument("LocatedEnergies: an energy is NaN");
    logarithms_.resize(size);
    logarithms_ = E.abs().log(); // vectorized
    positions_.resize(energies.size());
    clamped_.clear();
    int m = 1;
    for (std::size_t i = 0; i < energies.size(); i++) {
      const auto l     = grid.locate_next(energies[i], logarithms_[static_cast<::Eigen::Index>(i)], zero_tol, m);
      const auto array = [&grid](const int bin) { return static_cast<std::uint32_t>(bin + grid.M()); };
      const bool two   = l.size == 2;
      positions_[i]    = {array(l[0].bin), array(l[two ? 1 : 0].bin), l[0].fraction, two ? l[1].fraction : 0.0};
      if (l.clamped) clamped_.push_back(i);
    }
  }
  [[nodiscard]] const std::vector<Position> &positions() const { return positions_; }
  [[nodiscard]] const std::vector<std::size_t> &clamped() const { return clamped_; } // indices of the energies beyond the grid

 private:
  std::vector<Position> positions_;
  std::vector<std::size_t> clamped_;
  ::Eigen::ArrayXd logarithms_;
};

// Histogram with one axis for large numbers of peaks. All bins are in memory; those that received a nonzero weight are marked as
// occupied.
template <typename Weight = double> class DenseHistogram {
 public:
  explicit DenseHistogram(LogGrid grid) : grid_(std::move(grid)), values_(grid_.num_bins()), occupied_(grid_.num_bins(), 0) {}

  [[nodiscard]] const LogGrid &grid() const { return grid_; }

  // Adds the weights weight(i) at the energies number i.
  template <typename F> void add(const LocatedEnergies &energies, F &&weight) {
    const auto *positions = energies.positions().data();
    const auto size       = energies.positions().size();
    Weight sum{};
    for (std::size_t i = 0; i < size; i++) {
      const Weight w = weight(i);
      if (w == Weight{}) continue;
      const auto &p = positions[i];
      values_[p.lower] += w * p.lower_fraction;
      values_[p.upper] += w * p.upper_fraction;
      occupied_[p.lower] = occupied_[p.upper] = 1;
      sum += w;
    }
    total_ += sum;
    for (const auto i : energies.clamped()) clamped_ += weight(i);
  }
  void add(const double energy, const Weight &weight, const double zero_tol) {
    LocatedEnergies e;
    e.locate(grid_, {energy}, zero_tol);
    add(e, [&weight](std::size_t) { return weight; });
  }

  [[nodiscard]] Weight total_weight() const { return total_; }
  [[nodiscard]] Weight clamped_weight() const { return clamped_; }
  // Occupied bins, each with its index
  [[nodiscard]] std::vector<std::pair<int, Weight>> bins() const {
    std::vector<std::pair<int, Weight>> result;
    for (std::size_t i = 0; i < values_.size(); i++)
      if (occupied_[i]) result.emplace_back(static_cast<int>(i) - grid_.M(), values_[i]);
    return result;
  }

 private:
  LogGrid grid_;
  std::vector<Weight> values_; // at b + M
  std::vector<unsigned char> occupied_;
  Weight total_{}, clamped_{};
};

// Unbinned (exact pole) representation.
template <std::size_t Rank, typename Weight = double> class PoleList {
  static_assert(Rank >= 1 && Rank <= 3, "PoleList supports 1, 2 or 3 axes");

 public:
  struct Pole {
    Energies<Rank> energies;
    Weight weight;
  };

  void add(const Energies<Rank> &energies, const Weight &weight) { poles_.push_back({energies, weight}); }
  [[nodiscard]] std::size_t size() const { return poles_.size(); }
  [[nodiscard]] const std::vector<Pole> &poles() const { return poles_; }

  [[nodiscard]] SparseHistogram<Rank, Weight> bin(const LogGrid &grid, const double zero_tol) const {
    SparseHistogram<Rank, Weight> result(grid);
    for (const auto &pole : poles_) result.add(pole.energies, pole.weight, zero_tol);
    return result;
  }

 private:
  std::vector<Pole> poles_;
};

} // namespace NRG::mpnrg

#endif
