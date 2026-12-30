// Partial spectral functions (PSFs) as written by a run with mpnrg=psf, and read by the tools that evaluate correlators.
//
// S[O_1, ..., O_l](eps_1, ..., eps_(l-1)) = sum_peaks weight delta(eps_1 - e_1) ... delta(eps_(l-1) - e_(l-1)), where
// eps_j is the energy of state j+1 relative to state 1 in Tr[rho O_1 ... O_l], and the weights are integrated
// coefficients of the delta peaks, not a density. An entry with a single operator has no frequency and one weight, the
// expectation value. Energies and temperature are in the units of the parameters of the model (half-bandwidth).
//
// Scalars are stored like elsewhere in the HDF5 output, as datasets with one element.
//
// read_psf_file() and write_psf_file() handle a whole file. A PSF of four operators can have more than 10^7 peaks. Programs that
// process large files should use PsfReader and PsfWriter, which hold one entry at a time.

#ifndef _mpnrg_psf_file_hpp_
#define _mpnrg_psf_file_hpp_

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "../h5.hpp"

namespace NRG::mpnrg {

inline constexpr int psf_schema_version = 1;

struct PsfOperator {
  std::string name;
  int charge = 0; // change of Q from ket to bra
  int spin   = 0; // change of 2S_z from ket to bra
  bool odd   = false; // changes the fermion parity
  [[nodiscard]] bool operator==(const PsfOperator &) const = default;
};

struct PsfEntry {
  std::vector<std::string> operators;               // O_1 ... O_l, in the order of the trace
  std::vector<int> bins;                            // [peak * axes + axis], signed bin indices; empty for exact poles
  std::vector<double> energies;                     // [peak * axes + axis]; for a binned file, the grid points of the bins
  std::vector<std::complex<double>> weights;        // [peak]
  std::complex<double> total_weight;                // Tr[rho O_1 ... O_l], the sum of all weights
  std::vector<std::complex<double>> clamped_weight; // [axis], weight moved from beyond the grid to its outermost bins
  bool connected = false;                           // disconnected parts have been subtracted

  [[nodiscard]] std::size_t axes() const { return operators.empty() ? 0 : operators.size() - 1; }
  [[nodiscard]] std::size_t peaks() const { return weights.size(); }
};

// The properties of an entry that are known without its peaks
struct PsfSummary {
  std::vector<std::string> operators;
  std::size_t peaks = 0;
  bool connected    = false;
  std::complex<double> total_weight;
  std::vector<std::complex<double>> clamped_weight; // [axis]
  double absolute_weight = 0;                       // sum of the absolute values of the weights

  [[nodiscard]] std::size_t axes() const { return operators.empty() ? 0 : operators.size() - 1; }
};

[[nodiscard]] inline double absolute_weight(const std::vector<std::complex<double>> &weights) {
  double sum = 0;
  for (const auto &w : weights) sum += std::abs(w);
  return sum;
}

// Bins and peaks with weights up to this part of the sum of the absolute weights of their function are not stored. Rounding leaves such
// weights in a large part of the bins of a function of four operators. The limit is relative, so that it does not depend on the size of the
// operators (q is proportional to U): what is left out stays below 1e-9 of that sum for up to 1e9 bins.
inline constexpr double smallest_stored_fraction = 1e-18;

// Removes the peaks with weights up to 'fraction' of the sum of the absolute weights. The order of the others does not change.
inline void drop_small(PsfEntry &entry, const double fraction = smallest_stored_fraction) {
  const auto axes = entry.axes();
  if (axes == 0 || entry.weights.empty()) return;
  const double smallest = fraction * absolute_weight(entry.weights);
  const auto compact = [&](auto &positions) {
    if (positions.empty()) return;
    std::size_t kept = 0;
    for (std::size_t i = 0; i < entry.weights.size(); i++) {
      if (std::abs(entry.weights[i]) <= smallest) continue;
      if (kept != i)
        for (std::size_t a = 0; a < axes; a++) positions[kept * axes + a] = positions[i * axes + a];
      kept++;
    }
    positions.resize(kept * axes);
  };
  compact(entry.bins);
  compact(entry.energies);
  std::erase_if(entry.weights, [smallest](const std::complex<double> &w) { return std::abs(w) <= smallest; });
}

struct PsfFile {
  std::string generator;             // program that wrote the file, and its version
  std::string symtype = "QSZ";
  bool complex_scalar = false;       // the solver ran with complex matrices
  std::string interaction;           // the H_int that defines the operators q, e.g. "H_int = U n_up n_down"
  double T = 0, U = 0, Lambda = 0, z = 0;

  bool binned = true;                // false: exact poles, no grid
  int n_dec = 0, M = 0;              // see LogGrid in grid.hpp
  double eps_min = 0, eps_max = 0, zero_tol = 0;
  std::vector<double> grid_points;   // eps[b] at index b + M

  std::vector<PsfOperator> operators;
  std::vector<PsfEntry> entries;

  std::map<std::string, double> numbers;      // further scalars, e.g. residuals and timings
  std::map<std::string, std::string> strings; // further labels, e.g. fingerprints of the input
};

namespace detail {

inline void psf_require(const bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error("PSF file: " + message);
}

template<typename T> void psf_dump_scalar(H5Easy::File &file, const std::string &path, const T &value) {
  H5Easy::dump(file, path, std::vector<T>{value});
}

template<typename T> [[nodiscard]] T psf_load_scalar(const H5Easy::File &file, const std::string &path) {
  psf_require(file.exist(path), fmt::format("{} is missing.", path));
  const auto values = H5Easy::load<std::vector<T>>(file, path);
  psf_require(values.size() == 1, fmt::format("{} must hold one value.", path));
  return values.front();
}

template<typename T> [[nodiscard]] std::vector<T> psf_load_vector(const H5Easy::File &file, const std::string &path) {
  psf_require(file.exist(path), fmt::format("{} is missing.", path));
  return file.getDataSet(path).template read<std::vector<T>>();
}

inline void psf_dump_strings(H5Easy::File &file, const std::string &path, const std::vector<std::string> &values) {
  file.createDataSet(path, values);
}

// A table [row * columns + column] as a dataset with two dimensions.
// ::Eigen, because the solver has a class template NRG::Eigen.
template<typename T>
void psf_dump_table(H5Easy::File &file, const std::string &path, const std::vector<T> &values, const std::size_t rows, const std::size_t columns) {
  using Table = ::Eigen::Matrix<T, ::Eigen::Dynamic, ::Eigen::Dynamic, ::Eigen::RowMajor>;
  const Table table = ::Eigen::Map<const Table>(values.data(), static_cast<::Eigen::Index>(rows), static_cast<::Eigen::Index>(columns));
  H5Easy::dump(file, path, table);
}

template<typename T>
[[nodiscard]] std::vector<T> psf_load_table(const H5Easy::File &file, const std::string &path, const std::size_t rows, const std::size_t columns) {
  using Table = ::Eigen::Matrix<T, ::Eigen::Dynamic, ::Eigen::Dynamic, ::Eigen::RowMajor>;
  psf_require(file.exist(path), fmt::format("{} is missing.", path));
  const auto table = H5Easy::load<Table>(file, path);
  psf_require(static_cast<std::size_t>(table.rows()) == rows && static_cast<std::size_t>(table.cols()) == columns,
              fmt::format("{} has the shape {}x{}, expected {}x{}.", path, table.rows(), table.cols(), rows, columns));
  return std::vector<T>(table.data(), table.data() + table.size());
}

[[nodiscard]] inline std::vector<double> psf_parts(const std::vector<std::complex<double>> &values, const bool imaginary) {
  std::vector<double> parts(values.size());
  std::transform(values.begin(), values.end(), parts.begin(), [imaginary](const auto &value) { return imaginary ? value.imag() : value.real(); });
  return parts;
}

inline void psf_check_key(const std::string &key) {
  psf_require(!key.empty() && key.find('/') == std::string::npos, fmt::format("'{}' cannot be used as a name.", key));
}

} // namespace detail

// These functions throw std::runtime_error if the contents are not consistent. The first one does not check the entries.
inline void check_psf_header(const PsfFile &psf) {
  using detail::psf_require;
  for (const double value : {psf.T, psf.U, psf.Lambda, psf.z}) psf_require(std::isfinite(value), "T, U, Lambda and z must be finite.");
  if (psf.binned) {
    psf_require(psf.M >= 1 && psf.grid_points.size() == 2 * static_cast<std::size_t>(psf.M) + 1, "the grid must have 2M+1 points.");
    psf_require(std::is_sorted(psf.grid_points.begin(), psf.grid_points.end()) && psf.grid_points[psf.M] == 0.0,
                "the grid points must increase, with zero in the middle.");
  }
  for (const auto &op : psf.operators) {
    detail::psf_check_key(op.name);
    psf_require(std::count_if(psf.operators.begin(), psf.operators.end(), [&op](const auto &other) { return other.name == op.name; }) == 1,
                fmt::format("operator {} is listed twice.", op.name));
  }
  for (const auto &[key, value] : psf.numbers) detail::psf_check_key(key);
  for (const auto &[key, value] : psf.strings) detail::psf_check_key(key);
}

// Checks entry number k against the grid and the operators of the file. Without 'energies', a binned entry has only the indices of its bins.
inline void check_psf_entry(const PsfFile &psf, const PsfEntry &entry, const std::size_t k, const bool energies = true) {
  using detail::psf_require;
  const auto label = fmt::format("entry {} ({})", k, fmt::join(entry.operators, ", "));
  psf_require(!entry.operators.empty(), fmt::format("entry {} has no operators.", k));
  for (const auto &name : entry.operators)
    psf_require(std::any_of(psf.operators.begin(), psf.operators.end(), [&name](const auto &op) { return op.name == name; }),
                fmt::format("{}: operator {} is not listed.", label, name));
  const auto axes = entry.axes(), peaks = entry.peaks();
  psf_require(axes > 0 || peaks == 1, fmt::format("{}: an expectation value is one weight.", label));
  psf_require(entry.clamped_weight.size() == axes, fmt::format("{}: one clamped weight is required per axis.", label));
  const bool compare = energies || !psf.binned;
  if (compare) {
    psf_require(entry.energies.size() == peaks * axes, fmt::format("{}: {} energies for {} peaks.", label, entry.energies.size(), peaks));
    psf_require(std::all_of(entry.energies.begin(), entry.energies.end(), [](const double e) { return std::isfinite(e); }),
                fmt::format("{}: an energy is not finite.", label));
  }
  if (psf.binned) {
    psf_require(entry.bins.size() == peaks * axes, fmt::format("{}: {} bin indices for {} peaks.", label, entry.bins.size(), peaks));
    for (std::size_t i = 0; i < entry.bins.size(); i++) {
      const auto bin = entry.bins[i];
      if (bin < -psf.M || bin > psf.M) psf_require(false, fmt::format("{}: bin index {} is outside the grid.", label, bin));
      if (compare && entry.energies[i] != psf.grid_points[static_cast<std::size_t>(bin + psf.M)])
        psf_require(false, fmt::format("{}: an energy is not the grid point of its bin.", label));
    }
  } else {
    psf_require(entry.bins.empty(), fmt::format("{}: exact poles have no bin indices.", label));
  }
}

inline void check_psf_file(const PsfFile &psf) {
  check_psf_header(psf);
  for (std::size_t k = 0; k < psf.entries.size(); k++) check_psf_entry(psf, psf.entries[k], k);
}

// Sets the energies of an entry of a binned file to the grid points of its bins.
inline void set_energies_from_bins(const PsfFile &psf, PsfEntry &entry) {
  detail::psf_require(psf.binned, "exact poles have no bin indices.");
  entry.energies.resize(entry.bins.size());
  for (std::size_t i = 0; i < entry.bins.size(); i++) {
    const auto bin = entry.bins[i];
    if (bin < -psf.M || bin > psf.M) detail::psf_require(false, fmt::format("bin index {} is outside the grid.", bin));
    entry.energies[i] = psf.grid_points.at(static_cast<std::size_t>(bin + psf.M));
  }
}

// Sets the energies of all entries of a binned file to the grid points of their bins.
inline void set_energies_from_bins(PsfFile &psf) {
  detail::psf_require(psf.binned, "exact poles have no bin indices.");
  for (auto &entry : psf.entries) set_energies_from_bins(psf, entry);
}

// Writes a file entry by entry. It appears under its name only when finish() has written the header; before, its name ends in .partial. An unfinished
// file is removed.
class PsfWriter {
 private:
  std::filesystem::path path, partial;
  bool complex_scalar, binned;
  std::vector<bool> written; // [entry]
  bool finished = false;
  H5Easy::File file;

  [[nodiscard]] static std::filesystem::path partial_name(std::filesystem::path name) { return name += ".partial"; }

  // Long tables are compressed. Each column has its own chunks: the bins of the first axes hardly change from row to row, and the sequence of
  // those of the last axis repeats, so that they shrink by a large factor. Integers are stored with 16 bits if possible.
  template<typename Value> void dump_table(const std::string &name, const std::vector<Value> &values, const std::size_t rows, const std::size_t columns) {
    constexpr std::size_t chunk_rows = 1 << 16;
    if (rows < chunk_rows) {
      detail::psf_dump_table(file, name, values, rows, columns);
      return;
    }
    HighFive::DataSetCreateProps properties;
    properties.add(HighFive::Chunking(std::vector<hsize_t>{chunk_rows, 1}));
    properties.add(HighFive::Shuffle());
    properties.add(HighFive::Deflate(1));
    auto type = HighFive::DataType(HighFive::create_datatype<Value>());
    if constexpr (std::is_integral_v<Value>)
      if (std::all_of(values.begin(), values.end(), [](const Value v) { return std::in_range<std::int16_t>(v); }))
        type = HighFive::create_datatype<std::int16_t>();
    file.createDataSet(name, HighFive::DataSpace(std::vector<std::size_t>{rows, columns}), type, properties).write_raw(values.data());
  }

 public:
  // 'psf' tells the type of the weights and whether they are binned.
  PsfWriter(const std::filesystem::path &path_, const PsfFile &psf, const std::size_t nr_entries) :
    path(path_), partial(partial_name(path_)), complex_scalar(psf.complex_scalar), binned(psf.binned), written(nr_entries),
    file(partial.string(), H5Easy::File::Overwrite) {}

  PsfWriter(const PsfWriter &) = delete;
  PsfWriter &operator=(const PsfWriter &) = delete;
  ~PsfWriter() {
    std::error_code ignored;
    if (!finished) std::filesystem::remove(partial, ignored);
  }

  // Entry number k, in any order. The energies of a binned entry are not used.
  void write(const std::size_t k, const PsfEntry &entry) {
    using namespace detail;
    psf_require(k < written.size() && !written[k], fmt::format("entry {} cannot be written.", k));
    psf_require(entry.peaks() <= static_cast<std::size_t>(std::numeric_limits<int>::max()), fmt::format("entry {} has too many peaks.", k));
    const auto group = fmt::format("/psf/{}/", k);
    psf_dump_strings(file, group + "operators", entry.operators);
    psf_dump_scalar(file, group + "peaks", static_cast<int>(entry.peaks()));
    psf_dump_scalar(file, group + "connected", entry.connected ? 1 : 0);
    H5Easy::dump(file, group + "total_weight", std::vector<double>{entry.total_weight.real(), entry.total_weight.imag()});
    psf_dump_scalar(file, group + "absolute_weight", absolute_weight(entry.weights));
    written[k] = true;
    if (entry.peaks() == 0) return;
    H5Easy::dump(file, group + "weights", psf_parts(entry.weights, false));
    if (complex_scalar) H5Easy::dump(file, group + "weights-imag", psf_parts(entry.weights, true));
    if (entry.axes() == 0) return;
    H5Easy::dump(file, group + "clamped_weight", psf_parts(entry.clamped_weight, false));
    if (complex_scalar) H5Easy::dump(file, group + "clamped_weight-imag", psf_parts(entry.clamped_weight, true));
    if (binned)
      dump_table(group + "bins", entry.bins, entry.peaks(), entry.axes());
    else
      dump_table(group + "energies", entry.energies, entry.peaks(), entry.axes());
  }

  // Everything except the entries of 'psf'
  void finish(const PsfFile &psf) {
    using namespace detail;
    check_psf_header(psf);
    psf_require(psf.complex_scalar == complex_scalar && psf.binned == binned, "the header does not agree with the entries.");
    psf_require(std::all_of(written.begin(), written.end(), [](const bool w) { return w; }), "an entry is missing.");
    psf_dump_scalar(file, "/meta/schema_version", psf_schema_version);
    H5Easy::dump(file, "/meta/generator", psf.generator);
    H5Easy::dump(file, "/meta/symtype", psf.symtype);
    H5Easy::dump(file, "/meta/scalar", std::string(psf.complex_scalar ? "complex" : "real"));
    H5Easy::dump(file, "/meta/interaction", psf.interaction);
    H5Easy::dump(file, "/meta/representation", std::string(psf.binned ? "binned" : "poles"));
    psf_dump_scalar(file, "/meta/T", psf.T);
    psf_dump_scalar(file, "/meta/U", psf.U);
    psf_dump_scalar(file, "/meta/Lambda", psf.Lambda);
    psf_dump_scalar(file, "/meta/z", psf.z);
    for (const auto &[key, value] : psf.numbers) psf_dump_scalar(file, "/meta/numbers/" + key, value);
    for (const auto &[key, value] : psf.strings) H5Easy::dump(file, "/meta/strings/" + key, value);
    if (psf.binned) {
      psf_dump_scalar(file, "/grid/n_dec", psf.n_dec);
      psf_dump_scalar(file, "/grid/M", psf.M);
      psf_dump_scalar(file, "/grid/eps_min", psf.eps_min);
      psf_dump_scalar(file, "/grid/eps_max", psf.eps_max);
      psf_dump_scalar(file, "/grid/zero_tol", psf.zero_tol);
      H5Easy::dump(file, "/grid/points", psf.grid_points);
    }
    std::vector<std::string> names;
    std::vector<int> charge, spin, odd;
    for (const auto &op : psf.operators) {
      names.push_back(op.name);
      charge.push_back(op.charge);
      spin.push_back(op.spin);
      odd.push_back(op.odd ? 1 : 0);
    }
    psf_dump_scalar(file, "/operators/count", static_cast<int>(names.size()));
    if (!names.empty()) {
      psf_dump_strings(file, "/operators/names", names);
      H5Easy::dump(file, "/operators/charge", charge);
      H5Easy::dump(file, "/operators/spin", spin);
      H5Easy::dump(file, "/operators/odd", odd);
    }
    psf_dump_scalar(file, "/psf/count", static_cast<int>(written.size()));
    file.flush();
    std::filesystem::rename(partial, path);
    finished = true;
  }
};

inline void write_psf_file(const std::filesystem::path &path, const PsfFile &psf) {
  check_psf_file(psf);
  PsfWriter writer(path, psf, psf.entries.size());
  for (std::size_t k = 0; k < psf.entries.size(); k++) writer.write(k, psf.entries[k]);
  writer.finish(psf);
}

// Reads a file entry by entry.
class PsfReader {
 private:
  H5Easy::File file;
  PsfFile header_;
  std::size_t size_ = 0;

  [[nodiscard]] static std::string existing(const std::filesystem::path &path) {
    detail::psf_require(std::filesystem::exists(path), fmt::format("{} does not exist.", path.string()));
    return path.string();
  }
  [[nodiscard]] std::string group(const std::size_t k) const {
    detail::psf_require(k < size_, fmt::format("entry {} does not exist.", k));
    return fmt::format("/psf/{}/", k);
  }
  void read_header(const std::string &path);
  [[nodiscard]] std::vector<std::complex<double>> load_complex(const std::string &dataset, const std::size_t size) const {
    const auto real = detail::psf_load_vector<double>(file, dataset);
    const auto imag = header_.complex_scalar ? detail::psf_load_vector<double>(file, dataset + "-imag") : std::vector<double>(real.size(), 0.0);
    detail::psf_require(real.size() == size && imag.size() == size, fmt::format("{} must hold {} values.", dataset, size));
    std::vector<std::complex<double>> values(size);
    for (std::size_t i = 0; i < size; i++) values[i] = {real[i], imag[i]};
    return values;
  }

 public:
  explicit PsfReader(const std::filesystem::path &path) : file(existing(path), H5Easy::File::ReadOnly) { read_header(path.string()); }
  // Everything except the entries
  [[nodiscard]] const PsfFile &header() const { return header_; }
  [[nodiscard]] std::size_t size() const { return size_; } // number of entries
  [[nodiscard]] std::vector<std::string> operators(const std::size_t k) const {
    auto names = detail::psf_load_vector<std::string>(file, group(k) + "operators");
    detail::psf_require(!names.empty(), fmt::format("{}operators is empty.", group(k)));
    return names;
  }
  [[nodiscard]] std::size_t peaks(const std::size_t k) const {
    const auto peaks = detail::psf_load_scalar<int>(file, group(k) + "peaks");
    detail::psf_require(peaks >= 0, fmt::format("{}peaks is negative.", group(k)));
    return static_cast<std::size_t>(peaks);
  }
  [[nodiscard]] PsfSummary summary(std::size_t k) const;
  // energies=false: for a binned file, only the indices of the bins, to save memory. Exact energies are always read.
  [[nodiscard]] PsfEntry entry(std::size_t k, bool energies = true) const;
};

inline void PsfReader::read_header(const std::string &path) {
  using namespace detail;
  const auto version = psf_load_scalar<int>(file, "/meta/schema_version");
  psf_require(version == psf_schema_version,
              fmt::format("{} has the schema version {}, this program reads version {}.", path, version, psf_schema_version));
  const auto choice = [this](const std::string &name, const std::string &no, const std::string &yes) {
    psf_require(file.exist(name), fmt::format("{} is missing.", name));
    const auto value = H5Easy::load<std::string>(file, name);
    psf_require(value == no || value == yes, fmt::format("{} is '{}', expected '{}' or '{}'.", name, value, no, yes));
    return value == yes;
  };
  auto &psf = header_;
  psf.generator      = H5Easy::load<std::string>(file, "/meta/generator");
  psf.symtype        = H5Easy::load<std::string>(file, "/meta/symtype");
  psf.interaction    = H5Easy::load<std::string>(file, "/meta/interaction");
  psf.complex_scalar = choice("/meta/scalar", "real", "complex");
  psf.binned         = choice("/meta/representation", "poles", "binned");
  psf.T              = psf_load_scalar<double>(file, "/meta/T");
  psf.U              = psf_load_scalar<double>(file, "/meta/U");
  psf.Lambda         = psf_load_scalar<double>(file, "/meta/Lambda");
  psf.z              = psf_load_scalar<double>(file, "/meta/z");
  if (file.exist("/meta/numbers"))
    for (const auto &key : file.getGroup("/meta/numbers").listObjectNames()) psf.numbers[key] = psf_load_scalar<double>(file, "/meta/numbers/" + key);
  if (file.exist("/meta/strings"))
    for (const auto &key : file.getGroup("/meta/strings").listObjectNames()) psf.strings[key] = H5Easy::load<std::string>(file, "/meta/strings/" + key);
  if (psf.binned) {
    psf.n_dec       = psf_load_scalar<int>(file, "/grid/n_dec");
    psf.M           = psf_load_scalar<int>(file, "/grid/M");
    psf.eps_min     = psf_load_scalar<double>(file, "/grid/eps_min");
    psf.eps_max     = psf_load_scalar<double>(file, "/grid/eps_max");
    psf.zero_tol    = psf_load_scalar<double>(file, "/grid/zero_tol");
    psf.grid_points = psf_load_vector<double>(file, "/grid/points");
    psf_require(psf.M >= 1 && psf.grid_points.size() == 2 * static_cast<std::size_t>(psf.M) + 1, "the grid must have 2M+1 points.");
  }
  const auto nr_operators = psf_load_scalar<int>(file, "/operators/count");
  psf_require(nr_operators >= 0, "the number of operators is negative.");
  if (nr_operators > 0) {
    const auto names  = psf_load_vector<std::string>(file, "/operators/names");
    const auto charge = psf_load_vector<int>(file, "/operators/charge");
    const auto spin   = psf_load_vector<int>(file, "/operators/spin");
    const auto odd    = psf_load_vector<int>(file, "/operators/odd");
    const auto count  = static_cast<std::size_t>(nr_operators);
    psf_require(names.size() == count && charge.size() == count && spin.size() == count && odd.size() == count,
                "the lists in /operators have different lengths.");
    for (std::size_t i = 0; i < count; i++) psf.operators.push_back({names[i], charge[i], spin[i], odd[i] != 0});
  }
  const auto nr_entries = psf_load_scalar<int>(file, "/psf/count");
  psf_require(nr_entries >= 0, "the number of entries is negative.");
  size_ = static_cast<std::size_t>(nr_entries);
  check_psf_header(psf);
}

inline PsfSummary PsfReader::summary(const std::size_t k) const {
  using namespace detail;
  const auto name = group(k);
  PsfSummary s;
  s.operators      = operators(k);
  s.peaks          = peaks(k);
  s.connected      = psf_load_scalar<int>(file, name + "connected") != 0;
  const auto total = psf_load_vector<double>(file, name + "total_weight");
  psf_require(total.size() == 2, fmt::format("{}total_weight must hold the real and the imaginary part.", name));
  s.total_weight = {total[0], total[1]};
  s.clamped_weight.assign(s.axes(), 0.0);
  if (s.peaks > 0 && s.axes() > 0) s.clamped_weight = load_complex(name + "clamped_weight", s.axes());
  if (file.exist(name + "absolute_weight"))
    s.absolute_weight = psf_load_scalar<double>(file, name + "absolute_weight");
  else if (s.peaks > 0)
    s.absolute_weight = absolute_weight(load_complex(name + "weights", s.peaks));
  return s;
}

inline PsfEntry PsfReader::entry(const std::size_t k, const bool energies) const {
  using namespace detail;
  const auto name = group(k);
  PsfEntry entry;
  {
    auto s = summary(k);
    entry.operators      = std::move(s.operators);
    entry.connected      = s.connected;
    entry.total_weight   = s.total_weight;
    entry.clamped_weight = std::move(s.clamped_weight);
  }
  const auto nr_peaks = peaks(k), axes = entry.axes();
  if (nr_peaks > 0) {
    entry.weights = load_complex(name + "weights", nr_peaks);
    if (axes > 0) {
      if (header_.binned)
        entry.bins = psf_load_table<int>(file, name + "bins", nr_peaks, axes);
      else
        entry.energies = psf_load_table<double>(file, name + "energies", nr_peaks, axes);
    }
  }
  if (header_.binned && energies) set_energies_from_bins(header_, entry);
  check_psf_entry(header_, entry, k, energies);
  return entry;
}

[[nodiscard]] inline PsfFile read_psf_file(const std::filesystem::path &path) {
  const PsfReader reader(path);
  auto psf = reader.header();
  for (std::size_t k = 0; k < reader.size(); k++) psf.entries.push_back(reader.entry(k));
  return psf;
}

} // namespace NRG::mpnrg

#endif
