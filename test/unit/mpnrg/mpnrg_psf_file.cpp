#include <gtest/gtest.h>

#include <complex>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include <mpnrg/grid.hpp>
#include <mpnrg/psf_file.hpp>

namespace {
using namespace NRG::mpnrg;
using namespace std::complex_literals;

void set_grid(PsfFile &psf, const LogGrid &grid, const double eps_max, const double zero_tol) {
  psf.binned   = true;
  psf.n_dec    = grid.n_dec();
  psf.M        = grid.M();
  psf.eps_min  = grid.eps_min();
  psf.eps_max  = eps_max;
  psf.zero_tol = zero_tol;
  psf.grid_points.clear();
  for (int b = -grid.M(); b <= grid.M(); b++) psf.grid_points.push_back(grid.energy(b));
}

PsfFile binned_example(const bool complex_scalar) {
  PsfFile psf;
  psf.generator      = "unit test";
  psf.complex_scalar = complex_scalar;
  psf.interaction    = "H_int = U n_up n_down";
  psf.T              = 1e-3;
  psf.U              = 0.3;
  psf.Lambda         = 2.5;
  psf.z              = 0.75;
  set_grid(psf, LogGrid(4, 1e-4, 2.0), 2.0, 1e-12);
  psf.operators = {{"d_up", -1, -1, true}, {"ddag_up", 1, 1, true}, {"n_down", 0, 0, false}, {"contact:q_up,ddag_up", 0, 0, false}};
  const std::complex<double> phase = complex_scalar ? 0.25i : 0.0i;
  PsfEntry two;
  two.operators      = {"d_up", "ddag_up"};
  two.bins           = {-3, 0, psf.M};
  two.weights        = {0.125 + phase, 0.5, 0.25 - phase};
  two.total_weight   = 0.875;
  two.clamped_weight = {0.25 - phase};
  PsfEntry three;
  three.operators      = {"d_up", "n_down", "ddag_up"};
  three.bins           = {1, -2, 5, 5};
  three.weights        = {-0.5 + phase, 2.0};
  three.total_weight   = 1.5 + phase;
  three.clamped_weight = {0.0, 0.0};
  three.connected      = true;
  PsfEntry one;
  one.operators    = {"contact:q_up,ddag_up"};
  one.weights      = {0.15 + phase};
  one.total_weight = 0.15 + phase;
  PsfEntry empty;
  empty.operators      = {"ddag_up", "ddag_up"};
  empty.clamped_weight = {0.0};
  psf.entries          = {two, three, one, empty};
  psf.numbers          = {{"car_residual", 1e-15}, {"seconds", 12.5}};
  psf.strings          = {{"snapshot", "0123abcd"}};
  set_energies_from_bins(psf);
  return psf;
}

void expect_equal(const PsfFile &a, const PsfFile &b) {
  EXPECT_EQ(a.generator, b.generator);
  EXPECT_EQ(a.symtype, b.symtype);
  EXPECT_EQ(a.complex_scalar, b.complex_scalar);
  EXPECT_EQ(a.interaction, b.interaction);
  EXPECT_EQ(a.T, b.T);
  EXPECT_EQ(a.U, b.U);
  EXPECT_EQ(a.Lambda, b.Lambda);
  EXPECT_EQ(a.z, b.z);
  EXPECT_EQ(a.binned, b.binned);
  if (a.binned) {
    EXPECT_EQ(a.n_dec, b.n_dec);
    EXPECT_EQ(a.M, b.M);
    EXPECT_EQ(a.eps_min, b.eps_min);
    EXPECT_EQ(a.eps_max, b.eps_max);
    EXPECT_EQ(a.zero_tol, b.zero_tol);
    EXPECT_EQ(a.grid_points, b.grid_points);
  }
  EXPECT_EQ(a.operators, b.operators);
  EXPECT_EQ(a.numbers, b.numbers);
  EXPECT_EQ(a.strings, b.strings);
  ASSERT_EQ(a.entries.size(), b.entries.size());
  for (std::size_t k = 0; k < a.entries.size(); k++) {
    EXPECT_EQ(a.entries[k].operators, b.entries[k].operators) << k;
    EXPECT_EQ(a.entries[k].bins, b.entries[k].bins) << k;
    EXPECT_EQ(a.entries[k].energies, b.entries[k].energies) << k;
    EXPECT_EQ(a.entries[k].weights, b.entries[k].weights) << k;
    EXPECT_EQ(a.entries[k].total_weight, b.entries[k].total_weight) << k;
    EXPECT_EQ(a.entries[k].clamped_weight, b.entries[k].clamped_weight) << k;
    EXPECT_EQ(a.entries[k].connected, b.entries[k].connected) << k;
  }
}

TEST(PsfFile, BinnedRoundTrip) {
  for (const bool complex_scalar : {false, true}) {
    const auto psf  = binned_example(complex_scalar);
    const auto path = std::filesystem::path(complex_scalar ? "mpnrg_psf_file_complex.h5" : "mpnrg_psf_file_real.h5");
    write_psf_file(path, psf);
    EXPECT_FALSE(std::filesystem::exists(path.string() + ".partial"));
    expect_equal(psf, read_psf_file(path));
    // The energies are those of the grid.
    const auto loaded = read_psf_file(path);
    EXPECT_EQ(loaded.entries[0].energies[1], 0.0);
    EXPECT_EQ(loaded.entries[0].energies[2], psf.grid_points.back());
    EXPECT_EQ(loaded.entries[1].axes(), 2u);
    EXPECT_EQ(loaded.entries[2].axes(), 0u);
    EXPECT_EQ(loaded.entries[3].peaks(), 0u);
  }
}

TEST(PsfFile, ReadsEntriesSeparately) {
  for (const bool complex_scalar : {false, true}) {
    const auto psf                   = binned_example(complex_scalar);
    const std::filesystem::path path = "mpnrg_psf_file_separate.h5";
    {
      PsfWriter writer(path, psf, psf.entries.size());
      for (std::size_t k = psf.entries.size(); k-- > 0;) writer.write(k, psf.entries[k]); // any order
      EXPECT_THROW(writer.write(0, psf.entries[0]), std::runtime_error);
      writer.finish(psf);
    }
    const PsfReader reader(path);
    ASSERT_EQ(reader.size(), psf.entries.size());
    EXPECT_TRUE(reader.header().entries.empty());
    for (std::size_t k = 0; k < reader.size(); k++) {
      const auto &expected = psf.entries[k];
      const auto summary   = reader.summary(k);
      EXPECT_EQ(summary.operators, expected.operators);
      EXPECT_EQ(summary.peaks, expected.peaks());
      EXPECT_EQ(summary.connected, expected.connected);
      EXPECT_EQ(summary.total_weight, expected.total_weight);
      EXPECT_EQ(summary.clamped_weight, expected.clamped_weight);
      EXPECT_EQ(summary.absolute_weight, absolute_weight(expected.weights));
      const auto entry = reader.entry(k, false);
      EXPECT_EQ(entry.bins, expected.bins);
      EXPECT_TRUE(entry.energies.empty());
      EXPECT_EQ(reader.entry(k).energies, expected.energies);
    }
    EXPECT_THROW(static_cast<void>(reader.summary(reader.size())), std::runtime_error);
  }
}

// Tables with more than 65536 rows are compressed.
TEST(PsfFile, LargeEntry) {
  auto psf = binned_example(true);
  auto &e  = psf.entries[1];
  ASSERT_EQ(e.axes(), 2u);
  e.bins.clear();
  e.weights.clear();
  for (int i = 0; i < 70000; i++) {
    e.bins.push_back(i % (2 * psf.M + 1) - psf.M);
    e.bins.push_back(i / 7 % (2 * psf.M + 1) - psf.M);
    e.weights.emplace_back(1.0 / (i + 1), i);
  }
  set_energies_from_bins(psf);
  const std::filesystem::path path = "mpnrg_psf_file_large.h5";
  write_psf_file(path, psf);
  expect_equal(psf, read_psf_file(path));
}

TEST(PsfFile, UnfinishedFile) {
  const auto psf                   = binned_example(false);
  const std::filesystem::path path = "mpnrg_psf_file_unfinished.h5";
  std::filesystem::remove(path);
  {
    PsfWriter writer(path, psf, 2);
    writer.write(0, psf.entries[0]);
    EXPECT_THROW(writer.finish(psf), std::runtime_error);
  }
  for (const auto *suffix : {"", ".partial"}) EXPECT_FALSE(std::filesystem::exists(path.string() + suffix));
}

TEST(PsfFile, ExactPolesRoundTrip) {
  auto psf   = binned_example(true);
  psf.binned = false;
  psf.grid_points.clear();
  psf.M = psf.n_dec = 0;
  for (auto &entry : psf.entries) {
    entry.bins.clear();
    for (std::size_t i = 0; i < entry.energies.size(); i++) entry.energies[i] = 0.1 * static_cast<double>(i) - 0.123456789;
  }
  const std::filesystem::path path = "mpnrg_psf_file_poles.h5";
  write_psf_file(path, psf);
  expect_equal(psf, read_psf_file(path));
}

TEST(PsfFile, Overwrites) {
  const std::filesystem::path path = "mpnrg_psf_file_overwrite.h5";
  auto psf = binned_example(false);
  write_psf_file(path, psf);
  psf.entries.pop_back();
  psf.z = 0.5;
  write_psf_file(path, psf);
  expect_equal(psf, read_psf_file(path));
}

TEST(PsfFile, RejectsInconsistentContents) {
  const std::filesystem::path path = "mpnrg_psf_file_rejected.h5";
  std::filesystem::remove(path);
  const auto rejected = [&path](const auto &change) {
    auto psf = binned_example(true);
    change(psf);
    EXPECT_THROW(write_psf_file(path, psf), std::runtime_error);
    EXPECT_FALSE(std::filesystem::exists(path));
  };
  rejected([](PsfFile &psf) { psf.entries[0].operators[1] = "unknown"; });
  rejected([](PsfFile &psf) { psf.entries[0].operators.clear(); });
  rejected([](PsfFile &psf) { psf.entries[0].bins[0] = psf.M + 1; });
  rejected([](PsfFile &psf) { psf.entries[0].bins.pop_back(); });
  rejected([](PsfFile &psf) { psf.entries[0].energies[0] *= 1.5; });
  rejected([](PsfFile &psf) { psf.entries[1].weights.pop_back(); });
  rejected([](PsfFile &psf) { psf.entries[1].clamped_weight.pop_back(); });
  rejected([](PsfFile &psf) { psf.entries[2].weights.clear(); });
  rejected([](PsfFile &psf) { psf.operators.push_back(psf.operators.front()); });
  rejected([](PsfFile &psf) { psf.operators[0].name = "a/b"; });
  rejected([](PsfFile &psf) { psf.grid_points.pop_back(); });
  rejected([](PsfFile &psf) { psf.numbers["a/b"] = 1.0; });
  rejected([](PsfFile &psf) { psf.T = std::numeric_limits<double>::quiet_NaN(); });
}

TEST(PsfFile, RejectsOtherFiles) {
  EXPECT_THROW(static_cast<void>(read_psf_file("mpnrg_psf_file_missing.h5")), std::runtime_error);
  const std::filesystem::path path = "mpnrg_psf_file_version.h5";
  write_psf_file(path, binned_example(false));
  {
    H5Easy::File file(path.string(), H5Easy::File::ReadWrite);
    H5Easy::dump(file, "/meta/schema_version", std::vector<int>{psf_schema_version + 1}, H5Easy::DumpMode::Overwrite);
  }
  EXPECT_THROW(static_cast<void>(read_psf_file(path)), std::runtime_error);
}

} // namespace
