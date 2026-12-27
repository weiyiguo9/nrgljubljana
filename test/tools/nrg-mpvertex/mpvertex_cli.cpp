// Runs nrg-mpvertex on PSFs of a small Anderson model.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

#include "../../unit/mpvertex/small_siam.hpp"

namespace {
using NRG::mpnrg::LogGrid;
using SmallSiam::Complex;
using SmallSiam::Solution;

int run(const std::string &arguments) { return std::system((std::string("\"") + NRG_MPVERTEX + "\" " + arguments + " >mpvertex.out 2>mpvertex.err").c_str()); }

std::string contents(const std::string &path) {
  std::ifstream file(path);
  return {std::istreambuf_iterator<char>(file), {}};
}

// The request is read as the solver does: operators separated by white space, '#' starts a comment.
std::vector<std::vector<std::string>> read_request(const std::string &path) {
  std::ifstream file(path);
  std::vector<std::vector<std::string>> request;
  for (std::string line; std::getline(file, line);) {
    std::istringstream fields(line.substr(0, line.find('#')));
    const std::vector<std::string> names{std::istream_iterator<std::string>(fields), {}};
    if (!names.empty()) request.push_back(names);
  }
  return request;
}

Eigen::MatrixXcd load(const H5Easy::File &file, const std::string &path) {
  const auto real = H5Easy::load<Eigen::MatrixXd>(file, path), imag = H5Easy::load<Eigen::MatrixXd>(file, path + "-imag");
  return real.cast<Complex>() + Complex(0.0, 1.0) * imag.cast<Complex>();
}

class Program : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(run("--request mpvertex.request"), 0) << contents("mpvertex.err");
    request = read_request("mpvertex.request");
    ASSERT_FALSE(request.empty());
    auto complete = Solution(model).psf_file(request, 1.0);
    auto first = complete, second = complete;
    first.entries.resize(7);
    second.entries.erase(second.entries.begin(), second.entries.begin() + 7);
    write_psf_file("mpvertex_1a.h5", first);
    write_psf_file("mpvertex_1b.h5", second);
    write_psf_file("mpvertex_2.h5", Solution(model_2).psf_file(request, 0.5));
    std::filesystem::remove("mpvertex.h5");
  }
  std::vector<std::vector<std::string>> request;
  const SmallSiam::Model model = SmallSiam::generic_model(0.4, 0.05), model_2 = SmallSiam::generic_model(0.4, 0.05, false);
};

TEST_F(Program, EvaluatesSeveralFiles) {
  ASSERT_EQ(run("--merge per-z --matsubara 4 --matsubara-vertex 3 --matsubara-transfer 0,1 --points-per-decade 4 --keldysh-vertex 2 -j 2 "
                "mpvertex_1a.h5 mpvertex_2.h5 mpvertex_1b.h5"), 0) << contents("mpvertex.err");
  EXPECT_EQ(contents("mpvertex.err"), "");
  const H5Easy::File file("mpvertex.h5", H5Easy::File::ReadOnly);
  EXPECT_EQ(H5Easy::load<std::vector<double>>(file, "/meta/z"), (std::vector<double>{0.5, 1.0}));
  const auto omega = H5Easy::load<std::vector<double>>(file, "/matsubara/fermionic");
  ASSERT_EQ(omega.size(), 8u);
  EXPECT_NEAR(omega[4], std::numbers::pi * model.T, 1e-15);
  const Solution one(model), two(model_2);
  for (const std::size_t s : {0, 1}) {
    const std::string spin = s == 0 ? "up" : "down";
    const auto sigma       = load(file, "/matsubara/" + spin + "/Sigma_S");
    ASSERT_EQ(sigma.rows(), 8);
    ASSERT_EQ(sigma.cols(), 1);
    for (std::size_t i = 0; i < omega.size(); i++) {
      Complex expected = 0.0;
      for (const auto &[m, solution] : {std::pair{&model, &one}, std::pair{&model_2, &two}}) {
        const Complex z(0.0, omega[i]);
        const auto &d = solution->op("d_" + spin);
        Complex G     = 0.0;
        for (Eigen::Index a = 0; a < d.rows(); a++)
          for (Eigen::Index b = 0; b < d.cols(); b++)
            G += (solution->rho()(a) + solution->rho()(b)) * std::norm(d(a, b)) / (z - solution->energies()(b) + solution->energies()(a));
        expected += 0.5 * (m->inverse_bare(s, z) - 1.0 / G);
      }
      EXPECT_LT(std::abs(sigma(static_cast<Eigen::Index>(i), 0) - expected), 1e-10);
    }
    const auto H = H5Easy::load<std::vector<double>>(file, "/hartree/" + spin);
    const auto n = s == 0 ? "n_down" : "n_up";
    EXPECT_NEAR(H.at(0), 0.4 * 0.5 * (one.expectation_value(n) + two.expectation_value(n)).real(), 1e-13);
  }
  const auto real_omega = H5Easy::load<std::vector<double>>(file, "/keldysh/fermionic");
  EXPECT_EQ(load(file, "/keldysh/up/Sigma_S").rows(), static_cast<Eigen::Index>(real_omega.size()));
  EXPECT_EQ(load(file, "/keldysh/up/Sigma_S").cols(), 4);
  EXPECT_EQ(load(file, "/matsubara/vertex/1/up,up,down,down").rows(), 6);
  EXPECT_EQ(load(file, "/keldysh/vertex/0/up,down,down,up/1222").cols(), 5);
  // Gamma = Gamma_bare + K_1^t + K_1^p + K_1^a in the file itself: nu = nu' = pi T, omega = 2 pi T.
  const auto k1 = [&file](const std::string &channel, const Eigen::Index m) {
    const auto path = "/matsubara/K1/" + channel + "/up,up,down,down";
    return file.exist(path) ? load(file, path)(4 + m, 0) : Complex(0.0);
  };
  const auto expected = 0.4 + k1("t", 1) + k1("p", -2) + k1("a", 0);
  EXPECT_LT(std::abs(load(file, "/matsubara/vertex/1/up,up,down,down")(3, 3) - expected), 1e-13);
}

// Binned input at a low temperature, default options except for the size of the output.
TEST_F(Program, BinnedInput) {
  auto cold = model;
  cold.T    = 1e-4;
  const Solution solution(cold);
  const auto poles = solution.psf_file(request);
  write_psf_file("mpvertex_cold.h5", SmallSiam::binned(poles, LogGrid(32, cold.T / 20, 4.0)));
  ASSERT_EQ(run("-v --broadening lorentzian --sigma 0.01 --channel a --keldysh-vertex 0 mpvertex_cold.h5"), 0) << contents("mpvertex.err");
  EXPECT_NE(contents("mpvertex.err").find("merge=averaged"), std::string::npos);
  const H5Easy::File file("mpvertex.h5", H5Easy::File::ReadOnly);
  EXPECT_EQ(H5Easy::load<std::string>(file, "/meta/representation"), "binned");
  EXPECT_EQ(H5Easy::load<std::string>(file, "/meta/settings/broadening"), "lorentzian");
  EXPECT_EQ(H5Easy::load<std::string>(file, "/matsubara/vertex/channel"), "a");
  EXPECT_FALSE(file.exist("/keldysh/vertex"));
  EXPECT_LT(H5Easy::load<std::vector<double>>(file, "/diagnostics/sum_rule_residual").at(0), 1e-12);
  // The one-sided estimators and Sigma_S agree up to the displacement of the poles.
  const auto symmetric = load(file, "/matsubara/up/Sigma_S"), left = load(file, "/matsubara/up/Sigma_L");
  EXPECT_LT((symmetric - left).cwiseAbs().maxCoeff(), 0.02 * symmetric.cwiseAbs().maxCoeff());
}

TEST_F(Program, Rejects) {
  const auto rejected = [](const std::string &arguments, const std::string &message) {
    EXPECT_NE(run(arguments), 0) << arguments;
    EXPECT_NE(contents("mpvertex.err").find(message), std::string::npos) << arguments << ": " << contents("mpvertex.err");
    EXPECT_FALSE(std::filesystem::exists("mpvertex.h5"));
  };
  rejected("", "PSF files");
  rejected("mpvertex_missing.h5", "does not exist");
  rejected("mpvertex_1a.h5", "missing");
  rejected("mpvertex_1a.h5 mpvertex_1a.h5 mpvertex_1b.h5", "more than once");
  rejected("--sigma x mpvertex_2.h5", "--sigma");
  rejected("--gamma 0 mpvertex_2.h5", "--gamma");
  rejected("--matsubara 0 mpvertex_2.h5", "--matsubara");
  rejected("--merge pooled mpvertex_2.h5", "--merge");
  rejected("--matsubara-transfer 1,,2 mpvertex_2.h5", "--matsubara-transfer");
  rejected("--output mpvertex_2.h5 mpvertex_2.h5", "input");
}

} // namespace
