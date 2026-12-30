// Runs nrg-mpvertex on PSFs of a small Anderson model.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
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

#include "../../unit/mpvertex/exact_vertex.hpp"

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
  ASSERT_EQ(run("--merge per-z --matsubara 4 --matsubara-vertex 3 --matsubara-transfer 0,1 --points-per-decade 4 --keldysh-vertex 2 -j 2 --dense-vertex "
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

// The terms of the vertex in the file add up to the dense vertex, for all spins, Keldysh components and parametrizations. This is the
// calculation described in docs/docs/hdf5-output.md.
TEST_F(Program, FactorizedVertex) {
  for (const std::string parametrization : {"t", "p", "a"}) {
    const std::string arguments = "--matsubara 2 --matsubara-vertex 3 --matsubara-transfer=-2,0,1 --points-per-decade 2 --keldysh-vertex 2 --keldysh-transfer=-3,1 "
                                  "--channel " + parametrization + " mpvertex_1a.h5 mpvertex_2.h5 mpvertex_1b.h5";
    ASSERT_EQ(run("--dense-vertex -o mpvertex_dense.h5 " + arguments), 0) << contents("mpvertex.err");
    ASSERT_EQ(run(arguments), 0) << contents("mpvertex.err");
    const H5Easy::File dense("mpvertex_dense.h5", H5Easy::File::ReadOnly), file("mpvertex.h5", H5Easy::File::ReadOnly);
    for (const std::string formalism : {"matsubara", "keldysh"}) {
      const auto group = "/" + formalism + "/vertex/";
      EXPECT_FALSE(file.exist(group + "0"));
      const auto unit    = H5Easy::load<std::vector<double>>(file, group + "unit").at(0);
      const auto numbers = [&](const std::string &name) {
        std::vector<long> result;
        for (const double x : H5Easy::load<std::vector<double>>(file, group + name)) result.push_back(std::lround(x / unit));
        return result;
      };
      const auto nu = numbers("nu"), omega = numbers("omega");
      std::size_t compared = 0;
      for (const std::string spins : {"up,up,up,up", "down,down,down,down", "up,up,down,down", "down,down,up,up", "up,down,down,up", "down,up,up,down"}) {
        const auto bare = H5Easy::load<std::vector<double>>(file, group + "bare/" + spins).at(0);
        for (std::size_t w = 0; w < omega.size(); w++)
          for (int component = 0; component < (formalism == "matsubara" ? 1 : 16); component++) {
            const std::array<int, 4> k{(component >> 3) & 1, (component >> 2) & 1, (component >> 1) & 1, component & 1};
            const bool keldysh = formalism == "keldysh";
            Eigen::MatrixXcd sum = Eigen::MatrixXcd::Constant(static_cast<Eigen::Index>(nu.size()), static_cast<Eigen::Index>(nu.size()),
                                                              !keldysh ? bare : (k[0] + k[1] + k[2] + k[3]) % 2 == 1 ? 0.5 * bare : 0.0);
            for (const std::string r : {"t", "p", "a"}) {
              if (!file.exist(group + "K1/" + r + "/" + spins)) continue;
              const auto table    = load(file, group + "K1/" + r + "/" + spins);
              const auto transfer = numbers("transfer/" + r);
              ASSERT_EQ(table.rows(), static_cast<Eigen::Index>(transfer.size()));
              const std::array<std::size_t, 4> pairs = r == "t" ? std::array<std::size_t, 4>{0, 1, 2, 3} : r == "p" ? std::array<std::size_t, 4>{0, 2, 1, 3} : std::array<std::size_t, 4>{0, 3, 1, 2};
              const int column = 2 * ((k[pairs[0]] + k[pairs[1]]) % 2) + (k[pairs[2]] + k[pairs[3]]) % 2;
              for (std::size_t i = 0; i < nu.size(); i++)
                for (std::size_t j = 0; j < nu.size(); j++) {
                  const long x = nu[i], y = nu[j], o = omega[w];
                  const std::array<long, 4> legs = parametrization == "t" ? std::array<long, 4>{x, -x - o, y + o, -y} : parametrization == "p" ? std::array<long, 4>{x, -y, -x - o, y + o} : std::array<long, 4>{x, -y, y + o, -x - o};
                  const auto position = std::lower_bound(transfer.begin(), transfer.end(), -(legs[pairs[0]] + legs[pairs[1]]));
                  ASSERT_NE(position, transfer.end());
                  sum(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) += (keldysh ? 0.5 : 1.0) * table(position - transfer.begin(), keldysh ? column : 0);
                }
            }
            auto path = group + std::to_string(w) + "/" + spins;
            if (keldysh) path += "/" + std::to_string(1111 + 1000 * k[0] + 100 * k[1] + 10 * k[2] + k[3]);
            EXPECT_LT((load(dense, path) - sum).cwiseAbs().maxCoeff(), 1e-14) << parametrization << ' ' << path;
            compared++;
          }
      }
      EXPECT_EQ(compared, formalism == "matsubara" ? 18u : 192u);
    }
  }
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

TEST_F(Program, SelectedComponents) {
  ASSERT_EQ(run("--request mpvertex_part.request --spins uudd,uuuu"), 0) << contents("mpvertex.err");
  const auto part = read_request("mpvertex_part.request");
  EXPECT_LT(part.size(), request.size());
  write_psf_file("mpvertex_part.h5", Solution(model).psf_file(part));
  ASSERT_EQ(run("--spins uudd,uuuu --matsubara-nu 5,-2 --matsubara-nu-prime 0 --dense-vertex mpvertex_part.h5"), 0) << contents("mpvertex.err");
  EXPECT_NE(contents("mpvertex.out").find("Matsubara vertex: bare + K1 for the spins up,up,up,up up,up,down,down"), std::string::npos) << contents("mpvertex.out");
  const H5Easy::File file("mpvertex.h5", H5Easy::File::ReadOnly);
  EXPECT_EQ(file.getDataSet("/matsubara/vertex/spins").read<std::vector<std::string>>(), (std::vector<std::string>{"up,up,up,up", "up,up,down,down"}));
  EXPECT_EQ(file.getDataSet("/matsubara/vertex/classes").read<std::vector<std::string>>(), (std::vector<std::string>{"bare", "K1"}));
  const auto nu = H5Easy::load<std::vector<double>>(file, "/matsubara/vertex/nu"), nu_prime = H5Easy::load<std::vector<double>>(file, "/matsubara/vertex/nu_prime/t");
  ASSERT_EQ(nu.size(), 2u);
  EXPECT_NEAR(nu[0], -3.0 * std::numbers::pi * model.T, 1e-14);
  EXPECT_NEAR(nu[1], 11.0 * std::numbers::pi * model.T, 1e-14);
  ASSERT_EQ(nu_prime.size(), 1u);
  EXPECT_EQ(load(file, "/matsubara/vertex/0/up,up,down,down").rows(), 2);
  EXPECT_EQ(load(file, "/matsubara/vertex/0/up,up,down,down").cols(), 1);
  EXPECT_FALSE(file.exist("/matsubara/vertex/bare/up,down,down,up"));
  EXPECT_FALSE(file.exist("/matsubara/K1/p/down,down,up,up"));
}

// The Keldysh classes at nu = 0.06, nu' = -0.03 and omega = 0.06 in the channel t add up to the dense vertex, for each component.
void check_keldysh_classes(const H5Easy::File &file, const std::string &spins, const double U, const bool with_core) {
  const std::string group = "/keldysh/vertex/";
  const auto position     = [&](const std::string &name, const int n) {
    const auto values = H5Easy::load<std::vector<double>>(file, group + name);
    const auto it     = std::find_if(values.begin(), values.end(), [n](const double y) { return std::abs(n * 0.03 - y) < 1e-10; });
    EXPECT_NE(it, values.end()) << name << ' ' << n;
    return static_cast<Eigen::Index>(it - values.begin());
  };
  const std::array<int, 4> legs{2, -4, 1, 1};
  const auto row = position("nu", 2), column = position("nu_prime/t", -1), w = position("omega", 2);
  EXPECT_GE(H5Easy::load<std::vector<double>>(file, "/diagnostics/keldysh_vertex_condition_G").at(0), 1.0);
  double size = 0.0;
  for (int component = 0; component < 16; component++) {
    const std::array<int, 4> k{1 + ((component >> 3) & 1), 1 + ((component >> 2) & 1), 1 + ((component >> 1) & 1), 1 + (component & 1)};
    const auto text   = [](const auto... index) { return (std::to_string(index) + ...); };
    const auto name   = text(k[0], k[1], k[2], k[3]);
    const auto common = [&k](const std::size_t a, const std::size_t b) { return (k[a] + k[b]) % 2 == 0 ? 1 : 2; };
    Complex sum       = (k[0] + k[1] + k[2] + k[3]) % 2 == 1 ? 0.5 * U : 0.0;
    for (const std::string r : {"t", "p", "a"}) {
      const std::array<std::size_t, 4> p = r == "t" ? std::array<std::size_t, 4>{0, 1, 2, 3} : r == "p" ? std::array<std::size_t, 4>{0, 2, 1, 3} : std::array<std::size_t, 4>{0, 3, 1, 2};
      const auto transfer = position("transfer/" + r, -(legs[p[0]] + legs[p[1]])), nu_prime = position("nu_prime/" + r, r == "t" ? -legs[3] : -legs[1]);
      const int first = common(p[0], p[1]), second = common(p[2], p[3]);
      sum += 0.5 * load(file, group + "K1/" + r + "/" + spins)(transfer, 2 * (first - 1) + second - 1);
      sum += std::sqrt(0.5) * load(file, group + "K2/" + r + "/" + spins + "/" + text(second, k[p[0]], k[p[1]]))(row, transfer);
      sum += std::sqrt(0.5) * load(file, group + "K2_prime/" + r + "/" + spins + "/" + text(first, k[p[2]], k[p[3]]))(nu_prime, transfer);
    }
    if (with_core) sum += load(file, group + "core/" + std::to_string(w) + "/" + spins + "/" + name)(row, column);
    const auto value = load(file, group + std::to_string(w) + "/" + spins + "/" + name)(row, column);
    size             = std::max(size, std::abs(value));
    EXPECT_LT(std::abs(value - sum), 1e-12 * (1.0 + std::abs(value))) << name;
  }
  EXPECT_GT(size, 0.1);
  EXPECT_EQ(file.exist(group + "core"), with_core);
  if (with_core) { EXPECT_GE(load(file, group + "core/0/" + spins + "/1222").rows(), 5); }
}

// PSFs of up to three and four operators for two z and a few frequencies. The classes in the file add up to the vertex.
TEST_F(Program, LargerPsfs) {
  const auto small = SmallSiam::generic_model(0.4, 0.05, true, 1);
  auto small_2     = small;
  small_2.h[0](1, 1) += 0.1;
  const std::string spins   = "up,up,down,down",
                    options = " --spins uudd --merge per-z --matsubara 2 --matsubara-nu=-1,0 --matsubara-nu-prime 0,2 --matsubara-transfer 0,1 "
                              "--points-per-decade 2 --keldysh-vertex 2 --keldysh-spacing 0.03 --keldysh-transfer=-1,2 --gamma 4 ";
  Complex value             = 0.0; // of the vertex
  for (const int operators : {3, 4}) {
    ASSERT_EQ(run("--request mpvertex_large.request --spins uudd --operators " + std::to_string(operators)), 0) << contents("mpvertex.err");
    const auto large = read_request("mpvertex_large.request");
    EXPECT_EQ(large.size(), operators == 3 ? 168u : 552u);
    write_psf_file("mpvertex_large_2.h5", Solution(small_2).psf_file(large, 0.5));
    auto first = Solution(small).psf_file(large, 1.0), second = first;
    first.entries.resize(100);
    second.entries.erase(second.entries.begin(), second.entries.begin() + 100);
    write_psf_file("mpvertex_large_1a.h5", first);
    write_psf_file("mpvertex_large_1b.h5", second);
    const std::string files = "mpvertex_large_1b.h5 mpvertex_large_2.h5 mpvertex_large_1a.h5";
    ASSERT_EQ(run("--dense-vertex -j 2" + options + files), 0) << contents("mpvertex.err");
    EXPECT_EQ(contents("mpvertex.err"), "");
    const std::string classes = operators == 3 ? "bare + K1 + K2 + K2_prime" : "bare + K1 + K2 + K2_prime + core";
    EXPECT_NE(contents("mpvertex.out").find("Matsubara vertex: " + classes + " for the spins " + spins), std::string::npos)
       << contents("mpvertex.out");
    EXPECT_NE(contents("mpvertex.out").find("Keldysh vertex: " + classes + " for the spins " + spins), std::string::npos) << contents("mpvertex.out");
    const H5Easy::File file("mpvertex.h5", H5Easy::File::ReadOnly);
    EXPECT_EQ(file.getDataSet("/matsubara/vertex/classes").read<std::vector<std::string>>().size(), operators == 3 ? 4u : 5u);
    EXPECT_EQ(file.getDataSet("/keldysh/vertex/classes").read<std::vector<std::string>>().size(), operators == 3 ? 4u : 5u);
    EXPECT_FALSE(file.exist("/matsubara/vertex/K2/t/up,down,down,up"));
    EXPECT_EQ(file.exist("/matsubara/vertex/core"), operators == 4);
    EXPECT_GE(H5Easy::load<std::vector<double>>(file, "/diagnostics/vertex_condition_G").at(0), 1.0);
    // nu = pi T, nu' = 5 pi T, omega = 2 pi T in the channel t
    const auto position = [&file](const std::string &name, const double x) {
      const auto values = H5Easy::load<std::vector<double>>(file, "/matsubara/vertex/" + name);
      const auto it     = std::find_if(values.begin(), values.end(), [x](const double y) { return std::abs(x - y) < 1e-10; });
      EXPECT_NE(it, values.end()) << name << ' ' << x;
      return static_cast<Eigen::Index>(it - values.begin());
    };
    const double unit = H5Easy::load<std::vector<double>>(file, "/matsubara/vertex/unit").at(0);
    const std::array<int, 4> legs{1, -3, 7, -5};
    Complex sum = 0.4;
    for (const std::string r : {"t", "p", "a"}) {
      const int transfer = -(legs[0] + legs[r == "t" ? 1 : r == "p" ? 2 : 3]), nu_prime = r == "t" ? -legs[3] : -legs[1];
      const auto column = position("transfer/" + r, transfer * unit);
      sum += load(file, "/matsubara/vertex/K1/" + r + "/" + spins)(column, 0);
      sum += load(file, "/matsubara/vertex/K2/" + r + "/" + spins)(position("nu", legs[0] * unit), column);
      sum += load(file, "/matsubara/vertex/K2_prime/" + r + "/" + spins)(position("nu_prime/" + r, nu_prime * unit), column);
    }
    if (operators == 4) sum += load(file, "/matsubara/vertex/core/1/" + spins)(1, 1);
    value = load(file, "/matsubara/vertex/1/" + spins)(1, 1);
    EXPECT_LT(std::abs(value - sum), 1e-13);
    check_keldysh_classes(file, spins, 0.4, operators == 4);
  }
  // per-z averages the vertices.
  Complex expected = 0.0;
  for (const auto &m : {small, small_2}) {
    const Solution solution(m);
    expected += 0.5
       * SmallSiam::ExactFunctions(solution, m.T)
            .vertex({SmallSiam::Spin::up, SmallSiam::Spin::up, SmallSiam::Spin::down, SmallSiam::Spin::down}, {1, -3, 7, -5});
  }
  EXPECT_LT(std::abs(value - expected), 1e-10);
  // A smaller level ignores the larger PSFs, and a larger one than in the files or other spins are errors.
  std::filesystem::remove("mpvertex.h5");
  const std::string files = "mpvertex_large_1b.h5 mpvertex_large_2.h5 mpvertex_large_1a.h5";
  ASSERT_EQ(run("--operators 2" + options + files), 0) << contents("mpvertex.err");
  EXPECT_NE(contents("mpvertex.out").find("Matsubara vertex: bare + K1 for"), std::string::npos) << contents("mpvertex.out");
  for (const std::string &wrong : {"--spins uuuu " + files, std::string("--operators 3 --spins uudd mpvertex_1a.h5 mpvertex_1b.h5")}) {
    EXPECT_NE(run(wrong), 0);
    EXPECT_NE(contents("mpvertex.err").find("missing"), std::string::npos) << contents("mpvertex.err");
  }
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
  rejected("--spins uudd,uddd mpvertex_2.h5", "--spins");
  rejected("--spins , mpvertex_2.h5", "--spins");
  rejected("--operators 5 mpvertex_2.h5", "--operators");
  rejected("--matsubara-nu 1,1 mpvertex_2.h5", "--matsubara-nu");
  rejected("--output mpvertex_2.h5 mpvertex_2.h5", "input");
}

} // namespace
