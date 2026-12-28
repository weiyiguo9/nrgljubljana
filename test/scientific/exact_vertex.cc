// Vertex of a short Wilson chain from exact diagonalization, for validate_mpnrg_vertex.py.
//
//     exact_vertex T U EPS B V [HOPPING ...] < FREQUENCIES
//
// H = EPS n + B (n_up - n_down)/2 + U n_up n_down + V (d^dag f_0 + h.c.) + sum_i HOPPING_i (f_i^dag f_(i+1) + h.c.). Each line of the input
// has the frequencies n_1, ..., n_4 of the legs in units of pi T, followed by their spins as four letters u or d. The output has one line
// for each: real and imaginary part of the vertex.

#include <array>
#include <complex>
#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../unit/mpvertex/exact_vertex.hpp"

int main(const int argc, char *argv[]) try {
  if (argc < 6) throw std::invalid_argument("arguments: T U EPS B V [HOPPING ...] < FREQUENCIES");
  std::vector<double> x;
  for (int i = 1; i < argc; i++) x.push_back(std::stod(argv[i]));
  SmallSiam::Model model{{}, x[1], x[0]};
  const std::vector<double> hopping(x.begin() + 4, x.end());
  const auto levels = static_cast<Eigen::Index>(hopping.size()) + 1;
  for (const int s : {0, 1}) {
    SmallSiam::Matrix h = SmallSiam::Matrix::Zero(levels, levels);
    h(0, 0)             = x[2] + (s == 0 ? 0.5 : -0.5) * x[3];
    for (Eigen::Index i = 0; i + 1 < levels; i++) h(i, i + 1) = h(i + 1, i) = hopping[static_cast<std::size_t>(i)];
    model.h[static_cast<std::size_t>(s)] = h;
  }
  const SmallSiam::Solution solution(model);
  const SmallSiam::ExactFunctions exact(solution, model.T);
  std::array<int, 4> n{};
  std::string spins;
  while (std::cin >> n[0] >> n[1] >> n[2] >> n[3] >> spins) {
    if (spins.size() != 4 || spins.find_first_not_of("ud") != std::string::npos) throw std::invalid_argument("four spins u or d are required");
    std::array<SmallSiam::Spin, 4> spin{};
    for (std::size_t i = 0; i < 4; i++) spin[i] = spins[i] == 'u' ? SmallSiam::Spin::up : SmallSiam::Spin::down;
    const auto value = exact.vertex(spin, n);
    std::cout << std::setprecision(17) << value.real() << " " << value.imag() << std::endl;
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "exact_vertex: " << e.what() << std::endl;
  return 1;
}
