// Keldysh correlators of two, three or four operators from a PSF file with exact energies (mpnrg_poles=true), without broadening, for comparisons
// with other calculations.
//
//     keldysh_correlators PSF.h5 GAMMA OPERATOR... < FREQUENCIES
//
// The operators have the names in the PSF file, which must contain the PSFs for all orders of them. Each line of the input has the frequencies of
// all operators but the last, whose frequency is minus their sum. In a retarded kernel the frequency of the operator with the largest time has the
// imaginary part (l-1) GAMMA and each other one -GAMMA (arXiv:2101.00707, Eqs. (49), (52) and (67)). The output has one line for each line of the
// input: the real and imaginary parts of the components 1...1, 1...12, ..., 2...2. Disconnected parts are included.

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../tools/nrg-mpvertex/multipoint_keldysh.hpp"

int main(const int argc, char *argv[]) try {
  using namespace NRG::Mpvertex;
  if (argc < 5 || argc > 7) throw std::invalid_argument("arguments: PSF.h5 GAMMA and two to four OPERATORs < FREQUENCIES");
  const auto file    = NRG::mpnrg::read_psf_file(argv[1]);
  const double gamma = std::stod(argv[2]);
  if (file.binned || !(gamma > 0.0)) throw std::invalid_argument("exact energies and GAMMA > 0 are required");
  Correlator correlator;
  for (int i = 3; i < argc; i++) {
    const auto op =
       std::find_if(file.operators.begin(), file.operators.end(), [name = std::string(argv[i])](const auto &o) { return o.name == name; });
    if (op == file.operators.end()) throw std::invalid_argument(std::string("unknown operator ") + argv[i]);
    correlator.push_back({op->name, op->odd});
  }
  std::vector<std::vector<double>> omega;
  for (std::string line; std::getline(std::cin, line);) {
    std::istringstream fields(line);
    std::vector<double> w;
    for (double x = 0.0; fields >> x;) w.push_back(x);
    if (w.empty()) continue;
    if (w.size() + 1 != correlator.size()) throw std::invalid_argument("a line has a wrong number of frequencies");
    w.push_back(0.0); // not used
    omega.push_back(w);
  }
  const auto psf = [&file](const OperatorNames &names) {
    const auto entry = std::find_if(file.entries.begin(), file.entries.end(), [&names](const auto &e) { return e.operators == names; });
    if (entry == file.entries.end()) throw std::runtime_error("The PSF of an order of the operators is missing.");
    return *entry;
  };
  const auto result = keldysh_correlator(correlator, psf, omega, gamma);
  for (std::size_t i = 0; i < omega.size(); i++) {
    for (const auto &component : result) std::cout << std::setprecision(17) << component[i].real() << " " << component[i].imag() << " ";
    std::cout << "\n";
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << "keldysh_correlators: " << e.what() << std::endl;
  return 1;
}
