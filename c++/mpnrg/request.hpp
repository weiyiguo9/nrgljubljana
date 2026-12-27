// List of the partial spectral functions to be calculated: a text file with the names of the operators of one PSF per line,
// in the order of the trace, separated by white space. The character # starts a comment. Names: operator_names.hpp.

#ifndef _mpnrg_request_hpp_
#define _mpnrg_request_hpp_

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <range/v3/all.hpp>

#include "operator_names.hpp"

namespace NRG::mpnrg {

using OperatorTuple = std::vector<OperatorId>; // O_1, ..., O_l

inline constexpr std::size_t max_implemented_operators = 2;

// Returns the requested tuples in the order of the file, each of them once. 'source' is the name used in error messages.
[[nodiscard]] inline std::vector<OperatorTuple> parse_requests(std::istream &in, const std::string &source) {
  const auto known = adjoint_names();
  std::vector<OperatorTuple> requests;
  std::size_t number = 0;
  for (std::string line; std::getline(in, line);) {
    const auto fail = [&source, nr = ++number](const std::string &what) { throw std::invalid_argument(fmt::format("{}, line {}: {}", source, nr, what)); };
    std::istringstream words(line.substr(0, line.find('#')));
    OperatorTuple names;
    for (std::string name; words >> name;) {
      if (!known.contains(name)) fail(fmt::format("unknown operator {}. The operators are {}.", name, fmt::join(known | ranges::views::keys | ranges::to_vector, ", ")));
      names.push_back(name);
    }
    if (names.empty()) continue;
    if (names.size() > 4) fail(fmt::format("{} operators; a partial spectral function has at most four.", names.size()));
    if (names.size() > max_implemented_operators)
      fail(fmt::format("partial spectral functions of {} operators are not implemented yet, only those of one and two operators.", names.size()));
    if (std::find(requests.begin(), requests.end(), names) == requests.end()) requests.push_back(names);
  }
  if (in.bad()) throw std::runtime_error(fmt::format("Error reading {}", source));
  if (requests.empty()) throw std::invalid_argument(fmt::format("{} does not contain any request.", source));
  return requests;
}

[[nodiscard]] inline std::vector<OperatorTuple> read_requests(const std::string &filename) {
  std::ifstream in(filename);
  if (!in) throw std::runtime_error(fmt::format("Can't open {}, the list of partial spectral functions given by mpnrg_request", filename));
  return parse_requests(in, filename);
}

} // namespace NRG::mpnrg

#endif
