// nrg-mpvertex - self-energy and four-point vertex from partial spectral functions (PSFs)

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <ranges>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include <getopt.h>

#include <common/version.hpp>

#include "../common/diagnostics.hpp"
#include "../common/parallel.hpp"
#include "four_point.hpp"
#include "four_point_keldysh.hpp"
#include "output.hpp"

namespace {

using namespace NRG::Mpvertex;

constexpr const char *usage = R"(Usage: nrg-mpvertex [options] FILE...
       nrg-mpvertex --request FILE

Merges PSF files written by nrg with mpnrg=psf, for one or several z, and writes correlators, self-energies and the classes of
the four-point vertex to an HDF5 file. PSFs of two operators give the vertex up to the order U^2 (the bare vertex and K_1),
those of three operators K_2 and K_2', and those of four operators the core and thus the complete vertex.

 --request FILE           write the list of the required PSFs and exit
 --operators N            use PSFs of up to N = 2, 3 or 4 operators (with --request 2, otherwise the largest number in the files)
 --spins L                spin components of the vertex, comma-separated list of uudd, uddu, dduu, duud, uuuu and dddd (u = up,
                          d = down) for the legs 1 to 4, or all. It must be the same with --request. (all)
 -o, --output FILE        output file (mpvertex.h5)
 --formalism NAME         matsubara, keldysh or both (both)
 --merge NAME             averaged: average the correlators over z before the self-energy is estimated; per-z: average the
                          self-energies (averaged)
Matsubara frequencies
 --matsubara N            number of positive fermionic frequencies (64)
 --matsubara-vertex N     number of positive frequencies nu and nu' of the vertex, 0 to omit it (16)
 --matsubara-nu L         only the frequencies nu, nu' = (2n+1) pi T of the vertex with the integers n in the comma-separated list
 --matsubara-nu-prime L   the same for nu' alone
 --matsubara-transfer L   transfer frequencies omega = 2 m pi T of the vertex, comma-separated list of m (0)
Real frequencies
 --omega-min E, --omega-max E, --points-per-decade N
                          symmetric logarithmic mesh, and zero (T/10, 2, 20)
 --mesh FILE              read the mesh from the first column of FILE instead
 --broadening NAME        log-gaussian or lorentzian (log-gaussian)
 --sigma S                width relative to the energy of the peak (0.3)
 --gamma G                width G*T of the Fermi kernel or added to the Lorentzian width (0.5)
 --keldysh-vertex N       number of positive frequencies nu and nu' of the vertex, 0 to omit it (20)
 --keldysh-spacing E      spacing of nu and nu' (T/2)
 --keldysh-transfer L     transfer frequencies omega of the vertex in units of the spacing (0)
Other options
 --channel NAME           parametrization of the vertex by (nu, nu', omega): t, p or a (t)
 --dense-vertex           write also the sum of the terms of the vertex for all nu, nu', omega, spins and Keldysh components
 --sum-rule-tolerance X   largest accepted violation of the anticommutators of d and q (1e-6)
 -j, --jobs N             number of threads (OMP_NUM_THREADS, or 1)
 -v, -vv                  print the settings to standard error
 -h, --help               print this help and exit
 -V, --version            print the version and exit
)";

template<typename T> T parse_number(const std::string &text, const std::string &option) {
  T value{};
  if constexpr (std::is_integral_v<T>) {
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) throw std::invalid_argument(option + " needs an integer, not '" + text + "'");
  } else {
    char *end = nullptr;
    value     = std::strtod(text.c_str(), &end);
    if (text.empty() || *end != '\0' || !std::isfinite(value)) throw std::invalid_argument(option + " needs a number, not '" + text + "'");
  }
  return value;
}

double positive(const std::string &text, const std::string &option) {
  const auto value = parse_number<double>(text, option);
  if (!(value > 0.0)) throw std::invalid_argument(option + " must be positive");
  return value;
}

int count(const std::string &text, const std::string &option, const int smallest) {
  const auto value = parse_number<int>(text, option);
  constexpr int largest = 100000; // products with small integers do not overflow
  if (value < smallest || value > largest) throw std::invalid_argument(fmt::format("{} must be between {} and {}", option, smallest, largest));
  return value;
}

std::vector<int> integer_list(const std::string &text, const std::string &option) {
  std::vector<int> result;
  std::size_t begin = 0;
  while (true) {
    const auto end   = text.find(',', begin);
    const auto value = count(text.substr(begin, end == std::string::npos ? end : end - begin), option, -100000);
    if (std::find(result.begin(), result.end(), value) != result.end()) throw std::invalid_argument(option + " lists a frequency twice");
    result.push_back(value);
    if (end == std::string::npos) return result;
    begin = end + 1;
  }
}

std::vector<int> increasing(std::vector<int> values) {
  std::sort(values.begin(), values.end());
  return values;
}

Components component_list(const std::string &text) {
  if (text == "all") return all_components;
  Components result;
  std::istringstream list(text + ",");
  for (std::string name; std::getline(list, name, ',');) {
    const auto it = std::find_if(spin_configurations.begin(), spin_configurations.end(), [&name](const auto &spins) { return short_name(spins) == name; });
    if (it == spin_configurations.end())
      throw std::invalid_argument("--spins needs all, or a list of uudd, uddu, dduu, duud, uuuu and dddd, not '" + text + "'");
    result.push_back(static_cast<std::size_t>(it - spin_configurations.begin()));
  }
  std::sort(result.begin(), result.end());
  result.erase(std::unique(result.begin(), result.end()), result.end());
  return result;
}

std::vector<double> read_mesh(const std::string &path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("Cannot read " + path);
  std::vector<double> mesh;
  for (std::string line; std::getline(file, line);) {
    std::istringstream fields(line.substr(0, line.find('#')));
    std::string field;
    if (!(fields >> field)) continue;
    mesh.push_back(parse_number<double>(field, path));
    if (mesh.size() > 1 && !(mesh.back() > mesh[mesh.size() - 2])) throw std::runtime_error(path + ": the frequencies must increase");
  }
  if (mesh.empty()) throw std::runtime_error(path + " has no frequencies");
  return mesh;
}

struct Arguments {
  std::vector<std::string> files;
  std::string request, output = "mpvertex.h5", mesh_file;
  bool help = false, dense_vertex = false, matsubara = true, keldysh = true;
  int verbosity = 0;
  Options options;
  std::vector<int> matsubara_nu, matsubara_nu_prime; // empty: -matsubara_vertex...matsubara_vertex-1, and as for nu
  int operators = 0; // 0: from the input
  int matsubara_points = 64, matsubara_vertex = 16, keldysh_vertex = 20, per_decade = 20;
  std::vector<int> matsubara_transfer{0}, keldysh_transfer{0};
  double omega_min = 0.0, omega_max = 2.0, spacing = 0.0; // 0: derived from T
  Broadening broadening{Broadening::Kernel::log_gaussian, 0.3, 0.5}; // gamma in units of T until T is known
  Channel channel = Channel::t;
};

Arguments parse(const int argc, char *argv[]) {
  enum Key { request = 256, formalism, merge, matsubara, matsubara_vertex, matsubara_transfer, omega_min, omega_max, per_decade, mesh, broadening,
             sigma, gamma, keldysh_vertex, keldysh_spacing, keldysh_transfer, channel, tolerance, dense_vertex,
             spins, matsubara_nu, matsubara_nu_prime, operators };
  const option long_options[] = {
    {"request", required_argument, nullptr, request},
    {"output", required_argument, nullptr, 'o'},
    {"formalism", required_argument, nullptr, formalism},
    {"merge", required_argument, nullptr, merge},
    {"matsubara", required_argument, nullptr, matsubara},
    {"matsubara-vertex", required_argument, nullptr, matsubara_vertex},
    {"matsubara-transfer", required_argument, nullptr, matsubara_transfer},
    {"matsubara-nu", required_argument, nullptr, matsubara_nu},
    {"matsubara-nu-prime", required_argument, nullptr, matsubara_nu_prime},
    {"operators", required_argument, nullptr, operators},
    {"spins", required_argument, nullptr, spins},
    {"omega-min", required_argument, nullptr, omega_min},
    {"omega-max", required_argument, nullptr, omega_max},
    {"points-per-decade", required_argument, nullptr, per_decade},
    {"mesh", required_argument, nullptr, mesh},
    {"broadening", required_argument, nullptr, broadening},
    {"sigma", required_argument, nullptr, sigma},
    {"gamma", required_argument, nullptr, gamma},
    {"keldysh-vertex", required_argument, nullptr, keldysh_vertex},
    {"keldysh-spacing", required_argument, nullptr, keldysh_spacing},
    {"keldysh-transfer", required_argument, nullptr, keldysh_transfer},
    {"channel", required_argument, nullptr, channel},
    {"dense-vertex", no_argument, nullptr, dense_vertex},
    {"sum-rule-tolerance", required_argument, nullptr, tolerance},
    {"jobs", required_argument, nullptr, 'j'},
    {"help", no_argument, nullptr, 'h'},
    {nullptr, 0, nullptr, 0},
  };
  Arguments a;
  if (const char *threads = std::getenv("OMP_NUM_THREADS")) a.options.jobs = NRG::Tools::parse_worker_count(threads, "OMP_NUM_THREADS");
  const auto choose = [](const std::string &value, const std::string &option, const std::vector<std::string> &names) {
    const auto it = std::find(names.begin(), names.end(), value);
    if (it == names.end()) throw std::invalid_argument(fmt::format("{} must be one of {}, not '{}'", option, fmt::join(names, ", "), value));
    return it - names.begin();
  };
  int key = 0;
  while ((key = getopt_long(argc, argv, "hvo:j:", long_options, nullptr)) != -1) {
    const std::string value = optarg != nullptr ? optarg : "";
    switch (key) {
      case 'h': a.help = true; return a;
      case 'v': a.verbosity++; break;
      case 'o': a.output = value; break;
      case 'j': a.options.jobs = NRG::Tools::parse_worker_count(value, "--jobs"); break;
      case request: a.request = value; break;
      case formalism: {
        const auto choice = choose(value, "--formalism", {"both", "matsubara", "keldysh"});
        a.matsubara = choice != 2;
        a.keldysh   = choice != 1;
        break;
      }
      case merge: a.options.merge = choose(value, "--merge", {"averaged", "per-z"}) == 0 ? Merge::averaged : Merge::per_z; break;
      case matsubara: a.matsubara_points = count(value, "--matsubara", 1); break;
      case matsubara_vertex: a.matsubara_vertex = count(value, "--matsubara-vertex", 0); break;
      case matsubara_transfer: a.matsubara_transfer = integer_list(value, "--matsubara-transfer"); break;
      case matsubara_nu: a.matsubara_nu = increasing(integer_list(value, "--matsubara-nu")); break;
      case matsubara_nu_prime: a.matsubara_nu_prime = increasing(integer_list(value, "--matsubara-nu-prime")); break;
      case operators: a.operators = smallest_rank + static_cast<int>(choose(value, "--operators", {"2", "3", "4"})); break;
      case spins: a.options.components = component_list(value); break;
      case omega_min: a.omega_min = positive(value, "--omega-min"); break;
      case omega_max: a.omega_max = positive(value, "--omega-max"); break;
      case per_decade: a.per_decade = count(value, "--points-per-decade", 1); break;
      case mesh: a.mesh_file = value; break;
      case broadening:
        a.broadening.kernel =
          choose(value, "--broadening", {"log-gaussian", "lorentzian"}) == 0 ? Broadening::Kernel::log_gaussian : Broadening::Kernel::lorentzian;
        break;
      case sigma: a.broadening.sigma = positive(value, "--sigma"); break;
      case gamma: a.broadening.gamma = positive(value, "--gamma"); break;
      case keldysh_vertex: a.keldysh_vertex = count(value, "--keldysh-vertex", 0); break;
      case keldysh_spacing: a.spacing = positive(value, "--keldysh-spacing"); break;
      case keldysh_transfer: a.keldysh_transfer = integer_list(value, "--keldysh-transfer"); break;
      case channel: a.channel = all_channels.at(static_cast<std::size_t>(choose(value, "--channel", {"t", "p", "a"}))); break;
      case dense_vertex: a.dense_vertex = true; break;
      case tolerance: a.options.sum_rule_tolerance = positive(value, "--sum-rule-tolerance"); break;
      default: throw std::invalid_argument("unknown or incomplete option, see nrg-mpvertex --help");
    }
  }
  for (int i = optind; i < argc; i++) a.files.emplace_back(argv[i]);
  if (a.request.empty() == a.files.empty()) throw std::invalid_argument("give either PSF files or --request FILE, see nrg-mpvertex --help");
  return a;
}

void report_condition(const FormalismResult &result, const std::string &label) {
  // Relative errors of NRG weights are rarely below 1e-3, so larger factors than this leave no significant digits.
  constexpr double limit = 1e3;
  for (std::size_t s = 0; s < result.spins.size(); s++) {
    const auto &spin  = result.spins[s];
    const auto report = [&result, &label, name = spin_name(both_spins[s])](const std::vector<double> &condition, const std::string &quantity) {
      const auto worst = std::max_element(condition.begin(), condition.end());
      const auto bad   = std::count_if(condition.begin(), condition.end(), [](const double c) { return !(c <= limit); });
      if (bad > 0)
        std::cerr << fmt::format("nrg-mpvertex: warning: {}, spin {}: {} is ill-conditioned at {} of {} frequencies, up to {:.3g} at {:.6g}\n", label,
                                 name, quantity, bad, condition.size(), *worst, result.fermionic[static_cast<std::size_t>(worst - condition.begin())]);
    };
    report(spin.condition_G, "G");
    report(spin.condition_symmetric, "Sigma_S");
  }
}

// Calls use(reader) for a PSF file. The messages of exceptions begin with the name of the file.
template<typename F> void with_file(const std::string &name, F &&use) {
  try {
    use(NRG::mpnrg::PsfReader(name));
  } catch (const std::exception &e) {
    const std::string message = e.what();
    throw std::runtime_error(message.starts_with(name) ? message : name + ": " + message);
  }
}

// The PSFs of three and more operators that a calculation with up to 'rank' operators needs. One of them is in memory at a time.
PsfSource source_of(const PsfSet &set, const int rank, const Components &components) {
  const auto required = required_psfs(rank, components);
  return [&set, needed = std::set<OperatorNames>(required.begin(), required.end())](const auto &use) {
    std::map<std::string, std::map<std::size_t, std::pair<double, const LargePsf *>>> files; // entries of each file
    for (const auto &twist : set.twists)
      for (const auto &[names, psf] : twist.large_entries)
        if (needed.contains(names)) files[psf.file].emplace(psf.position, std::pair{twist.z, &psf});
    for (const auto &[name, entries] : files)
      with_file(name, [&entries, &use](const NRG::mpnrg::PsfReader &reader) {
        for (const auto &item : entries | std::views::values) use(item.first, read_large_entry(reader, *item.second));
      });
  };
}

void report_condition_of_vertex(const FormalismResult &result, const std::string &label) {
  constexpr double limit = 1e3; // as above
  if (!(result.condition_G <= limit))
    std::cerr << fmt::format("nrg-mpvertex: warning: {}: G is ill-conditioned at the frequency of a leg of the vertex, {:.3g}\n", label,
                             result.condition_G);
  std::size_t bad = 0, all = 0;
  double worst = 0.0;
  for (std::size_t w = 0; w < result.mesh.transfer.size(); w++) {
    const VertexSlice slice(result, w);
    for (const auto c : result.components) {
      const auto condition = slice.condition(c);
      for (::Eigen::Index i = 0; i < condition.size(); i++) {
        all++;
        if (!(condition(i) <= limit)) bad++;
        if (!(condition(i) <= worst)) worst = condition(i);
      }
    }
  }
  if (bad > 0)
    std::cerr << fmt::format("nrg-mpvertex: warning: {}: the vertex is ill-conditioned at {} of {} points, up to {:.3g}\n", label, bad, all, worst);
}

void run(Arguments a) {
  if (!a.request.empty()) {
    write_request(a.request, a.operators == 0 ? smallest_rank : a.operators, a.options.components);
    return;
  }
  PsfMerger merger;
  for (const auto &name : a.files) {
    // Otherwise the result would replace its input.
    if (std::filesystem::exists(a.output) && std::filesystem::exists(name) && std::filesystem::equivalent(a.output, name))
      throw std::invalid_argument("The output file " + a.output + " is also an input file.");
    with_file(name, [&merger, &name](const NRG::mpnrg::PsfReader &reader) { merger.add(name, reader); });
  }
  const auto set = merger.finish();
  if (a.operators == 0) a.operators = std::clamp(rank(set), smallest_rank, largest_rank);
  require_psfs(set, required_psfs(a.operators, a.options.components));
  const Spectra spectra(set, a.options);
  const double T = spectra.T();
  if (a.omega_min == 0.0) a.omega_min = T / 10.0;
  if (a.spacing == 0.0) a.spacing = T / 2.0;
  a.broadening.gamma *= T;

  OutputContents contents;
  contents.inputs       = a.files;
  contents.dense_vertex = a.dense_vertex;
  const auto setting = [&contents](const std::string &key, const auto &value) { contents.settings.emplace_back(key, fmt::format("{}", value)); };
  setting("merge", a.options.merge == Merge::averaged ? "averaged" : "per-z");
  setting("sum_rule_tolerance", a.options.sum_rule_tolerance);
  std::vector<std::string> spins;
  for (const auto c : a.options.components) spins.push_back(short_name(spin_configurations[c]));
  setting("operators", a.operators);
  setting("spins", fmt::format("{}", fmt::join(spins, ",")));
  if (a.keldysh) {
    setting("broadening", a.broadening.kernel == Broadening::Kernel::log_gaussian ? "log-gaussian" : "lorentzian");
    setting("sigma", a.broadening.sigma);
    setting("gamma", a.broadening.gamma);
  }
  if (a.verbosity > 0) {
    NRG::Tools::ConfigurationReport report("nrg-mpvertex");
    report.value("inputs", fmt::format("{}", fmt::join(a.files, " ")));
    std::vector<double> z;
    for (const auto &twist : set.twists) z.push_back(twist.z);
    report.value("z", fmt::format("{}", fmt::join(z, " ")));
    report.value("T", T);
    report.value("U", spectra.U());
    for (const auto &[key, value] : contents.settings) report.value(key, value);
    if (a.keldysh && a.mesh_file.empty()) report.value("omega_min", a.omega_min);
    if (a.keldysh) report.value("keldysh_spacing", a.spacing);
    report.value("jobs", a.options.jobs);
    report.value("output", a.output);
    report.write(std::cerr);
  }
  if (!equally_spaced(set.twists)) std::cerr << "nrg-mpvertex: warning: the values of z are not equally spaced, but have equal weights\n";
  const auto &d = spectra.diagnostics();
  if (d.clamped_weight > 1e-3)
    std::cerr << fmt::format("nrg-mpvertex: warning: a fraction {:.3g} of a PSF lies beyond the largest grid point\n", d.clamped_weight);
  if (d.negative_static_weight > 1e-6)
    std::cerr << fmt::format("nrg-mpvertex: warning: after subtraction of the disconnected part, a weight at zero energy is negative, {:.3g} of the "
                             "disconnected part. K1 at zero transfer frequency is not reliable.\n", d.negative_static_weight);

  if (a.matsubara) {
    const auto nu       = a.matsubara_nu.empty() ? symmetric_range(a.matsubara_vertex) : a.matsubara_nu;
    const auto nu_prime = a.matsubara_nu_prime.empty() ? nu : a.matsubara_nu_prime;
    contents.matsubara  = evaluate_matsubara(spectra, a.matsubara_points, matsubara_vertex_mesh(T, nu, nu_prime, a.matsubara_transfer, a.channel));
    report_condition(*contents.matsubara, "Matsubara");
    if (a.operators > 2 && contents.matsubara->has_vertex()) {
      add_four_point_classes(*contents.matsubara, set, spectra, source_of(set, a.operators, a.options.components), a.operators);
      report_condition_of_vertex(*contents.matsubara, "Matsubara");
    }
  }
  if (a.keldysh) {
    const auto mesh  = a.mesh_file.empty() ? logarithmic_mesh(a.omega_min, a.omega_max, a.per_decade) : read_mesh(a.mesh_file);
    contents.keldysh = evaluate_keldysh(spectra, mesh, a.broadening, a.keldysh_vertex, a.spacing, a.keldysh_transfer, a.channel);
    report_condition(*contents.keldysh, "Keldysh");
    if (a.operators > 2 && contents.keldysh->has_vertex()) {
      add_four_point_classes(*contents.keldysh, set, spectra, source_of(set, a.operators, a.options.components), a.operators, a.broadening);
      report_condition_of_vertex(*contents.keldysh, "Keldysh");
    }
  }
  write_output(a.output, set, spectra, contents);
  std::cout << fmt::format("nrg-mpvertex: {} value{} of z, sum rules fulfilled to {:.3g}, output in {}\n", set.twists.size(),
                           set.twists.size() == 1 ? "" : "s", d.sum_rule_residual, a.output);
  for (const auto &[name, result] : {std::pair{"Matsubara", &contents.matsubara}, std::pair{"Keldysh", &contents.keldysh}})
    if (*result && (*result)->has_vertex())
      std::cout << fmt::format("nrg-mpvertex: {} vertex: {} for the spins {}\n", name, fmt::join(vertex_classes(**result), " + "),
                               fmt::join(component_names(**result), " "));
}

} // namespace

int main(int argc, char *argv[]) {
  if (NRG::Tools::report_version_if_requested(argc, argv, "nrg-mpvertex")) return EXIT_SUCCESS;
  try {
    auto arguments = parse(argc, argv);
    if (arguments.help)
      std::cout << usage;
    else
      run(std::move(arguments));
    return EXIT_SUCCESS;
  } catch (const std::exception &e) {
    std::cerr << "nrg-mpvertex: error: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }
}
