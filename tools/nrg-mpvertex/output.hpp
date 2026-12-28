// output.hpp - HDF5 output of nrg-mpvertex, documented in docs/docs/hdf5-output.md

#ifndef _nrg_mpvertex_output_hpp_
#define _nrg_mpvertex_output_hpp_

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include <h5.hpp>

#include "evaluation.hpp"

namespace NRG::Mpvertex {

inline constexpr int output_schema_version = 2;

using Settings = std::vector<std::pair<std::string, std::string>>;

struct OutputContents {
  Settings settings; // options of the calculation
  std::vector<std::string> inputs;
  std::optional<FormalismResult> matsubara, keldysh;
  bool dense_vertex = false; // write also the sum of the terms of the vertex for all nu, nu' and omega
};

// Names of the classes that are contained in the vertex, and of its spin components.
[[nodiscard]] inline std::vector<std::string> vertex_classes(const FormalismResult &result) {
  std::vector<std::string> names{"bare", "K1"};
  if (result.rank >= 3) names.insert(names.end(), {"K2", "K2_prime"});
  if (result.rank >= 4) names.emplace_back("core");
  return names;
}
[[nodiscard]] inline std::vector<std::string> component_names(const FormalismResult &result) {
  std::vector<std::string> names;
  for (const auto c : result.components) names.push_back(configuration_name(spin_configurations[c]));
  return names;
}

namespace detail {

// Rows: frequencies. Columns: the elements of the blocks, for 2x2 in the order 11, 12, 21, 22.
inline void dump_blocks(H5Easy::File &file, const std::string &path, const std::vector<Block> &blocks) {
  const ::Eigen::Index columns = blocks.empty() ? 1 : blocks.front().size();
  ::Eigen::MatrixXcd table(static_cast<::Eigen::Index>(blocks.size()), columns);
  for (std::size_t i = 0; i < blocks.size(); i++) {
    const auto &block = blocks[i];
    for (::Eigen::Index row = 0; row < block.rows(); row++)
      for (::Eigen::Index column = 0; column < block.cols(); column++)
        table(static_cast<::Eigen::Index>(i), row * block.cols() + column) = block(row, column);
  }
  h5_dump_matrix(file, path, table);
}

// One matrix, or a group with one matrix for each combination of the 'indices' Keldysh indices, e.g. "121".
inline void dump_class(H5Easy::File &file, const std::string &path, const ClassTable &table, const std::size_t indices) {
  if (table.components.empty()) h5_dump_matrix(file, path, table.value);
  for (std::size_t c = 0; c < table.components.size(); c++) {
    std::string name;
    for (std::size_t i = 0; i < indices; i++) name += ((c >> (indices - 1 - i)) & 1) == 0 ? '1' : '2';
    h5_dump_matrix(file, path + "/" + name, table.components[c]);
  }
}

inline void dump_formalism(H5Easy::File &file, const std::string &group, const FormalismResult &result, const bool dense_vertex) {
  h5_dump_vector(file, group + "/fermionic", result.fermionic);
  h5_dump_vector(file, group + "/bosonic", result.bosonic);
  for (std::size_t s = 0; s < result.spins.size(); s++) {
    const auto &spin = result.spins[s];
    const auto path  = group + "/" + spin_name(both_spins[s]) + "/";
    dump_blocks(file, path + "G", spin.G);
    dump_blocks(file, path + "F_L", spin.F_L);
    dump_blocks(file, path + "F_R", spin.F_R);
    dump_blocks(file, path + "I", spin.I);
    dump_blocks(file, path + "Sigma_S", spin.symmetric);
    dump_blocks(file, path + "Sigma_L", spin.left);
    dump_blocks(file, path + "Sigma_R", spin.right);
    h5_dump_vector(file, path + "condition_G", spin.condition_G);
    h5_dump_vector(file, path + "condition_Sigma_S", spin.condition_symmetric);
  }
  for (const auto &[key, blocks] : result.k1)
    dump_blocks(file, fmt::format("{}/K1/{}/{}", group, channel_name(key.first), configuration_name(spin_configurations[key.second])), blocks);
  if (!result.has_vertex()) return;
  const auto &mesh = result.mesh;
  const auto scaled = [unit = mesh.unit](const std::vector<int> &values) {
    std::vector<double> frequencies;
    for (const int value : values) frequencies.push_back(value * unit);
    return frequencies;
  };
  file.createDataSet(group + "/vertex/classes", vertex_classes(result));
  file.createDataSet(group + "/vertex/spins", component_names(result));
  H5Easy::dump(file, group + "/vertex/channel", channel_name(mesh.channel));
  h5_dump_scalar(file, group + "/vertex/unit", mesh.unit);
  h5_dump_vector(file, group + "/vertex/nu", scaled(mesh.fermionic));
  h5_dump_vector(file, group + "/vertex/nu_prime/" + channel_name(mesh.channel), scaled(mesh.fermionic_prime));
  h5_dump_vector(file, group + "/vertex/omega", scaled(mesh.transfer));
  for (const auto channel : all_channels)
    h5_dump_vector(file, group + "/vertex/transfer/" + channel_name(channel), scaled(result.transfer[static_cast<std::size_t>(channel)]));
  for (const auto c : result.components)
    h5_dump_scalar(file, group + "/vertex/bare/" + configuration_name(spin_configurations[c]), bare_vertex(spin_configurations[c], result.U));
  for (const auto &[key, blocks] : result.vertex_k1)
    dump_blocks(file, fmt::format("{}/vertex/K1/{}/{}", group, channel_name(key.first), configuration_name(spin_configurations[key.second])), blocks);
  if (result.rank >= 3)
    for (const auto r : all_channels)
      if (r != mesh.channel)
        h5_dump_vector(file, group + "/vertex/nu_prime/" + channel_name(r), scaled(result.nu_prime[static_cast<std::size_t>(r)]));
  for (const auto &[key, tables] : result.k2)
    for (const std::size_t primed : {0, 1})
      dump_class(file,
                 fmt::format("{}/vertex/{}/{}/{}", group, primed == 1 ? "K2_prime" : "K2", channel_name(key.first),
                             configuration_name(spin_configurations[key.second])),
                 tables[primed], 3);
  for (std::size_t w = 0; w < result.core.size(); w++) {
    const VertexSlice slice(result, w);
    for (const auto &[c, table] : result.core[w]) {
      const auto name = fmt::format("{}/{}", w, configuration_name(spin_configurations[c]));
      dump_class(file, group + "/vertex/core/" + name, table, 4);
      h5_dump_matrix(file, group + "/vertex/condition/" + name, slice.condition(c));
    }
  }
  if (!dense_vertex) return;
  // One matrix at a time is in memory.
  for (std::size_t w = 0; w < mesh.transfer.size(); w++) {
    const VertexSlice slice(result, w);
    for (const auto c : result.components)
      for (const auto &k : vertex_components(result.keldysh))
        h5_dump_matrix(file, fmt::format("{}/vertex/{}/{}{}", group, w, configuration_name(spin_configurations[c]), result.keldysh ? "/" + component_name(k) : ""),
                       slice(c, k));
  }
}

} // namespace detail

// The file appears under its name only when it is complete.
inline void write_output(const std::filesystem::path &path, const PsfSet &set, const Spectra &spectra, const OutputContents &contents) {
  auto partial = path;
  partial += ".partial";
  {
    H5Easy::File file(partial.string(), H5Easy::File::Overwrite);
    h5_dump_scalar(file, "/meta/schema_version", output_schema_version);
    h5_dump_scalar(file, "/meta/T", set.header.T);
    h5_dump_scalar(file, "/meta/U", set.header.U);
    h5_dump_scalar(file, "/meta/Lambda", set.header.Lambda);
    std::vector<double> z;
    for (const auto &twist : set.twists) z.push_back(twist.z);
    h5_dump_vector(file, "/meta/z", z);
    H5Easy::dump(file, "/meta/interaction", set.header.interaction);
    H5Easy::dump(file, "/meta/representation", std::string(set.header.binned ? "binned" : "poles"));
    file.createDataSet("/meta/inputs", contents.inputs);
    for (const auto &[key, value] : contents.settings) H5Easy::dump(file, "/meta/settings/" + key, value);
    const auto &d = spectra.diagnostics();
    h5_dump_scalar(file, "/diagnostics/sum_rule_residual", d.sum_rule_residual);
    h5_dump_scalar(file, "/diagnostics/detailed_balance_residual", d.detailed_balance_residual);
    h5_dump_scalar(file, "/diagnostics/clamped_weight", d.clamped_weight);
    h5_dump_scalar(file, "/diagnostics/negative_static_weight", d.negative_static_weight);
    const auto &any = contents.matsubara ? contents.matsubara : contents.keldysh;
    if (any)
      for (std::size_t s = 0; s < both_spins.size(); s++) {
        const auto H = any->spins[s].hartree;
        h5_dump_scalar(file, "/hartree/" + spin_name(both_spins[s]), H.real());
      }
    if (contents.matsubara && contents.matsubara->rank > 2) h5_dump_scalar(file, "/diagnostics/vertex_condition_G", contents.matsubara->condition_G);
    if (contents.keldysh && contents.keldysh->rank > 2)
      h5_dump_scalar(file, "/diagnostics/keldysh_vertex_condition_G", contents.keldysh->condition_G);
    if (contents.matsubara) detail::dump_formalism(file, "/matsubara", *contents.matsubara, contents.dense_vertex);
    if (contents.keldysh) {
      h5_dump_scalar(file, "/diagnostics/fluctuation_dissipation_residual", fluctuation_dissipation_residual(*contents.keldysh, spectra.T()));
      detail::dump_formalism(file, "/keldysh", *contents.keldysh, contents.dense_vertex);
    }
  }
  std::filesystem::rename(partial, path);
}

} // namespace NRG::Mpvertex

#endif
