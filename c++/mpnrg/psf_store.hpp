// Finished partial spectral functions on disk, one file per function: the cache of mpnrg_cache, and the way the MPI ranks of an mpnrg=psf run
// hand their results to rank 0.
//
// An entry is identified by a key, a text that contains everything the numbers depend on (psf_context() in psf_engine.hpp). The name of the
// file is a hash of the key, and the file contains the key itself, so that an entry is used only if the keys are equal. A checksum covers the
// whole file. A file is written under a temporary name and renamed when it is complete.

#ifndef _mpnrg_psf_store_hpp_
#define _mpnrg_psf_store_hpp_

#include <algorithm>
#include <array>
#include <bit>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <unistd.h>

#include <fmt/format.h>

#include "psf_file.hpp"

namespace NRG::mpnrg {

// Hash of a sequence of bytes, taken eight at a time. It can be continued with the next sequence.
class WordHash {
 private:
   std::uint64_t hash;

 public:
   explicit WordHash(const std::uint64_t seed = 0x243f6a8885a308d3ULL) : hash(seed) {}
   void add(const void *data, const std::size_t size) {
     const auto *bytes = static_cast<const unsigned char *>(data);
     for (std::size_t i = 0; i < size; i += sizeof(std::uint64_t)) {
       std::uint64_t word = 0;
       std::memcpy(&word, bytes + i, std::min(sizeof(word), size - i));
       hash = (hash ^ word) * 0x9e3779b97f4a7c15ULL; // odd, so that this step can be inverted
       hash ^= hash >> 32;
     }
     hash = (hash ^ size) * 0x9e3779b97f4a7c15ULL;
   }
   [[nodiscard]] std::uint64_t value() const { return hash; }
};

[[nodiscard]] inline std::string hex_hash(const std::string &text) {
  WordHash a, b(0x13198a2e03707344ULL);
  a.add(text.data(), text.size());
  b.add(text.data(), text.size());
  return fmt::format("{:016x}{:016x}", a.value(), b.value());
}

class PsfStore {
 private:
   static constexpr std::array<char, 8> magic{'N', 'R', 'G', 'P', 'S', 'F', 'C', '1'};
   std::filesystem::path dir;

   [[nodiscard]] std::filesystem::path path(const std::string &key) const { return dir / (hex_hash(key) + ".psf"); }

 public:
   explicit PsfStore(std::filesystem::path dir_) : dir(std::move(dir_)) {}
   [[nodiscard]] const std::filesystem::path &directory() const { return dir; }

   void create() const {
     std::error_code ec;
     std::filesystem::create_directories(dir, ec);
     if (ec || !std::filesystem::is_directory(dir)) throw std::runtime_error(fmt::format("mpnrg: can't create the directory {}", dir.string()));
   }

   // Removes the entries, and the directory if nothing else is in it.
   void remove() const {
     std::error_code ec;
     std::vector<std::filesystem::path> files;
     for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
       if (const auto name = it->path().filename().string(); name.ends_with(".psf") || name.find(".psf.tmp-") != std::string::npos)
         files.push_back(it->path());
     for (const auto &file : files) std::filesystem::remove(file, ec);
     std::filesystem::remove(dir, ec);
   }

   // The operators of the entry are not stored.
   void save(const std::string &key, const PsfEntry &entry) const {
     std::array<char, 256> host{};
     if (gethostname(host.data(), host.size() - 1)) host[0] = '\0';
     const auto final_path = path(key);
     auto tmp = final_path; // different for processes that write the same entry at the same time
     tmp += fmt::format(".tmp-{}-{}", host.data(), getpid());
     try {
       std::ofstream F(tmp, std::ios::binary | std::ios::trunc);
       WordHash checksum;
       const auto write = [&](const void *data, const std::size_t size) {
         checksum.add(data, size);
         F.write(static_cast<const char *>(data), static_cast<std::streamsize>(size));
       };
       const std::array<std::uint64_t, 5> sizes{key.size(), entry.bins.size(), entry.energies.size(), entry.weights.size(), entry.clamped_weight.size()};
       write(magic.data(), magic.size());
       write(sizes.data(), sizeof(sizes));
       write(key.data(), key.size());
       write(&entry.total_weight, sizeof(entry.total_weight));
       write(entry.bins.data(), entry.bins.size() * sizeof(int));
       write(entry.energies.data(), entry.energies.size() * sizeof(double));
       write(entry.weights.data(), entry.weights.size() * sizeof(std::complex<double>));
       write(entry.clamped_weight.data(), entry.clamped_weight.size() * sizeof(std::complex<double>));
       const auto sum = checksum.value();
       F.write(reinterpret_cast<const char *>(&sum), sizeof(sum));
       F.close();
       if (!F) throw std::runtime_error(fmt::format("mpnrg: can't write {}", tmp.string()));
       std::filesystem::rename(tmp, final_path);
     } catch (...) {
       std::error_code ignored;
       std::filesystem::remove(tmp, ignored);
       throw;
     }
   }

   // Empty if there is no entry with this key. A file that is damaged or belongs to another key is reported and not used.
   [[nodiscard]] std::optional<PsfEntry> load(const std::string &key) const {
     const auto file = path(key);
     std::ifstream F(file, std::ios::binary);
     if (!F) return std::nullopt;
     const auto reject = [&file](const std::string &why) {
       fmt::print("WARNING: mpnrg: {} is not used, {}.\n", file.string(), why);
       return std::nullopt;
     };
     std::error_code ec;
     const auto length = std::filesystem::file_size(file, ec);
     WordHash checksum;
     bool ok = !ec;
     const auto read = [&](void *data, const std::size_t size) {
       if (!ok) return;
       ok = bool(F.read(static_cast<char *>(data), static_cast<std::streamsize>(size)));
       if (ok) checksum.add(data, size);
     };
     std::array<char, 8> head{};
     std::array<std::uint64_t, 5> sizes{};
     read(head.data(), head.size());
     read(sizes.data(), sizeof(sizes));
     if (!ok || head != magic) return reject("it is not a file of this kind");
     const auto [key_size, bins, energies, weights, clamped] = sizes;
     // The sizes are compared with the length of the file before memory is allocated for them.
     for (const auto n : sizes)
       if (n > length) return reject("it is truncated or damaged");
     const auto expected = head.size() + sizeof(sizes) + key_size + sizeof(std::complex<double>) + bins * sizeof(int) + energies * sizeof(double)
       + (weights + clamped) * sizeof(std::complex<double>) + sizeof(std::uint64_t);
     if (expected != length) return reject("it is truncated or damaged");
     std::string stored(key_size, '\0');
     PsfEntry entry;
     entry.bins.resize(bins);
     entry.energies.resize(energies);
     entry.weights.resize(weights);
     entry.clamped_weight.resize(clamped);
     read(stored.data(), stored.size());
     read(&entry.total_weight, sizeof(entry.total_weight));
     read(entry.bins.data(), bins * sizeof(int));
     read(entry.energies.data(), energies * sizeof(double));
     read(entry.weights.data(), weights * sizeof(std::complex<double>));
     read(entry.clamped_weight.data(), clamped * sizeof(std::complex<double>));
     const auto sum = checksum.value();
     std::uint64_t stored_sum = 0;
     if (!ok || !F.read(reinterpret_cast<char *>(&stored_sum), sizeof(stored_sum)) || stored_sum != sum) return reject("its checksum is wrong");
     if (stored != key) return reject("it belongs to another calculation");
     return entry;
   }
};

} // namespace NRG::mpnrg

#endif
