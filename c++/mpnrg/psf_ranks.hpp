// The MPI ranks of an mpnrg=psf run (docs/docs/parallelism.md). Rank 0 runs the program as usual and calls the other ranks, which wait for
// diagonalisations (run_nrg_slave), with TAG_PSF. All ranks then go through the same sequence of collective operations. Each phase that can
// fail ends with an exchange of the error messages, so that no rank waits for one that has given up.

#ifndef _mpnrg_psf_ranks_hpp_
#define _mpnrg_psf_ranks_hpp_

#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef OMPI_SKIP_MPICXX
 #undef OMPI_SKIP_MPICXX
#endif
#include <boost/mpi/collectives.hpp>
#include <boost/mpi/communicator.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/vector.hpp>

#include <fmt/format.h>

namespace NRG::mpnrg {

class Ranks {
 private:
   std::optional<boost::mpi::communicator> world; // empty: a single process, which may have no MPI environment

 public:
   Ranks() = default; // a single process
   explicit Ranks(const boost::mpi::communicator &comm) {
     if (comm.size() == 1) return;
     world = comm;
   }
   [[nodiscard]] bool parallel() const { return world.has_value(); }
   [[nodiscard]] int rank() const { return world ? world->rank() : 0; }
   [[nodiscard]] int size() const { return world ? world->size() : 1; }
   [[nodiscard]] bool root() const { return rank() == 0; }
   [[nodiscard]] const boost::mpi::communicator &communicator() const { return world.value(); }

   // Number of ranks on the computer of this rank. Collective.
   [[nodiscard]] int per_node() const {
     if (!world) return 1;
     MPI_Comm node = MPI_COMM_NULL;
     int n = 1;
     if (MPI_Comm_split_type(*world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node) != MPI_SUCCESS) return size();
     MPI_Comm_size(node, &n);
     MPI_Comm_free(&node);
     return n;
   }

   // Runs f. In a parallel run it is collective: if f threw on any rank, all ranks throw, with the message of the lowest such rank.
   template<typename F> void collective(F &&f) const {
     if (!world) {
       f();
       return;
     }
     std::string error;
     try {
       f();
     } catch (const std::exception &e) {
       error = *e.what() ? e.what() : "unknown error";
     } catch (...) {
       error = "unknown error";
     }
     std::vector<std::string> errors;
     boost::mpi::all_gather(*world, error, errors);
     for (std::size_t r = 0; r < errors.size(); r++)
       if (!errors[r].empty()) throw std::runtime_error(r ? fmt::format("MPI rank {}: {}", r, errors[r]) : errors[r]);
   }

   // Value of rank 0. Collective.
   template<typename T> void broadcast(T &value) const {
     if (world) boost::mpi::broadcast(*world, value, 0);
   }
   // Values of all ranks, on rank 0. Collective.
   template<typename T> [[nodiscard]] std::vector<T> gather(const T &value) const {
     if (!world) return {value};
     std::vector<T> values;
     boost::mpi::gather(*world, value, values, 0);
     return values;
   }
};

} // namespace NRG::mpnrg

#endif
