// Parameters, manifest and consistency checks of the snapshot for multipoint NRG (docs/docs/mpnrg.md).

#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

#include <gtest/gtest.h>

#include "test_common.hpp"
#include <recalc.hpp>
#include <mpnrg/snapshot.hpp>

using namespace NRG;
using namespace NRG::mpnrg;

namespace {

constexpr double T = 0.3;

void set_mode(Params &P, const std::string &mode) {
  P.symtype.set_str("QSZ");
  P.T = T;
  P.mpnrg.set_str(mode);
  if (mode == "psf") {
    P.mpnrg_snapshot.set_str("ckpt");
    P.mpnrg_request.set_str("request");
  }
}

struct TemporaryDirectory {
  std::string name = "mpnrg_snapshot_test_" + std::to_string(::getpid());
  TemporaryDirectory() { std::filesystem::create_directory(name); }
  ~TemporaryDirectory() { std::filesystem::remove_all(name); }
};

std::string message(const std::function<void()> &f) {
  try {
    f();
  } catch (const std::exception &e) { return e.what(); }
  return "";
}

SnapshotManifest example() {
  SnapshotManifest m;
  m.param_fingerprint = std::numeric_limits<std::uint64_t>::max();
  m.checkpoint_data_fingerprint = 2;
  m.data_fingerprint = 3;
  m.GS_energy = -0.1;
  m.fdm_origin = 1e-300;
  m.log_ZZG = 1.0 / 3.0;
  m.max_transition = 1.0 / 9.0;
  m.parameters = {{"T", "0.10000000000000001"}, {"keepall", ""}, {"Lambda", "2"}};
  m.shells[0] = {0.7, 1.0 / 7.0, 0.0, 0.0, std::numeric_limits<double>::infinity(), std::numeric_limits<std::uint64_t>::max()};
  m.shells[1] = {0.5, 0.0, 1.0, 0.25, 0.1, 17};
  return m;
}

// Two shells with one channel in QSZ, built from a seed with one state in each sector of an orbital. The eigenvectors of
// each subspace are an arbitrary unitary matrix. The density matrices follow from their definition.
template<typename S> struct Chain {
  Params P;
  std::shared_ptr<Symmetry<S>> Sym;
  std::vector<ShellData<S>> shells;

  static Matrix_traits<S> unitary(const long n) {
    Matrix_traits<S> m(n, n);
    for (long r = 0; r < n; r++)
      for (long c = 0; c < n; c++) {
        const auto x = std::sin(1.3 * (1 + r) + 0.7 * c * c + 0.3 * r * c);
        if constexpr (is_complex<S>::value) m(r, c) = S(x, std::cos(2.1 * r - 0.4 * c)); else m(r, c) = x;
      }
    ::Eigen::HouseholderQR<Matrix_traits<S>> qr(m);
    return Matrix_traits<S>(qr.householderQ());
  }

  Chain() {
    Sym = set_symmetry<S>(P, "QSZ", 1);
    P.absolute = true;
    std::istringstream data("-1 1\n1 0\n0 0\n1 0.1\n0 2\n1 0.2\n1 1\n1 0.3\n");
    auto previous = DiagInfo<S>(data, 4, P);
    for (const size_t N : {0, 1}) {
      auto &shell = shells.emplace_back();
      shell.N = N;
      shell.last = N == 1;
      shell.substruct = SubspaceStructure{previous, *Sym};
      Step step(P);
      P.Nmax = 2;
      step.set(int(N));
      double energy = 0; // different for all states, zero for the first one
      for (const auto &[I, layout] : shell.substruct) {
        const auto n = layout.total();
        if (!n) continue;
        RawEigen<S> raw(n, n);
        for (const auto i : range0(n)) raw.val[i] = 0.1 * double(i) + energy;
        energy += 0.013;
        raw.vec = unitary(long(n));
        auto &eig = shell.diag[I] = NRG::Eigen<S>(std::move(raw), step);
        eig.values.set_corr(eig.values.all_rel());
        eig.set_shift_Egs(0.0);
        eig.values.set_scale(1.0);
        split_in_blocks_Eigen(eig, layout);
        eig.truncate_prepare(shell.last ? n : (n + 1) / 2);
      }
      previous = shell.diag;
      previous.truncate_perform();
      previous.clear_eigenvectors();
    }
    // Weights 0.4 and 0.6 of the two shells.
    for (auto &shell : shells) {
      auto &r = shell.record;
      r = {1.0, 0.0, shell.last ? 0.6 : 0.4, 1.0, std::numeric_limits<double>::infinity(), 0};
      double Z = 0;
      for (const auto &eig : shell.diag.eigs())
        for (const auto i : eig.Drange()) r.fdm_min = std::min(r.fdm_min, eig.values.abs_zero(i));
      for (const auto &eig : shell.diag.eigs())
        for (const auto i : eig.Drange()) Z += r.weight(eig.values.abs_zero(i), T);
      r.wnfactor = r.wn / Z;
      for (const auto &[I, eig] : shell.diag) {
        std::vector<double> w(eig.getnrall(), 0.0);
        for (const auto i : eig.Drange()) w[i] = r.weight(eig.values.abs_zero(i), T);
        if (shell.last) {
          auto &rho = shell.rho[I] = zero_matrix<S>(w.size());
          for (const auto i : range0(w.size())) rho(i, i) = w[i];
        } else {
          shell.discarded[I] = w;
        }
      }
    }
    // <A r|rho(0)|A r'> = sum_{I, i, s, s'} conj(<s|A r, i>) rho(1)_ss' <s'|A r', i>, written out by elements
    const auto &last = shells[1];
    for (const auto &[A, eig] : shells[0].diag) {
      const auto k = eig.getnrkept();
      auto &rho = shells[0].rho[A] = zero_matrix<S>(k);
      for (const auto &[I, child] : last.diag)
        for (const auto i : range0(last.substruct.at(I).combs()))
          if (last.substruct.at(I).ancestor(i) == A && last.substruct.at(I).exists(i))
            for (const auto r : range0(k))
              for (const auto rp : range0(k))
                for (const auto s : range0(child.getnrall()))
                  rho(r, rp) += conj_me(child.U.get(i)(s, r)) * last.rho.at(I)(s, s) * child.U.get(i)(s, rp);
    }
  }
  void check() const {
    check_shell(shells[0], 0.6, *Sym, T);
    check_shell(shells[1], 0.0, *Sym, T);
    check_reduction(shells[1], shells[0].rho, shells[0].diag, *Sym);
  }
};

} // namespace

TEST(MpnrgParams, SnapshotTurnsOnFDM) { // NOLINT
  Params P;
  set_mode(P, "snapshot");
  P.validate();
  EXPECT_TRUE(P.dm);
  EXPECT_TRUE(P.store_unitaries());
  EXPECT_TRUE(P.need_rhoFDM());
  EXPECT_FALSE(P.need_rho());
  EXPECT_TRUE(P.keep_all_states_in_last_step());
  EXPECT_TRUE(P.do_recalc_all(RUNTYPE::DMNRG));
  EXPECT_FALSE(P.do_recalc_all(RUNTYPE::NRG));
  EXPECT_FALSE(P.remove_consumed_files());
}

TEST(MpnrgParams, OtherModes) { // NOLINT
  Params psf;
  set_mode(psf, "psf");
  psf.validate();
  EXPECT_FALSE(psf.dm);
  EXPECT_FALSE(psf.need_rhoFDM());
  for (const auto &mode : {"", "off"}) {
    Params P;
    P.mpnrg.set_str(mode);
    P.validate();
    EXPECT_FALSE(P.mpnrg_run());
    EXPECT_FALSE(P.fdm_flags());
    EXPECT_FALSE(P.dm);
    EXPECT_FALSE(P.keep_all_states_in_last_step());
    EXPECT_TRUE(P.remove_consumed_files());
  }
}

TEST(MpnrgParams, UnsupportedSettings) { // NOLINT
  const std::vector<std::pair<std::string, std::function<void(Params &)>>> cases = {
    {"QSZ or QS", [](Params &P) { P.symtype = "SPSU2"; }},
    {"temperature", [](Params &P) { P.T = 0.0; }},
    {"tdnrg", [](Params &P) { P.tdnrg = "initial"; }},
    {"tdnrg", [](Params &P) { P.tdnrg = "local"; }},
    {"floquet", [](Params &P) { P.floquet = true; }},
    {"substeps", [](Params &P) { P.substeps = true; }},
    {"project", [](Params &P) { P.project = "even"; }},
    {"lastalloverride", [](Params &P) { P.lastalloverride = true; }},
    {"diagratio", [](Params &P) { P.diag = "dsyevr"; P.diagratio = 0.5; }},
    {"diagratio", [](Params &P) { P.diag = "zheevr"; P.diagratio = 0.5; }}};
  for (const std::string mode : {"snapshot", "psf"})
    for (const auto &[expected, change] : cases) {
      Params P;
      set_mode(P, mode);
      change(P);
      const auto error = message([&P] { P.validate(); });
      EXPECT_NE(error.find(expected), std::string::npos) << mode << " " << expected << ": " << error;
      EXPECT_NE(error.find("mpnrg=" + mode), std::string::npos) << error;
    }
  Params missing, stray, unknown;
  set_mode(missing, "psf");
  missing.mpnrg_snapshot = "";
  EXPECT_NE(message([&] { missing.validate(); }).find("requires mpnrg_snapshot"), std::string::npos);
  set_mode(stray, "snapshot");
  stray.mpnrg_snapshot = "ckpt";
  EXPECT_NE(message([&] { stray.validate(); }).find("requires mpnrg=psf"), std::string::npos);
  unknown.mpnrg = "final";
  EXPECT_NE(message([&] { unknown.validate(); }).find("Unknown mpnrg=final"), std::string::npos);
}

TEST(MpnrgParams, PsfSettings) { // NOLINT
  const std::vector<std::pair<std::string, std::function<void(Params &)>>> cases = {
    {"mpnrg=psf requires mpnrg_request", [](Params &P) { P.mpnrg_request = ""; }},
    {"mpnrg_output must be", [](Params &P) { P.mpnrg_output = ""; }},
    {"mpnrg_bins=0 must", [](Params &P) { P.mpnrg_bins = 0; }},
    {"mpnrg_emin=-1 must", [](Params &P) { P.mpnrg_emin = -1.0; }},
    {"mpnrg_emax=inf must", [](Params &P) { P.mpnrg_emax = std::numeric_limits<double>::infinity(); }},
    {"mpnrg_emax=0.1 must not be below", [](Params &P) { P.mpnrg_emin = 0.2; P.mpnrg_emax = 0.1; }},
    {"remove mpnrg_bins", [](Params &P) { P.mpnrg_poles = true; P.mpnrg_bins.set_str("8"); }}};
  for (const auto &[expected, change] : cases) {
    Params P;
    set_mode(P, "psf");
    change(P);
    const auto error = message([&P] { P.validate(); });
    EXPECT_NE(error.find(expected), std::string::npos) << expected << ": " << error;
  }
  const auto stray = [](const std::string &expected, auto Params::*setting, const std::string &value) {
    Params P;
    set_mode(P, "snapshot");
    (P.*setting).set_str(value);
    EXPECT_NE(message([&P] { P.validate(); }).find(expected + " requires mpnrg=psf"), std::string::npos) << expected;
  };
  stray("mpnrg_request", &Params::mpnrg_request, "r");
  stray("mpnrg_output", &Params::mpnrg_output, "o");
  stray("mpnrg_bins", &Params::mpnrg_bins, "8");
  stray("mpnrg_emin", &Params::mpnrg_emin, "0.1");
  stray("mpnrg_emax", &Params::mpnrg_emax, "1");
  stray("mpnrg_poles", &Params::mpnrg_poles, "true");
  stray("mpnrg_verify", &Params::mpnrg_verify, "true");
}

TEST(MpnrgManifest, RoundTrip) { // NOLINT
  const TemporaryDirectory dir;
  const auto m = example();
  m.save(dir.name);
  const auto r = SnapshotManifest::load(dir.name);
  EXPECT_EQ(r.complex, m.complex);
  EXPECT_EQ(r.param_fingerprint, m.param_fingerprint);
  EXPECT_EQ(r.checkpoint_data_fingerprint, m.checkpoint_data_fingerprint);
  EXPECT_EQ(r.data_fingerprint, m.data_fingerprint);
  EXPECT_EQ(r.GS_energy, m.GS_energy);
  EXPECT_EQ(r.fdm_origin, m.fdm_origin);
  EXPECT_EQ(r.log_ZZG, m.log_ZZG);
  EXPECT_EQ(r.max_transition, m.max_transition);
  EXPECT_EQ(r.parameters, m.parameters);
  ASSERT_EQ(r.shells.size(), 2u);
  for (const auto &[N, s] : m.shells) {
    EXPECT_EQ(r.shells.at(N).scale, s.scale);
    EXPECT_EQ(r.shells.at(N).shell_offset, s.shell_offset);
    EXPECT_EQ(r.shells.at(N).wn, s.wn);
    EXPECT_EQ(r.shells.at(N).wnfactor, s.wnfactor);
    EXPECT_EQ(r.shells.at(N).fdm_min, s.fdm_min);
    EXPECT_EQ(r.shells.at(N).fingerprint, s.fingerprint);
  }
  EXPECT_EQ(r.shells.at(0).weight(1.0, T), 0.0); // no discarded states: fdm_min is infinite
  EXPECT_FALSE(std::filesystem::exists(dir.name + "/" + fn_manifest + ".tmp"));
  SnapshotManifest::remove(dir.name);
  EXPECT_NE(message([&] { SnapshotManifest::load(dir.name); }).find("not a complete snapshot"), std::string::npos);
  SnapshotManifest::remove(dir.name); // no error if the file does not exist
}

TEST(MpnrgManifest, RejectsDamagedFiles) { // NOLINT
  const TemporaryDirectory dir;
  example().save(dir.name);
  const auto fn = dir.name + "/" + fn_manifest;
  std::stringstream content;
  content << std::ifstream(fn).rdbuf();
  const auto edited = [&](const std::string &from, const std::string &to) {
    auto text = content.str();
    const auto pos = text.find(from);
    EXPECT_NE(pos, std::string::npos) << from;
    text.replace(pos, from.size(), to);
    std::ofstream(fn) << text;
    return message([&] { SnapshotManifest::load(dir.name); });
  };
  EXPECT_NE(edited("end\n", "").find("Truncated"), std::string::npos);
  EXPECT_NE(edited("version 2", "version 1").find("Unsupported snapshot version 1"), std::string::npos);
  EXPECT_NE(edited("version 2\n", "").find("missing version"), std::string::npos);
  EXPECT_NE(edited("data_fingerprint 3", "data_fingerprint x").find("Malformed"), std::string::npos);
  EXPECT_NE(edited("shell 1", "shell 0").find("Malformed"), std::string::npos);
  EXPECT_NE(edited(" 17\n", "\n").find("Malformed"), std::string::npos); // no fingerprint
  EXPECT_NE(edited(" 17\n", " 17 1\n").find("Malformed"), std::string::npos);
  EXPECT_NE(edited("inf", "nan").find("Malformed"), std::string::npos);
  EXPECT_EQ(edited("end\n", "end\n"), "");
}

TEST(MpnrgManifest, Comparison) { // NOLINT
  const auto m = example();
  const auto error = [&m](const std::function<void(SnapshotManifest &)> &change) {
    auto own = m;
    change(own);
    return message([&] { m.require_same_calculation(own, "DIR"); });
  };
  EXPECT_EQ(error([](auto &) {}), "");
  EXPECT_NE(error([](auto &own) { own.data_fingerprint++; }).find("different data file"), std::string::npos);
  EXPECT_NE(error([](auto &own) { own.chain_fingerprint++; }).find("different chain_file"), std::string::npos);
  EXPECT_NE(error([](auto &own) { own.complex = true; }).find("real or complex"), std::string::npos);
  EXPECT_NE(error([](auto &own) { own.parameters["T"] = "0.2"; }).find("T is [0.10000000000000001]"), std::string::npos);
  EXPECT_NE(error([](auto &own) { own.parameters["new"] = "1"; }).find("does not contain the parameter new"), std::string::npos);
}

TEST(MpnrgManifest, Parameters) { // NOLINT
  Params a, b;
  for (auto *P : {&a, &b}) set_mode(*P, "snapshot");
  b.mpnrg = "psf";
  b.mpnrg_snapshot = "ckpt";
  EXPECT_EQ(snapshot_parameters(a), snapshot_parameters(b)); // the roles of the two runs are not compared
  b.keep = 17;
  EXPECT_NE(snapshot_parameters(a), snapshot_parameters(b));
  EXPECT_EQ(snapshot_parameters(b).at("keep"), "17");
}

template<typename S> class MpnrgShells : public ::testing::Test {};
using Scalars = ::testing::Types<double, std::complex<double>>;
TYPED_TEST_SUITE(MpnrgShells, Scalars);

TYPED_TEST(MpnrgShells, Consistent) { // NOLINT
  const Chain<TypeParam> chain;
  EXPECT_NO_THROW(chain.check());
  // K/D semantics: truncated first shell, no kept states in the sense of the FDM at the last one.
  size_t kept = 0, discarded = 0;
  for (const auto &eig : chain.shells[0].diag.eigs()) {
    kept += eig.Krange().size();
    discarded += eig.Drange().size();
  }
  EXPECT_GT(kept, 0u);
  EXPECT_GT(discarded, 0u);
  for (const auto &eig : chain.shells[1].diag.eigs()) {
    EXPECT_EQ(eig.Krange().size(), 0);
    EXPECT_EQ(size_t(eig.Drange().size()), eig.getnrkept());
  }
}

TYPED_TEST(MpnrgShells, Inconsistent) { // NOLINT
  using Data = Chain<TypeParam>;
  const auto error = [](const std::function<void(Data &)> &change) {
    Data chain;
    change(chain);
    return message([&] { chain.check(); });
  };
  const Invar I(0, 0); // several states at the last shell; the first subspace has one
  const auto expect = [&](const std::string &text, const std::function<void(Data &)> &change) {
    const auto e = error(change);
    EXPECT_NE(e.find(text), std::string::npos) << text << ": [" << e << "]";
  };
  expect("weight", [&](Data &c) { c.shells[0].discarded.begin()->second.front() += 0.01; });
  expect("of the density matrix, expected", [&](Data &c) { c.shells[0].rho.begin()->second(0, 0) += 0.01; });
  expect("of the discarded states, expected", [&](Data &c) { c.shells[0].record.wn *= 0.5; });
  expect("wrong number of subspaces in the weights", [&](Data &c) { c.shells[1].discarded = c.shells[0].discarded; }); // counted twice
  expect("wrong number of subspaces in the density matrix", [&](Data &c) { c.shells[0].rho.erase(c.shells[0].rho.begin()); });
  expect("wrong dimensions of the density matrix", [&](Data &c) {
    auto &rho = c.shells[0].rho.begin()->second;
    rho = zero_matrix<TypeParam>(size1(rho) + 1);
  });
  expect("missing subspace", [&](Data &c) { c.shells[1].diag.erase(I); });
  expect("not the dimension given by the ancestors", [&](Data &c) { c.shells[1].diag.at(I) = c.shells[1].diag.begin()->second; });
  expect("eigenvector block", [&](Data &c) { // order of the ancestors reversed
    for (auto &eig : c.shells[1].diag.eigs()) {
      const auto U = eig.U;
      for (const auto i : range0(U.size())) eig.U.set(i, U.get(U.size() - 1 - i));
    }
  });
  // Conserves all traces: only the reduction from the last shell shows the error.
  expect("does not follow from shell 1", [&](Data &c) {
    for (auto &[A, rho] : c.shells[0].rho)
      if (size1(rho) > 1) {
        rho(0, 1) += 0.01;
        rho(1, 0) += 0.01;
      }
  });
}

// Every change that reading other files could cause, also those that satisfy all checks of a single shell
TYPED_TEST(MpnrgShells, Fingerprint) { // NOLINT
  using Data = Chain<TypeParam>;
  const Data chain;
  const auto original = shell_fingerprint(chain.shells[0]);
  EXPECT_EQ(shell_fingerprint(Data().shells[0]), original);
  EXPECT_NE(shell_fingerprint(chain.shells[1]), original);
  const auto expect_change = [&](const std::string &what, const std::function<void(ShellData<TypeParam> &)> &change) {
    auto shell = chain.shells[0];
    change(shell);
    EXPECT_NE(shell_fingerprint(shell), original) << what;
  };
  Invar I; // a subspace with several kept states
  for (const auto &[label, eig] : chain.shells[0].diag)
    if (eig.getnrkept() > 1) I = label;
  ASSERT_TRUE(chain.shells[0].diag.contains(I));
  expect_change("sign of an eigenvector", [&](auto &shell) {
    auto &eig = shell.diag.at(I);
    for (const auto i : range0(eig.U.size())) {
      auto U = eig.U.get(i);
      if (size2(U)) U.row(0) *= -1.0;
      eig.U.set(i, U);
    }
  });
  expect_change("rounding error of an energy", [&](auto &shell) {
    auto &eig = shell.diag.at(I);
    auto E = eig.values.all_rel();
    E[1] = std::nextafter(E[1], 1.0);
    eig.values.set(E);
  });
  expect_change("number of kept states", [&](auto &shell) { shell.diag.at(I).truncate_prepare(1); });
  expect_change("rounding error of the density matrix", [&](auto &shell) { shell.rho.at(I)(0, 0) *= 1 + 1e-15; });
  expect_change("exchanged elements of the density matrix", [&](auto &shell) {
    for (auto &rho : shell.rho | ranges::views::values)
      if (size1(rho) > 1) std::swap(rho(0, 1), rho(0, 0));
  });
}
