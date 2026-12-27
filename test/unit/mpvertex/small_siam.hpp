// Single-impurity Anderson model with a few bath levels, diagonalized as a dense matrix in Fock space: reference for nrg-mpvertex.
//
// H = sum_s c^dag_s h_s c_s + U n_up n_down. h_s is the hermitian one-body matrix of spin s; the impurity level is its element (0, 0).

#ifndef _test_small_siam_hpp_
#define _test_small_siam_hpp_

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <mpnrg/grid.hpp>
#include <mpnrg/operator_names.hpp>
#include <mpnrg/psf_file.hpp>

namespace SmallSiam {

using Complex = std::complex<double>;
using Matrix  = Eigen::MatrixXcd;
using namespace NRG::mpnrg;

struct Model {
  std::array<Matrix, 2> h; // up, down
  double U = 0.0, T = 1.0;

  // Self-energy from the Dyson equation needs the inverse of the bare impurity Green function.
  [[nodiscard]] Complex inverse_bare(const std::size_t spin, const Complex z) const {
    const auto size = h[spin].rows();
    return 1.0 / (z * Matrix::Identity(size, size) - h[spin]).inverse()(0, 0);
  }
};

// Spin-asymmetric and particle-hole asymmetric. The two bath levels form a loop with the impurity, so that the phase of the hopping
// cannot be removed by a gauge transformation.
inline Model generic_model(const double U, const double T, const bool complex_hopping = true, const int bath_levels = 2) {
  Model model{{}, U, T};
  for (const int s : {0, 1}) {
    Matrix h = Matrix::Zero(1 + bath_levels, 1 + bath_levels);
    h(0, 0)  = s == 0 ? -0.23 : -0.09;
    if (bath_levels > 0) h(1, 1) = s == 0 ? 0.31 : 0.27;
    if (bath_levels > 0) h(0, 1) = 0.2;
    if (bath_levels > 1) {
      h(2, 2) = -0.42;
      h(0, 2) = s == 0 ? 0.15 : 0.17;
      h(1, 2) = complex_hopping ? std::polar(0.12, 0.9) : Complex(0.12);
    }
    model.h[static_cast<std::size_t>(s)] = h.selfadjointView<Eigen::Upper>();
  }
  return model;
}

class Solution {
 public:
  // 'perturbation' is added to H as a function of the operators in Fock space.
  template<typename F> Solution(const Model &model, F &&perturbation) : model_(model) {
    const auto levels = model.h[0].rows();
    const auto modes  = 2 * levels;
    std::vector<Matrix> c;
    for (Eigen::Index mode = 0; mode < modes; mode++) c.push_back(annihilator(modes, mode));
    const Matrix zero = Matrix::Zero(c[0].rows(), c[0].cols());
    Matrix H          = zero;
    for (const auto spin : both_spins) {
      const auto s = static_cast<Eigen::Index>(spin);
      for (Eigen::Index i = 0; i < levels; i++)
        for (Eigen::Index j = 0; j < levels; j++) {
          const Complex element = model.h[static_cast<std::size_t>(s)](i, j);
          if (element != 0.0) H += element * c[static_cast<std::size_t>(2 * i + s)].adjoint() * c[static_cast<std::size_t>(2 * j + s)];
        }
      const Matrix &d                = c[static_cast<std::size_t>(s)];
      operators_[d_id({spin, false})] = d;
      operators_[d_id({spin, true})]  = d.adjoint();
      operators_[n_id(spin)]          = d.adjoint() * d;
    }
    const Matrix interaction = model.U * operators_[n_id(Spin::up)] * operators_[n_id(Spin::down)];
    H += interaction;
    for (const auto spin : both_spins) {
      const Matrix &d                = operators_[d_id({spin, false})];
      const Matrix q                 = d * interaction - interaction * d;
      operators_[q_id({spin, false})] = q;
      operators_[q_id({spin, true})]  = q.adjoint();
    }
    for (const auto &a : all_legs)
      for (const auto &b : all_legs) {
        const Matrix &q = operators_[q_id(a)], &d = operators_[d_id(b)];
        operators_[contact_id(a, b)] = q * d + d * q;
      }
    H += perturbation(operators_);
    const Eigen::SelfAdjointEigenSolver<Matrix> solver(H);
    energies_                  = solver.eigenvalues();
    const Eigen::ArrayXd boltz = (-(energies_.array() - energies_(0)) / model.T).exp();
    rho_                       = boltz / boltz.sum();
    for (auto &item : operators_) item.second = solver.eigenvectors().adjoint() * item.second * solver.eigenvectors();
  }
  explicit Solution(const Model &model) : Solution(model, [](const auto &ops) { return Matrix::Zero(ops.begin()->second.rows(), ops.begin()->second.cols()); }) {}

  [[nodiscard]] const Matrix &op(const std::string &name) const { return operators_.at(name); }
  [[nodiscard]] const Eigen::VectorXd &energies() const { return energies_; }
  [[nodiscard]] const Eigen::ArrayXd &rho() const { return rho_; }

  [[nodiscard]] Complex expectation_value(const std::string &name) const { return (op(name).diagonal().array() * rho_.cast<Complex>()).sum(); }

  // PSFs of the given operators as a file with exact poles.
  [[nodiscard]] PsfFile psf_file(const std::vector<std::vector<std::string>> &request, const double z = 1.0) const {
    PsfFile psf;
    psf.generator      = "test";
    psf.complex_scalar = true;
    psf.interaction    = "H_int = U n_up n_down";
    psf.T              = model_.T;
    psf.U              = model_.U;
    psf.Lambda         = 4.0;
    psf.z              = z;
    psf.binned         = false;
    for (const auto &names : request) {
      for (const auto &name : names)
        if (std::none_of(psf.operators.begin(), psf.operators.end(), [&name](const auto &known) { return known.name == name; }))
          psf.operators.push_back({name, 0, 0, name.starts_with("d") || name.starts_with("q")});
      PsfEntry entry;
      entry.operators = names;
      if (names.size() == 1) {
        entry.weights = {expectation_value(names[0])};
      } else {
        const Matrix &a = op(names.at(0)), &b = op(names.at(1));
        for (Eigen::Index i = 0; i < a.rows(); i++)
          for (Eigen::Index j = 0; j < a.cols(); j++)
            if (const Complex w = rho_(i) * a(i, j) * b(j, i); std::abs(w) > 1e-19) {
              entry.energies.push_back(energies_(j) - energies_(i));
              entry.weights.push_back(w);
            }
      }
      for (const auto &w : entry.weights) entry.total_weight += w;
      entry.clamped_weight.assign(entry.axes(), 0.0);
      psf.entries.push_back(entry);
    }
    return psf;
  }

 private:
  static Matrix annihilator(const Eigen::Index modes, const Eigen::Index mode) {
    const Eigen::Index states = Eigen::Index{1} << modes;
    Matrix c                  = Matrix::Zero(states, states);
    for (Eigen::Index state = 0; state < states; state++)
      if ((state >> mode) & 1) {
        const auto below = static_cast<unsigned long>(state & ((Eigen::Index{1} << mode) - 1));
        c(state ^ (Eigen::Index{1} << mode), state) = std::popcount(below) % 2 == 0 ? 1.0 : -1.0;
      }
    return c;
  }

  Model model_;
  std::map<std::string, Matrix> operators_; // in the eigenbasis
  Eigen::VectorXd energies_;
  Eigen::ArrayXd rho_;
};

// Bins the exact poles of a file with entries of at most two operators.
inline PsfFile binned(PsfFile psf, const LogGrid &grid, const double zero_tol = 1e-12) {
  psf.binned   = true;
  psf.n_dec    = grid.n_dec();
  psf.M        = grid.M();
  psf.eps_min  = grid.eps_min();
  psf.eps_max  = grid.energy(grid.M());
  psf.zero_tol = zero_tol;
  for (int b = -grid.M(); b <= grid.M(); b++) psf.grid_points.push_back(grid.energy(b));
  for (auto &entry : psf.entries) {
    if (entry.axes() == 0) continue;
    SparseHistogram<1, Complex> histogram(grid);
    for (std::size_t i = 0; i < entry.peaks(); i++) histogram.add({entry.energies[i]}, entry.weights[i], zero_tol);
    entry.clamped_weight = {histogram.clamped_weight()};
    entry.weights.clear();
    for (const auto &[index, w] : histogram.sorted_bins()) {
      entry.bins.push_back(index[0]);
      entry.weights.push_back(w);
    }
  }
  set_energies_from_bins(psf);
  return psf;
}

} // namespace SmallSiam

#endif
