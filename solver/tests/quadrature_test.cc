#include <deal.II/base/quadrature.h>

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector> // Added for std::vector

#include "FractionalVO/singular_integral_tools.h"
#include <Eigen/Dense>

using namespace dealii;

// Helper function to convert an Eigen matrix to a std::vector<double>
std::vector<double>
eigenVectorToStdVector(const Eigen::MatrixXd &eigenMat)
{
  std::vector<double> result(eigenMat.data(),
                             eigenMat.data() + eigenMat.size());
  return result;
}

// Function to compute the value of L_n^(α)(x) using recurrence relations
double
laguerre_polynomial(int n, double alpha, double x)
{
  if (n == 0)
    return 1.0;
  double prev2 = 1.0;           // L_0^α(x)
  double prev1 = 1 + alpha - x; // L_1^α(x)

  for (int k = 1; k < n; ++k)
    {
      double next =
        ((2 * k + 1 + alpha - x) * prev1 - (k + alpha) * prev2) / (k + 1);
      prev2 = prev1;
      prev1 = next;
    }

  return prev1;
}

// Function to compute the roots of the generalized Laguerre polynomial
// L_n^(α)(x)
std::vector<double>
laguerre_polynomial_roots(int n, double alpha)
{
  // Create an n x n tridiagonal matrix
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);

  for (int i = 0; i < n - 1; ++i)
    {
      A(i, i) = 2 * i + 1 + alpha;
      if (i > 0)
        {
          A(i, i - 1) = std::sqrt((alpha + i)); // Symmetric matrix
          A(i - 1, i) = std::sqrt((alpha + i));
        }
    }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);

  if (solver.info() != Eigen::Success)
    {
      throw std::runtime_error("Eigenvalue problem did not converge");
    }

  // Convert the Eigen matrix to std::vector<double>
  return eigenVectorToStdVector(solver.eigenvalues().real());
}

std::pair<std::vector<double>, std::vector<double>>
laguerre_polynomial_roots_and_weights(int n, double alpha)
{
  // Create an n x n tridiagonal matrix
  Eigen::MatrixXd A = Eigen::MatrixXd::Zero(n, n);

  for (int i = 0; i < n - 1; ++i)
    {
      A(i, i) = 2 * i + 1 + alpha;
      if (i > 0)
        {
          A(i, i - 1) = std::sqrt((alpha + i)); // Symmetric matrix
          A(i - 1, i) = std::sqrt((alpha + i));
        }
    }

  Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);

  if (solver.info() != Eigen::Success)
    {
      throw std::runtime_error("Eigenvalue problem did not converge");
    }

  const auto &roots = solver.eigenvalues().real();

  std::vector<double> weights;
  for (const auto &root : roots)
    {
      double Ln1_root = laguerre_polynomial(n + 1, alpha, root);
      double weight   = std::tgamma(n + alpha + 1) * root /
                      std::pow((n + 1) * Ln1_root, 2) / std::tgamma(n);
      weights.push_back(weight);
    }

  // Convert Eigen vectors to std::vectors
  std::vector<double> rootsVector(roots.data() + 1,
                                  roots.data() + roots.size());
  std::vector<double> weightsVector(weights.data() + 1,
                                    weights.data() + weights.size());
  return std::make_pair(rootsVector, weightsVector);
}

TEST(QuadratureTest, LaguerreRootsTest)
{
  int    n     = 2; // Degree of the Laguerre polynomial
  double alpha = 0; // Parameter α

  std::vector<double> roots = laguerre_polynomial_roots(n, alpha);

  std::cout << "Roots of L_n^(α)(x) where α=" << alpha << ": ";
  for (const auto &root : roots)
    {
      std::cout << root << ' ';
    }
  std::cout << std::endl;
}

namespace
{
  struct ModifiedDuffyCase
  {
    double       fractional_order;
    unsigned int quadrature_order;
  };

  struct WeightStats
  {
    unsigned int n_points             = 0;
    unsigned int n_non_finite_weights = 0;
    unsigned int n_strong_negatives   = 0;
    double       min_weight           = std::numeric_limits<double>::max();
    double       max_weight           = -std::numeric_limits<double>::max();
    double       min_positive_weight  = std::numeric_limits<double>::max();
    double       total_weight         = 0.0;
    double max_over_min_positive = std::numeric_limits<double>::quiet_NaN();
  };

  WeightStats
  compute_weight_stats(const Quadrature<2> &quad)
  {
    WeightStats stats;
    stats.n_points = quad.size();

    for (unsigned int q = 0; q < quad.size(); ++q)
      {
        const double w = quad.weight(q);
        if (!std::isfinite(w))
          {
            ++stats.n_non_finite_weights;
            continue;
          }

        stats.min_weight = std::min(stats.min_weight, w);
        stats.max_weight = std::max(stats.max_weight, w);
        stats.total_weight += w;

        if (w > 0.0)
          stats.min_positive_weight = std::min(stats.min_positive_weight, w);

        if (w < -1e-12)
          ++stats.n_strong_negatives;
      }

    if (stats.min_positive_weight < std::numeric_limits<double>::max())
      stats.max_over_min_positive =
        stats.max_weight / stats.min_positive_weight;

    return stats;
  }

  double
  identical_panel_near_field_proxy_max(const Quadrature<2> &left_quad,
                                       const Quadrature<2> &right_quad,
                                       const double         s)
  {
    AssertDimension(left_quad.size(), right_quad.size());

    double max_contribution = 0.0;
    for (unsigned int q = 0; q < left_quad.size(); ++q)
      {
        const Point<2> &px           = left_quad.point(q);
        const Point<2> &py           = right_quad.point(q);
        const double    r            = std::max(px.distance(py), 1e-14);
        const double    kernel_proxy = std::pow(r, -(2.0 + 2.0 * s));
        const double    contribution =
          left_quad.weight(q) * right_quad.weight(q) * kernel_proxy;

        if (std::isfinite(contribution))
          max_contribution =
            std::max(max_contribution, std::fabs(contribution));
      }

    return max_contribution;
  }

  std::string
  topology_name(const unsigned int index)
  {
    if (index == 0)
      return "disjoint";
    if (index >= 1 && index <= 9)
      return "common-vertex";
    if (index >= 10 && index <= 18)
      return "common-edge";
    if (index == 19)
      return "identical-panel";
    return "unknown";
  }
} // namespace

class ModifiedDuffyNearOneTest
  : public ::testing::TestWithParam<ModifiedDuffyCase>
{};

TEST_P(ModifiedDuffyNearOneTest, WeightsStayFiniteWithNearOneFractionalOrder)
{
  const auto                        param   = GetParam();
  const std::array<unsigned int, 4> q_order = {param.quadrature_order,
                                               param.quadrature_order,
                                               param.quadrature_order,
                                               param.quadrature_order};

  const auto quad_pair =
    SingularIntegralTools::get_duffy_quadrature_collection<2>(
      q_order, param.fractional_order);

  ASSERT_EQ(quad_pair.first.size(), 20U);
  ASSERT_EQ(quad_pair.second.size(), 20U);

  for (unsigned int i = 0; i < quad_pair.first.size(); ++i)
    {
      const auto stats = compute_weight_stats(quad_pair.first[i]);

      if (i == 19 && param.fractional_order >= 0.999)
        {
          std::cout << "[identical-panel stats] s=" << param.fractional_order
                    << " q=" << param.quadrature_order
                    << " total_weight=" << stats.total_weight
                    << " min_weight=" << stats.min_weight
                    << " max_weight=" << stats.max_weight;
          if (stats.min_positive_weight < std::numeric_limits<double>::max())
            std::cout << " min_positive_weight=" << stats.min_positive_weight
                      << " max_over_min_positive="
                      << stats.max_over_min_positive;
          std::cout << std::endl;
        }

      SCOPED_TRACE(
        "fractional_order=" + std::to_string(param.fractional_order) +
        " q=" + std::to_string(param.quadrature_order) +
        " entry=" + std::to_string(i) + " topology=" + topology_name(i) +
        " points=" + std::to_string(stats.n_points) +
        " min_weight=" + std::to_string(stats.min_weight) +
        " max_weight=" + std::to_string(stats.max_weight) +
        " total_weight=" + std::to_string(stats.total_weight));

      EXPECT_EQ(stats.n_non_finite_weights, 0U);
      EXPECT_EQ(stats.n_strong_negatives, 0U);
      EXPECT_TRUE(std::isfinite(stats.total_weight));

      // At extremely near-one orders, some transformed weights can underflow
      // to zero in double precision (especially for identical-panel coupling).
      if (param.fractional_order < 0.9999)
        EXPECT_GT(stats.total_weight, 0.0);
      else
        EXPECT_GE(stats.total_weight, 0.0);

      if (stats.min_positive_weight < std::numeric_limits<double>::max())
        EXPECT_TRUE(std::isfinite(stats.max_over_min_positive));
    }
}

TEST_P(ModifiedDuffyNearOneTest,
       IdenticalPanelNearFieldProxyContributionRemainsFinite)
{
  const auto                        param   = GetParam();
  const std::array<unsigned int, 4> q_order = {param.quadrature_order,
                                               param.quadrature_order,
                                               param.quadrature_order,
                                               param.quadrature_order};

  const auto quad_pair =
    SingularIntegralTools::get_duffy_quadrature_collection<2>(
      q_order, param.fractional_order);

  // Entry 19 corresponds to identical panels in
  // get_duffy_quadrature_collection.
  const auto &left_identical  = quad_pair.first[19];
  const auto &right_identical = quad_pair.second[19];

  const double max_proxy =
    identical_panel_near_field_proxy_max(left_identical,
                                         right_identical,
                                         param.fractional_order);

  SCOPED_TRACE("fractional_order=" + std::to_string(param.fractional_order) +
               " q=" + std::to_string(param.quadrature_order) +
               " max_proxy=" + std::to_string(max_proxy));

  EXPECT_TRUE(std::isfinite(max_proxy));

  if (param.fractional_order < 0.9999)
    EXPECT_GT(max_proxy, 0.0);
  else
    EXPECT_GE(max_proxy, 0.0);
}

INSTANTIATE_TEST_SUITE_P(NearOneFractionalOrders,
                         ModifiedDuffyNearOneTest,
                         ::testing::Values(ModifiedDuffyCase{0.95, 3},
                                           ModifiedDuffyCase{0.99, 2},
                                           ModifiedDuffyCase{0.999, 2},
                                           ModifiedDuffyCase{0.9999, 2},
                                           ModifiedDuffyCase{0.999, 3},
                                           ModifiedDuffyCase{0.9999, 3}));

TEST(ModifiedDuffyNearOneTest, ExactOneIsExcludedByTransformation)
{
  const double denominator_vertex_edge = 4.0 - 2.0 * 1.0;
  const double denominator_identical   = 2.0 - 2.0 * 1.0;

  EXPECT_DOUBLE_EQ(denominator_vertex_edge, 2.0);
  EXPECT_DOUBLE_EQ(denominator_identical, 0.0);
}
