#include <deal.II/base/quadrature.h>

#include <gtest/gtest.h>

#include <iostream>
#include <vector> // Added for std::vector

#include <Eigen/Dense>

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
