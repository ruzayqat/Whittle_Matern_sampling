#include <deal.II/base/point.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <cmath>
#include <memory>

#include "FractionalVO/parameter.h"
#include "FractionalVO/variable_kernel.h"

using namespace dealii;

namespace
{
  template <int dim>
  std::shared_ptr<TestParameters<dim>>
  make_variable_order_parameters()
  {
    auto prm = std::make_shared<TestParameters<dim>>();
    prm->initialize(RESOURCE_DIR "/tests/variable_order_test.prm",
                    RESOURCE_DIR "/tests/used_variable_order_test.prm");
    return prm;
  }
} // namespace

TEST(VariableKernelBesselTest, SmallArgumentMatchesAsymptotic)
{
  const double nu = 1.3;
  const double z  = 1e-10;

  const double expected =
    std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) * std::pow(z, -nu);
  const double value = besselk_modified(nu, z);

  ASSERT_TRUE(std::isfinite(value));
  EXPECT_NEAR(value, expected, std::abs(expected) * 1e-12);
}

TEST(VariableKernelBesselTest, ModerateArgumentTracksGsl)
{
  const double nu = 1.3;
  const double z  = 1.0;

  const double expected = gsl_sf_bessel_Knu(nu, z);
  const double value    = besselk_modified(nu, z);

  ASSERT_TRUE(std::isfinite(value));
  EXPECT_NEAR(value, expected, std::abs(expected) * 1e-13);
}

TEST(VariableKernelValueTest, SmallDistanceRemainsFiniteAndStable)
{
  constexpr unsigned int dim = 2;
  auto                   prm = make_variable_order_parameters<dim>();
  VariableKernelFD<dim>  kernel(prm);

  Point<dim> px;
  Point<dim> py;
  py[0] = 1e-6;

  const double value = kernel.kernel_value(px, py);
  ASSERT_TRUE(std::isfinite(value));
  EXPECT_GT(value, 0.0);
}

TEST(VariableKernelValueTest, SmallDistanceMatchesAsymptoticKernel)
{
  constexpr unsigned int dim = 2;
  auto                   prm = make_variable_order_parameters<dim>();
  VariableKernelFD<dim>  kernel(prm);

  Point<dim> px;
  Point<dim> py;
  py[0] = 1e-6;

  const double power =
    (prm->fractional_power_value(numbers::invalid_unsigned_int, px) +
     prm->fractional_power_value(numbers::invalid_unsigned_int, py)) /
    2.0;
  const double nu    = dim / 2.0 + power;
  const double r     = px.distance(py);
  const double kappa = prm->constants.kappa;

  const double coe = 0.5 * std::pow(2.0, 1.0 - dim / 2.0 + power) *
                     std::pow(kappa, dim / 2.0 + power) /
                     std::pow(numbers::PI, dim / 2.0) /
                     std::fabs(gsl_sf_gamma(-power));
  const double bessel_asymp =
    std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) * std::pow(kappa * r, -nu);
  const double expected = coe * bessel_asymp / std::pow(r, nu);

  const double value = kernel.kernel_value(px, py);

  ASSERT_TRUE(std::isfinite(value));
  EXPECT_NEAR(value, expected, std::abs(expected) * 1e-10);
}