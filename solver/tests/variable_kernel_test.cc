#include <deal.II/base/point.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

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

  template <int dim>
  std::shared_ptr<TestParameters<dim>>
  make_constant_power_parameters(const double power)
  {
    auto prm = make_variable_order_parameters<dim>();

    prm->enter_subsection("Fractional Power Function");
    prm->set("Function constants", "");
    prm->set("Function expression", std::to_string(power));
    prm->set("Variable names", "x,y,t");
    prm->fractional_power.parse_parameters(*prm);
    prm->leave_subsection();

    return prm;
  }

  double
  coefficient_2d(const double power, const double kappa)
  {
    return 0.5 * std::pow(2.0, power) * std::pow(kappa, 1.0 + power) /
           numbers::PI / std::fabs(gsl_sf_gamma(-power));
  }

  double
  riesz_coefficient_2d(const double power)
  {
    return std::pow(2.0, 2.0 * power - 1.0) * gsl_sf_gamma(1.0 + power) /
           numbers::PI / std::fabs(gsl_sf_gamma(-power));
  }

  double
  riesz_kernel_2d(const double power, const double distance)
  {
    return riesz_coefficient_2d(power) / std::pow(distance, 2.0 + 2.0 * power);
  }

  double
  asymptotic_ratio_2d()
  {
    return 1.0;
  }

  double
  desingularized_limit_2d(const double power, const double kappa)
  {
    const double nu = 1.0 + power;
    return coefficient_2d(power, kappa) * std::pow(2.0, nu - 1.0) *
           gsl_sf_gamma(nu) * std::pow(kappa, -nu);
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

TEST(DesingularizedVariableKernelValueTest, CoincidentPointMatchesFiniteLimit)
{
  constexpr unsigned int dim   = 2;
  constexpr double       power = 0.99;
  auto                   prm   = make_constant_power_parameters<dim>(power);
  DesingularizedVariableKernel<dim> kernel(prm);

  Point<dim>   px;
  const double expected = desingularized_limit_2d(power, prm->constants.kappa);
  const double value    = kernel.kernel_value(px, px);

  ASSERT_TRUE(std::isfinite(value));
  EXPECT_GT(value, 0.0);
  EXPECT_NEAR(value, expected, std::abs(expected) * 1e-12);
}

TEST(DesingularizedVariableKernelValueTest,
     MatchesSingularKernelTimesRegularizingPower)
{
  constexpr unsigned int      dim       = 2;
  constexpr double            power     = 0.7;
  const std::array<double, 4> distances = {1e-3, 1e-2, 1e-1, 5e-1};

  auto                  prm = make_constant_power_parameters<dim>(power);
  VariableKernelFD<dim> singular_kernel(prm);
  DesingularizedVariableKernel<dim> desingularized_kernel(prm);

  Point<dim> px;
  for (const double r : distances)
    {
      Point<dim> py;
      py[0] = r;

      const double singular_value = singular_kernel.kernel_value(px, py);
      const double scaled_value =
        singular_value * std::pow(r, dim + 2.0 * power);
      const double desingularized_value =
        desingularized_kernel.kernel_value(px, py);

      ASSERT_TRUE(std::isfinite(singular_value)) << "r=" << r;
      ASSERT_TRUE(std::isfinite(desingularized_value)) << "r=" << r;
      EXPECT_NEAR(desingularized_value,
                  scaled_value,
                  std::abs(scaled_value) * 1e-12)
        << "r=" << r;
    }
}

TEST(DesingularizedVariableKernelValueTest, SmallDistanceRemainsFinite)
{
  constexpr unsigned int      dim       = 2;
  constexpr double            power     = 0.99;
  const std::array<double, 4> distances = {1e-12, 1e-10, 1e-8, 1e-6};

  auto prm = make_constant_power_parameters<dim>(power);
  DesingularizedVariableKernel<dim> kernel(prm);
  const double                      expected_limit =
    desingularized_limit_2d(power, prm->constants.kappa);

  Point<dim> px;
  for (const double r : distances)
    {
      Point<dim> py;
      py[0] = r;

      const double value = kernel.kernel_value(px, py);
      ASSERT_TRUE(std::isfinite(value)) << "r=" << r;
      EXPECT_GT(value, 0.0) << "r=" << r;
      EXPECT_NEAR(value, expected_limit, std::abs(expected_limit) * 1e-10)
        << "r=" << r;
    }
}

TEST(VariableKernelBoundaryPowerTest, CoefficientStaysFiniteNearBounds)
{
  constexpr double            kappa  = 1.0;
  const std::array<double, 6> powers = {
    1e-6, 1e-4, 1e-2, 1.0 - 1e-2, 1.0 - 1e-4, 1.0 - 1e-6};

  for (const double power : powers)
    {
      const double coe = coefficient_2d(power, kappa);
      EXPECT_TRUE(std::isfinite(coe)) << "power=" << power;
      EXPECT_GT(coe, 0.0) << "power=" << power;
      EXPECT_GT(coe, 1e-20) << "power=" << power;
    }
}

TEST(VariableKernelBoundaryPowerTest, ModifiedBesselIsFiniteNearBounds)
{
  const std::array<double, 6> powers = {
    1e-6, 1e-4, 1e-2, 1.0 - 1e-2, 1.0 - 1e-4, 1.0 - 1e-6};
  const std::array<double, 5> z_values = {1e-10, 1e-6, 1e-2, 1.0, 10.0};

  for (const double power : powers)
    {
      const double nu = 1.0 + power;
      for (const double z : z_values)
        {
          const double value = besselk_modified(nu, z);
          EXPECT_TRUE(std::isfinite(value)) << "power=" << power << " z=" << z;
          EXPECT_GT(value, 0.0) << "power=" << power << " z=" << z;
        }
    }
}

TEST(VariableKernelBoundaryPowerTest, KernelRemainsFiniteAcrossDistanceSweep)
{
  constexpr unsigned int      dim    = 2;
  const std::array<double, 6> powers = {
    1e-6, 1e-4, 1e-2, 1.0 - 1e-2, 1.0 - 1e-4, 1.0 - 1e-6};
  const std::array<double, 5> distances = {1e-6, 1e-4, 1e-2, 1e-1, 1.0};

  Point<dim> px;
  for (const double power : powers)
    {
      auto                  prm = make_constant_power_parameters<dim>(power);
      VariableKernelFD<dim> kernel(prm);

      std::vector<double> values;
      values.reserve(distances.size());

      for (const double r : distances)
        {
          Point<dim> py;
          py[0] = r;

          const double value = kernel.kernel_value(px, py);
          EXPECT_TRUE(std::isfinite(value)) << "power=" << power << " r=" << r;
          EXPECT_GT(value, 0.0) << "power=" << power << " r=" << r;
          values.push_back(value);
        }

      for (std::size_t i = 1; i < values.size(); ++i)
        EXPECT_LE(values[i], values[i - 1] * 1.000001)
          << "power=" << power << " i=" << i;
    }
}

TEST(VariableKernelBoundaryPowerTest, KernelSensitivityNearBoundsIsBounded)
{
  constexpr unsigned int dim         = 2;
  constexpr double       ratio_bound = 250.0;

  const std::array<std::pair<double, double>, 2> near_pairs = {
    std::make_pair(1e-6, 1e-4), std::make_pair(1.0 - 1e-6, 1.0 - 1e-4)};
  const std::array<double, 4> distances = {1e-6, 1e-4, 1e-2, 1e-1};

  Point<dim> px;
  for (const auto &power_pair : near_pairs)
    {
      auto prm_a = make_constant_power_parameters<dim>(power_pair.first);
      auto prm_b = make_constant_power_parameters<dim>(power_pair.second);
      VariableKernelFD<dim> kernel_a(prm_a);
      VariableKernelFD<dim> kernel_b(prm_b);

      for (const double r : distances)
        {
          Point<dim> py;
          py[0] = r;

          const double va = kernel_a.kernel_value(px, py);
          const double vb = kernel_b.kernel_value(px, py);

          ASSERT_TRUE(std::isfinite(va));
          ASSERT_TRUE(std::isfinite(vb));

          const double vmin = std::min(std::fabs(va), std::fabs(vb));
          const double vmax = std::max(std::fabs(va), std::fabs(vb));
          ASSERT_GT(vmin, 0.0);

          const double ratio = vmax / vmin;
          EXPECT_LE(ratio, ratio_bound) << "pair=(" << power_pair.first << ","
                                        << power_pair.second << ") r=" << r;
        }
    }
}

TEST(VariableKernelBoundaryPowerTest, Power099VerySmallDistance)
{
  constexpr unsigned int      dim       = 2;
  constexpr double            power     = 0.99;
  const std::array<double, 4> distances = {1e-12, 1e-10, 1e-8, 1e-6};

  auto                  prm = make_constant_power_parameters<dim>(power);
  VariableKernelFD<dim> kernel(prm);

  Point<dim>   px;
  const double kappa = prm->constants.kappa;
  const double nu    = dim / 2.0 + power;

  const double coe = 0.5 * std::pow(2.0, 1.0 - dim / 2.0 + power) *
                     std::pow(kappa, dim / 2.0 + power) /
                     std::pow(numbers::PI, dim / 2.0) /
                     std::fabs(gsl_sf_gamma(-power));

  std::vector<double> values;
  values.reserve(distances.size());

  for (const double r : distances)
    {
      Point<dim> py;
      py[0] = r;

      const double value = kernel.kernel_value(px, py);
      ASSERT_TRUE(std::isfinite(value)) << "r=" << r;
      ASSERT_GT(value, 0.0) << "r=" << r;

      const double bessel_asymp =
        std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) * std::pow(kappa * r, -nu);
      const double expected = coe * bessel_asymp / std::pow(r, nu);

      ASSERT_TRUE(std::isfinite(expected)) << "r=" << r;
      EXPECT_NEAR(value, expected, std::abs(expected) * 1e-10) << "r=" << r;

      values.push_back(value);
    }

  for (std::size_t i = 1; i < values.size(); ++i)
    EXPECT_LE(values[i], values[i - 1] * 1.000001) << "i=" << i;
}

TEST(VariableKernelFunctionTest, QuadKernelMatchesCoreKernelForPower099)
{
  constexpr unsigned int      dim       = 2;
  constexpr double            power     = 0.99;
  const std::array<double, 4> distances = {1e-12, 1e-10, 1e-8, 1e-6};

  auto                  prm = make_constant_power_parameters<dim>(power);
  VariableKernelFD<dim> core_kernel(prm);
  VariableQuadFD<dim>   quad_kernel(prm);

  for (const double r : distances)
    {
      double x[dim] = {0.0, 0.0};
      double y[dim] = {r, 0.0};

      Point<dim> px;
      Point<dim> py;
      py[0] = r;

      const double value_quad = quad_kernel(x, y);
      const double value_core = core_kernel.kernel_value(px, py);

      ASSERT_TRUE(std::isfinite(value_quad)) << "r=" << r;
      ASSERT_TRUE(std::isfinite(value_core)) << "r=" << r;
      EXPECT_GT(value_quad, 0.0) << "r=" << r;

      EXPECT_NEAR(value_quad, value_core, std::abs(value_core) * 1e-13)
        << "r=" << r;
    }
}

TEST(VariableKernelFunctionTest, QuadKernelIsSymmetricForPower099)
{
  constexpr unsigned int dim   = 2;
  constexpr double       power = 0.99;

  auto                prm = make_constant_power_parameters<dim>(power);
  VariableQuadFD<dim> quad_kernel(prm);

  double x[dim] = {0.0, 0.0};
  double y[dim] = {1e-8, 2e-8};

  const double kxy = quad_kernel(x, y);
  const double kyx = quad_kernel(y, x);

  ASSERT_TRUE(std::isfinite(kxy));
  ASSERT_TRUE(std::isfinite(kyx));
  EXPECT_GT(kxy, 0.0);
  EXPECT_GT(kyx, 0.0);
  EXPECT_NEAR(kxy, kyx, std::max(std::abs(kxy), std::abs(kyx)) * 1e-13);
}

TEST(VariableKernelAsymptoticTest, BesselVsRieszMultiSweep2D)
{
  constexpr unsigned int dim             = 2;
  constexpr unsigned int distance_count  = 200;
  constexpr double       min_distance    = 1e-6;
  constexpr double       max_distance    = 5e-1;
  constexpr double       max_rel_bound   = 10.0;
  constexpr double       mean_rel_bound  = 1.0;
  constexpr double       min_ratio_bound = 1e-2;
  constexpr double       max_ratio_bound = 1e2;

  const std::array<double, 5> powers = {0.1, 0.3, 0.5, 0.8, 0.99};
  const std::array<double, 6> kappas = {1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8};

  std::vector<double> distances(distance_count);
  for (unsigned int i = 0; i < distance_count; ++i)
    {
      const double t =
        static_cast<double>(i) / static_cast<double>(distance_count - 1);
      distances[i] = min_distance + t * (max_distance - min_distance);
    }

  std::cout << "\nBessel vs Riesz sweep (2D Euclidean geometry)\n";
  std::cout << "Distances (2D x-axis sweep): [" << min_distance << ", "
            << max_distance << "] with " << distance_count << " samples\n";

  for (const double power : powers)
    {
      auto prm = make_constant_power_parameters<dim>(power);

      std::cout << "\n2D power s = " << std::fixed << std::setprecision(2)
                << power << "\n";
      std::cout << std::setw(12) << "kappa" << std::setw(18) << "max_rel_err"
                << std::setw(18) << "mean_rel_err" << std::setw(18)
                << "mean_bessel/riesz" << std::setw(18) << "asym_ratio_2d"
                << "\n";

      for (const double kappa : kappas)
        {
          prm->constants.kappa = kappa;
          VariableKernelFD<dim> kernel(prm);

          Point<dim> px;
          px[0]                            = 0.0;
          px[1]                            = 0.0;
          double max_rel_err               = 0.0;
          double sum_rel_err               = 0.0;
          double sum_bessel_to_riesz_ratio = 0.0;

          for (const double distance : distances)
            {
              Point<dim> py;
              py[0] = distance;
              py[1] = 0.0;

              const double bessel_value = kernel.kernel_value(px, py);
              const double riesz_value  = riesz_kernel_2d(power, distance);

              SCOPED_TRACE("power=" + std::to_string(power) +
                           " kappa=" + std::to_string(kappa) +
                           " r=" + std::to_string(distance));

              ASSERT_TRUE(std::isfinite(bessel_value));
              ASSERT_TRUE(std::isfinite(riesz_value));
              ASSERT_GT(bessel_value, 0.0);
              ASSERT_GT(riesz_value, 0.0);

              const double rel_err =
                std::fabs(bessel_value - riesz_value) / riesz_value;
              const double ratio = bessel_value / riesz_value;

              max_rel_err = std::max(max_rel_err, rel_err);
              sum_rel_err += rel_err;
              sum_bessel_to_riesz_ratio += ratio;
            }

          const double mean_rel_err =
            sum_rel_err / static_cast<double>(distances.size());
          const double mean_bessel_to_riesz_ratio =
            sum_bessel_to_riesz_ratio / static_cast<double>(distances.size());
          const double asymptotic_ratio = asymptotic_ratio_2d();

          std::cout << std::scientific << std::setprecision(6) << std::setw(12)
                    << kappa << std::setw(18) << max_rel_err << std::setw(18)
                    << mean_rel_err << std::setw(18)
                    << mean_bessel_to_riesz_ratio << std::setw(18)
                    << asymptotic_ratio << "\n";

          EXPECT_TRUE(std::isfinite(max_rel_err));
          EXPECT_TRUE(std::isfinite(mean_rel_err));
          EXPECT_TRUE(std::isfinite(mean_bessel_to_riesz_ratio));
          EXPECT_LT(max_rel_err, max_rel_bound);
          EXPECT_LT(mean_rel_err, mean_rel_bound);
          EXPECT_GT(mean_bessel_to_riesz_ratio, min_ratio_bound);
          EXPECT_LT(mean_bessel_to_riesz_ratio, max_ratio_bound);
        }
    }
}