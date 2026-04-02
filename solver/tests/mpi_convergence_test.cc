#include <deal.II/base/convergence_table.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <cstdlib>
#include <fstream>
#include <iomanip>

#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"

using namespace dealii;

TEST(MPIConvergenceTest, TestExponentialFunction)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_exponential_function_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_exponential_function_test.prm");

  MPIVariableOrder<dim> problem(prm);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    ProblemEllipse::get_gmsh_disk(prm);

  problem.make_grid();
  problem.setup_system();

  // compute rhs with a given rhs function
  const double kappa = prm->constants.kappa;
  const double s     = prm->fractional_power.value(Point<dim>());

  {
    const double coe = gsl_sf_gamma((dim + 1.) / 2.) /
                       gsl_sf_gamma((dim + 1.) / 2. - s) / sqrt(numbers::PI) *
                       pow(2., s + 0.5) * pow(kappa, s + 0.5);

    std::function<double(const Point<dim> &)> rhs_function =
      [&coe, &kappa, &s](const Point<dim> &p) {
        const double x = p.norm();
        return coe * pow(x, 0.5 - s) * gsl_sf_bessel_Knu(s - 0.5, kappa * x);
      };

    auto       &rhs                   = problem.get_rhs();
    const auto &mapping               = problem.get_fe_mapping();
    const auto &fe                    = problem.get_fe();
    const auto &quadrature_formula    = problem.get_quadrature();
    const auto &far_field_constraints = problem.get_constraints();
    const auto &dof_handler           = problem.get_dof_handler();

    rhs = 0;
    FEValues<dim> fe_values(mapping,
                            fe,
                            quadrature_formula,
                            update_values | update_quadrature_points |
                              update_JxW_values);

    const unsigned int                   dofs_per_cell = fe.dofs_per_cell;
    std::vector<types::global_dof_index> local_indices(dofs_per_cell);

    Vector<double> cell_rhs(dofs_per_cell);
    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() != 1)
        {
          fe_values.reinit(cell);
          cell->get_dof_indices(local_indices);

          cell_rhs = 0;
          for (unsigned int q = 0; q < quadrature_formula.size(); ++q)
            {
              const double JxW        = fe_values.JxW(q);
              const auto   quad_point = fe_values.quadrature_point(q);
              const double f          = rhs_function(quad_point);

              for (unsigned int i = 0; i < dofs_per_cell; ++i)
                {
                  const double U = fe_values.shape_value(i, q);
                  cell_rhs[i] += U * f * JxW;
                }
            }
          far_field_constraints.distribute_local_to_global(cell_rhs,
                                                           local_indices,
                                                           rhs);
        }
    rhs.compress(VectorOperation::add);
    far_field_constraints.distribute(rhs);
  }
  problem.assemble_system();
  problem.assemble_complement();
  problem.solve();
  problem.output_results();

  const std::function<double(const Point<dim> &)> test_sol_function =
    [&kappa](const Point<dim> &p) { return exp(-kappa * p.norm()); };

  problem.compute_error(test_sol_function);

  // problem.get_timer().print_summary();
}

TEST(MPIConvergenceTest, TestKappaZero)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_kappa_zero_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_kappa_zero_test.prm");

  const double power = prm->fractional_power.value(Point<2>());
  const double coe =
    pow(2, -2. * power) / (std::tgamma(1 + power) * std::tgamma(1 + power));
  const double       expected_rate = std::min(power + 0.5, 1.0);
  const double       rate_tol      = 0.15;
  const unsigned int n_levels      = 3;

  std::function<double(const Point<2> &)> test_sol_function =
    [&coe, &power](const Point<2> &p) {
      if (p.norm() < 1)
        return coe * pow(1 - p.norm() * p.norm(), power);
      else
        return 0.;
    };

  auto compute_l2_error = [&](MPIVariableOrder<dim> &problem) {
    TrilinosWrappers::MPI::Vector locally_relevant_solution(
      problem.get_locally_owned_dofs(),
      problem.get_locally_relevant_dofs(),
      MPI_COMM_WORLD);
    locally_relevant_solution = problem.get_solution();

    auto sol_function = std::make_shared<ScalarFunctionFromFunctionObject<dim>>(
      test_sol_function);
    Vector<float> difference_per_cell_l2(
      problem.get_triangulation().n_active_cells());
    VectorTools::integrate_difference(problem.get_fe_mapping(),
                                      problem.get_dof_handler(),
                                      locally_relevant_solution,
                                      *sol_function,
                                      difference_per_cell_l2,
                                      QWitherdenVincentSimplex<dim>(2),
                                      VectorTools::L2_norm);
    return VectorTools::compute_global_error(problem.get_triangulation(),
                                             difference_per_cell_l2,
                                             VectorTools::L2_norm);
  };

  ConvergenceTable      table;
  std::vector<double>   l2_errors;
  std::vector<unsigned> dofs;

  const unsigned int base_ref =
    prm->triangulation_parameters.n_global_refinements;
  for (unsigned int level = 0; level < n_levels; ++level)
    {
      prm->triangulation_parameters.n_global_refinements = base_ref + level;

      MPIVariableOrder<dim> problem(prm);
      problem.make_grid();
      problem.setup_system();
      problem.compute_rhs();
      problem.assemble_system();
      problem.assemble_complement();
      problem.solve();

      const double l2_error = compute_l2_error(problem);
      l2_errors.push_back(l2_error);
      dofs.push_back(problem.get_n_global_dofs());

      table.add_value("level", level);
      table.add_value("dofs", dofs.back());
      table.add_value("l2_error", l2_error);

      if (level + 1 == n_levels)
        problem.output_results();
    }

  prm->triangulation_parameters.n_global_refinements = base_ref;

  table.evaluate_convergence_rates("l2_error",
                                   ConvergenceTable::reduction_rate_log2);
  table.set_precision("l2_error", 6);
  table.set_scientific("l2_error", true);

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    table.write_text(std::cout);

  ASSERT_GE(l2_errors.size(), 2u);
  const double observed_rate =
    std::log(l2_errors[l2_errors.size() - 2] / l2_errors.back()) /
    std::log(2.0);

  EXPECT_GE(observed_rate, expected_rate - rate_tol)
    << "Expected convergence rate >= " << (expected_rate - rate_tol)
    << " (expected min(s+1/2,1)=" << expected_rate << ")"
    << ", observed " << observed_rate;

  // problem.get_timer().print_summary();
}

TEST(MPIConvergenceTest, KappaZeroPlotData)
{
  const unsigned int dim = 2;

  // Read S_VALUE and LEVEL from environment variables.
  // The orchestration script sets these per invocation.
  const char *s_env     = std::getenv("S_VALUE");
  const char *level_env = std::getenv("LEVEL");
  ASSERT_NE(s_env, nullptr) << "Set S_VALUE env var (0.3, 0.5, or 0.7)";
  ASSERT_NE(level_env, nullptr) << "Set LEVEL env var (0, 1, 2, ...)";

  const double       s_val = std::stod(s_env);
  const unsigned int level = std::stoul(level_env);

  struct SConfig
  {
    double      s;
    std::string prm_file;
    std::string used_prm_file;
    std::string dat_file;
  };

  std::vector<SConfig> all_configs = {
    {0.3,
     RESOURCE_DIR "/tests/mpi_kappa_zero_s03_test.prm",
     RESOURCE_DIR "/tests/used_mpi_kappa_zero_s03_test.prm",
     RESOURCE_DIR "/latex/conv_kappa_zero_s03.dat"},
    {0.5,
     RESOURCE_DIR "/tests/mpi_kappa_zero_s05_test.prm",
     RESOURCE_DIR "/tests/used_mpi_kappa_zero_s05_test.prm",
     RESOURCE_DIR "/latex/conv_kappa_zero_s05.dat"},
    {0.7,
     RESOURCE_DIR "/tests/mpi_kappa_zero_test.prm",
     RESOURCE_DIR "/tests/used_mpi_kappa_zero_s07_test.prm",
     RESOURCE_DIR "/latex/conv_kappa_zero_s07.dat"},
  };

  // Find the config matching the requested s value
  const SConfig *cfg = nullptr;
  for (const auto &c : all_configs)
    if (std::abs(c.s - s_val) < 1e-10)
      cfg = &c;
  ASSERT_NE(cfg, nullptr) << "Unknown S_VALUE=" << s_val;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(cfg->prm_file, cfg->used_prm_file);

  const double power = cfg->s;
  const double coe =
    pow(2, -2. * power) / (std::tgamma(1 + power) * std::tgamma(1 + power));

  std::function<double(const Point<dim> &)> test_sol_function =
    [&coe, &power](const Point<dim> &p) {
      if (p.norm() < 1)
        return coe * pow(1 - p.norm() * p.norm(), power);
      else
        return 0.;
    };

  auto compute_l2_error = [&](MPIVariableOrder<dim> &problem) {
    TrilinosWrappers::MPI::Vector locally_relevant_solution(
      problem.get_locally_owned_dofs(),
      problem.get_locally_relevant_dofs(),
      MPI_COMM_WORLD);
    locally_relevant_solution = problem.get_solution();

    auto sol_function = std::make_shared<ScalarFunctionFromFunctionObject<dim>>(
      test_sol_function);
    Vector<float> difference_per_cell_l2(
      problem.get_triangulation().n_active_cells());
    VectorTools::integrate_difference(problem.get_fe_mapping(),
                                      problem.get_dof_handler(),
                                      locally_relevant_solution,
                                      *sol_function,
                                      difference_per_cell_l2,
                                      QWitherdenVincentSimplex<dim>(2),
                                      VectorTools::L2_norm);
    return VectorTools::compute_global_error(problem.get_triangulation(),
                                             difference_per_cell_l2,
                                             VectorTools::L2_norm);
  };

  const unsigned int base_ref =
    prm->triangulation_parameters.n_global_refinements;
  prm->triangulation_parameters.n_global_refinements = base_ref + level;

  MPIVariableOrder<dim> problem(prm);
  problem.make_grid();
  problem.setup_system();
  problem.compute_rhs();
  problem.assemble_system();
  problem.assemble_complement();
  problem.solve();

  const double       l2_error = compute_l2_error(problem);
  const unsigned int ndofs    = problem.get_n_global_dofs();

  prm->triangulation_parameters.n_global_refinements = base_ref;

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    {
      std::cout << "s=" << power << " level=" << level << " ndofs=" << ndofs
                << " l2_error=" << std::scientific << std::setprecision(8)
                << l2_error << std::endl;

      // Append to dat file
      std::ofstream out(cfg->dat_file, std::ios::app);
      out << ndofs << " " << std::scientific << std::setprecision(8) << l2_error
          << "\n";
      out.close();
    }
}
