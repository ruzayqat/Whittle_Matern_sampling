#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/numerics/data_out.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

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
                  RESOURCE_DIR "/tests/used_mpi_kappa_zero_test.prm.prm");

  MPIVariableOrder<dim> problem(prm);

  problem.make_grid();
  problem.setup_system();
  problem.compute_rhs();
  problem.assemble_system();
  problem.assemble_complement();
  problem.solve();
  problem.output_results();

  const double power = prm->fractional_power.value(Point<2>());
  const double coe =
    pow(2, -2. * power) / (std::tgamma(1 + power) * std::tgamma(1 + power));
  std::function<double(const Point<2> &)> test_sol_function =
    [&coe, &power](const Point<2> &p) {
      if (p.norm() < 1)
        return coe * pow(1 - p.norm() * p.norm(), power);
      else
        return 0.;
    };

  problem.compute_error(test_sol_function);

  // problem.get_timer().print_summary();
}
