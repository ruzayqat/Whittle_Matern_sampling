#include "deal.II/grid/grid_in.h"
#include "deal.II/grid/grid_out.h"

#include <deal.II/numerics/data_out.h>

#include <gtest/gtest.h>

#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"

using namespace dealii;

TEST(MPIConvergenceTest, TestRun)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_convergence_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_convergence_test.prm");

  MPIVariableOrder<dim> problem(prm);

  problem.run_disk();
  problem.get_timer().print_summary();
}

TEST(MPIConvergenceTest, TestGmsh)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_convergence_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_convergence_test.prm");

  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    ProblemEllipse::get_gmsh_disk(prm);

  // MPIVariableOrder<dim> problem(prm);
  // problem.make_grid();

  // std::cout << "TEST" << std::endl;

  // auto &dof_handler = problem.get_dof_handler();

  // dof_handler.distribute_dofs(problem.get_fe());
  // auto       &triangulation = problem.get_triangulation();
  // const auto &mapping       = problem.get_fe_mapping();
  // {
  //   DataOut<dim> data_out;
  //   data_out.attach_dof_handler(dof_handler);

  //   Vector<float> subdomain(triangulation.n_active_cells());
  //   for (unsigned int i = 0; i < subdomain.size(); ++i)
  //     subdomain(i) = triangulation.locally_owned_subdomain();
  //   data_out.add_data_vector(subdomain, "subdomain");

  //   std::cout << "TEST" << std::endl;

  //   data_out.build_patches(mapping);

  //   data_out.write_vtu_with_pvtu_record("./", "mpi_grid", 0, MPI_COMM_WORLD);
  // }
}