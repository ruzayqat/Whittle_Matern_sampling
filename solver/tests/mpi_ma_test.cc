#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;


TEST(MPIMaTest, TestProblem)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_ma_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_ma_test.prm");

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  if (rank == 0)
    std::cout << "Constructing the discrete operator ... \n";

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();

  if (rank == 0)
    std::cout << "Performing MC simulation ... \n";

  unsigned int n_sampling = 10;

  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  TrilinosWrappers::MPI::Vector mean_solution(problem.get_locally_owned_dofs(),
                                              mpi_communicator);
  mean_solution = 0;

  std::vector<TrilinosWrappers::MPI::Vector> sampling_vector(
    n_sampling,
    TrilinosWrappers::MPI::Vector(problem.get_locally_owned_dofs(),
                                  mpi_communicator));

  int next_milestone = 0; // Next milestone percentage (0, 10, 20,...)

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      // Simulate work (replace with your actual workload)
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      // Calculate progress after current iteration (0-100)
      int current_percent = (100 * (kk + 1)) / n_sampling;

      // Print when reaching next milestone
      if (current_percent >= next_milestone)
        {
          std::cout << "\rProgress: " << next_milestone << "%" << std::flush;
          next_milestone += 5; // Update to next 10% milestone
        }

      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();
      problem.output_results("ma_field" + std::to_string(kk));
      mean_solution.add(1.0 / n_sampling, solution);
      sampling_vector[kk] = solution;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results("ma_field_mean");
}