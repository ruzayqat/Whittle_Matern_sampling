#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>

#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;


TEST(MPIConcentricTest, GenerateSamples)
{
  const unsigned int dim = 2;

  const char        *env_level       = std::getenv("LEVEL");
  const char        *env_n_samples   = std::getenv("N_SAMPLES");
  const unsigned int requested_level = env_level ? std::atoi(env_level) : 2;
  const unsigned int level           = std::max(2u, requested_level);
  unsigned int       n_samples = env_n_samples ? std::atoi(env_n_samples) : 100;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_concentric_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_concentric_gen.prm");
  prm->triangulation_parameters.n_global_refinements =
    level + prm->triangulation_parameters.n_global_refinements;

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  std::filesystem::create_directories("output_results");

  if (rank == 0)
    {
      if (requested_level < level)
        std::cout << "GenerateSamples (concentric): requested level="
                  << requested_level << " is too coarse; using level=" << level
                  << std::endl;
      else
        std::cout << "GenerateSamples (concentric): level=" << level
                  << std::endl;

      std::cout << "  n_samples=" << n_samples << std::endl;
    }

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &far_field_constraints = problem.get_constraints();
  auto       &rhs                   = problem.get_rhs();
  auto       &solution              = problem.get_solution();

  if (rank == 0)
    std::cout << "  ndofs = " << dof_handler.n_dofs() << std::endl;

  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  TrilinosWrappers::MPI::Vector mean_solution(problem.get_locally_owned_dofs(),
                                              mpi_communicator);
  mean_solution = 0;

  for (unsigned int kk = 0; kk < n_samples; ++kk)
    {
      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();
      problem.output_results("concentric_sample_l" + std::to_string(level) +
                               "_" + std::to_string(kk),
                             "output_results/");
      mean_solution.add(1.0 / n_samples, solution);

      if (rank == 0 && ((kk + 1) % 10 == 0))
        std::cout << "  sample " << kk + 1 << "/" << n_samples << std::endl;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results("concentric_mean_l" + std::to_string(level),
                         "output_results/");

  if (rank == 0)
    std::cout << "GenerateSamples done." << std::endl;
}