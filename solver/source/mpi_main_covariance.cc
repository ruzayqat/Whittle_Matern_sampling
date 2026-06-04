#include <deal.II/base/mpi.h>

#include <FractionalVO/mpi_variable_order.h>

#include <iostream>
#include <string>

using namespace dealii;

// Inverse-problem driver: assemble the variable-order operator A(theta) for the
// parameters in the given .prm file, then compute and write the covariance
// Sigma_obs = P A^{-1} M A^{-1} P^T at the observation DoFs (and export the
// interior DoF support points for station selection).
//
// Usage:
//   mpi_main_covariance <parameter_file.prm> [used_parameter_file.prm]
int
main(int argc, char *argv[])
{
  try
    {
      Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

      const unsigned int dim = 2;
      auto               prm = std::make_shared<TestParameters<dim>>();

      const std::string prm_file =
        (argc > 1) ? std::string(argv[1]) :
                     std::string(RESOURCE_DIR "/tests/mpi_main_cube.prm");
      const std::string used_prm_file =
        (argc > 2) ? std::string(argv[2]) : std::string("used_covariance.prm");

      prm->initialize(prm_file, used_prm_file);

      MPIVariableOrder<dim> problem(prm);
      problem.run_covariance();
    }
  catch (std::exception &exc)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Exception on processing: " << std::endl
                << exc.what() << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << std::endl
                << std::endl
                << "----------------------------------------------------"
                << std::endl;
      std::cerr << "Unknown exception!" << std::endl
                << "Aborting!" << std::endl
                << "----------------------------------------------------"
                << std::endl;
      return 1;
    }

  return 0;
}
