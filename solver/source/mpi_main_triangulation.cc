#include <deal.II/base/mpi.h>

#include <deal.II/numerics/data_out.h>

#include <FractionalVO/gmsh_ellipse.h>
#include <FractionalVO/mg_tools.h>
#include <FractionalVO/mpi_variable_order.h>

using namespace dealii;

int
main(int argc, char *argv[])
{
  // #ifdef DEBUG
  //   // if (argc > 2)
  //   {
  //     std::cout << "PID: " << ::getpid() << " -- Waiting for [Enter]"
  //               << std::endl;
  //     if (std::cin.get() == '\n')
  //       {
  //       };
  //   }
  // #endif

  try
    {
      Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

      // if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      //   {
      //     std::cout
      //       << "-------------------------------------------------------\n";
      //     std::cout << "Number of CPUs running for the tests   : "
      //               << MultithreadInfo::n_cores() << std::endl;
      //     std::cout << "Number of Threads running for the tests: "
      //               << MultithreadInfo::n_threads() << std::endl;
      //     std::cout
      //       << "-------------------------------------------------------\n";
      //   }


      const unsigned int dim = 2;
      auto prm = std::make_shared<EllipticProblemParameters<dim>>();

      prm->initialize(RESOURCE_DIR "/tests/mpi_main_cube.prm",
                      RESOURCE_DIR "/tests/used_mpi_main_cube.prm");

      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        ProblemEllipse::get_gmsh_grid<2>(prm);
      MPI_Barrier(MPI_COMM_WORLD);

      MPIVariableOrder<dim> problem(prm);

      problem.run_triangulation();
      // problem.get_timer().print_summary();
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
