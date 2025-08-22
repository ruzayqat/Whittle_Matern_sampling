#include <deal.II/base/mpi.h>

#include <deal.II/numerics/data_out.h>

#include <FractionalVO/gmsh_ellipse.h>
#include <FractionalVO/mg_tools.h>
#include <FractionalVO/mpi_variable_order.h>

using namespace dealii;


template <int dim>
void
run_multigrid(std::shared_ptr<TestParameters<dim>> prm)
{
  unsigned int min_level = prm->multigrid_parameters.min_level;
  unsigned int max_level = prm->multigrid_parameters.max_level;

  AssertThrow(min_level < max_level,
              ExcMessage("The multigrid min level should be"
                         "less that max level!"));

  VOMultigridSolver<dim> mg_problem(min_level, max_level, prm);
  // const auto mpi_communicator = mg_problem[min_level].get_mpi_communicator();

  mg_problem.initialize();
  mg_problem.solve();
  mg_problem.post_process();
}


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

      prm->initialize(RESOURCE_DIR "/tests/mpi_main_elliptic.prm",
                      RESOURCE_DIR "/tests/used_mpi_main_elliptic.prm");


      // Swap the major and minor axis if the minor is larger than the
      // major. Then rotation angle is set to be alpha+pi/2;
      if (prm->ellipse_parameters.major_length <
          prm->ellipse_parameters.minor_length)
        {
          if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
            {
              std::cout
                << "Note: the major axis is smaller than the minor one. \n";
              std::cout << "Note: the two axis are now swapped.\n";
            }

          std::swap(prm->ellipse_parameters.major_length,
                    prm->ellipse_parameters.minor_length);
          // std::cout << "Major: " << prm->ellipse_parameters.major_length
          //           << std::endl;
          // std::cout << "Minor: " << prm->ellipse_parameters.minor_length
          //           << std::endl;
          prm->ellipse_parameters.theta += numbers::PI_2;
        }

      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        {
          ProblemEllipse::get_gmsh_grid<2>(prm);
        }
      MPI_Barrier(MPI_COMM_WORLD);



      if (prm->solver_parameters.precondition_type == "mg")
        run_multigrid<dim>(prm);
      else
        {
          MPIVariableOrder<dim> problem(prm);

          problem.run();
          // problem.get_timer().print_summary();
        }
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