#include <deal.II/base/mpi.h>

#include <gsl/gsl_errno.h>
#include <gtest/gtest.h>

int
main(int argc, char *argv[])
{
  using namespace dealii;
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  ::testing::InitGoogleTest(&argc, argv);

  // // Disable GSL's default error handler so underflow/overflow do not abort
  // the
  // // process. GSL functions will return error codes or special values
  // instead. gsl_set_error_handler_off();

  // // if (argc > 2)
  // {
  //   std::cout << "PID: " << ::getpid() << " -- Waiting for [Enter]"
  //             << std::endl;
  //   if (std::cin.get() == '\n')
  //     {};
  // }

  try
    {
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        {
          std::cout
            << "-------------------------------------------------------\n";
          std::cout << "Number of MPI processes               : "
                    << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)
                    << std::endl;
          std::cout
            << "-------------------------------------------------------\n";
        }


      ::testing::TestEventListeners &listeners =
        ::testing::UnitTest::GetInstance()->listeners();

      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) != 0)
        {
          delete listeners.Release(listeners.default_result_printer());
        }
      return RUN_ALL_TESTS();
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