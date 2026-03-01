#include <deal.II/base/mpi.h>

#include <gtest/gtest.h>

int
main(int argc, char *argv[])
{
  using namespace dealii;
  testing::InitGoogleTest(&argc, argv);
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

  // // if (argc > 2)
  // {
  //   std::cout << "PID: " << ::getpid() << " -- Waiting for [Enter]"
  //             << std::endl;
  //   if (std::cin.get() == '\n')
  //     {};
  // }


  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
    {
      std::cout << "-------------------------------------------------------\n";
      std::cout << "Number of MPI processes               : "
                << Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) << std::endl;
      std::cout << "-------------------------------------------------------\n";
    }


  ::testing::TestEventListeners &listeners =
    ::testing::UnitTest::GetInstance()->listeners();
  if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) != 0)
    {
      delete listeners.Release(listeners.default_result_printer());
    }
  return RUN_ALL_TESTS();
}