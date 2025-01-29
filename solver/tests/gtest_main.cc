#include <deal.II/base/mpi.h>
#include <deal.II/base/multithread_info.h>

#include <gtest/gtest.h>

int
main(int argc, char *argv[])
{
  using namespace dealii;

  std::cout << "-------------------------------------------------------\n";
  std::cout << "Number of CPUs running for the tests   : "
            << MultithreadInfo::n_cores() << std::endl;
  std::cout << "Number of Threads running for the tests: "
            << MultithreadInfo::n_threads() << std::endl;
  std::cout << "-------------------------------------------------------\n";

  Utilities::MPI::MPI_InitFinalize mpi_initialization(
    argc, argv, MultithreadInfo::n_threads());
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}