#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/timer.h>

#include <deal.II/lac/generic_linear_algebra.h>

#include <gtest/gtest.h>

#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

#define FORCE_USE_OF_TRILINOS

namespace LA
{
#if defined(DEAL_II_WITH_PETSC) && !defined(DEAL_II_PETSC_WITH_COMPLEX) && \
  !(defined(DEAL_II_WITH_TRILINOS) && defined(FORCE_USE_OF_TRILINOS))
  using namespace dealii::LinearAlgebraPETSc;
#  define USE_PETSC_LA
#elif defined(DEAL_II_WITH_TRILINOS)
  using namespace dealii::LinearAlgebraTrilinos;
#else
#  error DEAL_II_WITH_PETSC or DEAL_II_WITH_TRILINOS required
#endif
} // namespace LA

#include <deal.II/base/conditional_ostream.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/utilities.h>

#include <deal.II/distributed/grid_refinement.h>
#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_accessor.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/tria_accessor.h>
#include <deal.II/grid/tria_iterator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_vector.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/matrix_creator.h>
#include <deal.II/numerics/vector_tools.h>

// Simplex.
#include <deal.II/distributed/fully_distributed_tria.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>

#include <fstream>
#include <iostream>

// Flag to toggle between hex and simplex.
// #define HEX

namespace Step40
{
  using namespace dealii;

  template <int dim>
  class LaplaceProblem
  {
  public:
    LaplaceProblem();

    void
    run();

  private:
    void
    setup_system();

    void
    assemble_system();

    void
    solve();

    void
    output_results() const;

    MPI_Comm mpi_communicator;

#ifdef HEX
    MappingQ<dim, dim>                        mapping;
    parallel::distributed::Triangulation<dim> triangulation;
    FE_Q<dim>                                 fe;
#else
    MappingFE<dim, dim>                            mapping;
    parallel::fullydistributed::Triangulation<dim> triangulation;
    FE_SimplexP<dim>                               fe;
#endif

    DoFHandler<dim> dof_handler;

    IndexSet locally_owned_dofs;
    IndexSet locally_relevant_dofs;

    AffineConstraints<double> constraints;

    LA::MPI::SparseMatrix                       system_matrix;
    LA::MPI::SparseMatrix                       mass_matrix;
    LA::MPI::Vector                             locally_relevant_solution;
    LA::MPI::Vector                             system_rhs;
    ConditionalOStream                          pcout;
    spde::DistributedRandomVectorGenerator<dim> random_vector_generator;
  };

  template <int dim>
  LaplaceProblem<dim>::LaplaceProblem()
    : mpi_communicator(MPI_COMM_WORLD)
#ifdef HEX
    , mapping(1)
    , triangulation(mpi_communicator,
                    typename Triangulation<dim>::MeshSmoothing(
                      Triangulation<dim>::smoothing_on_refinement |
                      Triangulation<dim>::smoothing_on_coarsening))
#else
    , mapping(FE_SimplexP<dim>(1))
    , triangulation(mpi_communicator)
#endif
    , fe(1)
    , dof_handler(triangulation)
    , pcout(std::cout, Utilities::MPI::this_mpi_process(mpi_communicator) == 0)
    , random_vector_generator(mpi_communicator, 0, 1)
  {}

  template <int dim>
  void
  LaplaceProblem<dim>::setup_system()
  {
    dof_handler.distribute_dofs(fe);

    locally_owned_dofs = dof_handler.locally_owned_dofs();
    locally_relevant_dofs =
      DoFTools::extract_locally_relevant_dofs(dof_handler);

    locally_relevant_solution.reinit(locally_owned_dofs,
                                     locally_relevant_dofs,
                                     mpi_communicator);
    system_rhs.reinit(locally_owned_dofs, mpi_communicator);

    constraints.clear();
    constraints.reinit(locally_relevant_dofs);
    DoFTools::make_hanging_node_constraints(dof_handler, constraints);
    VectorTools::interpolate_boundary_values(
      mapping, dof_handler, 0, Functions::ZeroFunction<dim>(), constraints);
    constraints.close();

    DynamicSparsityPattern dsp(locally_relevant_dofs);

    DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               dof_handler.locally_owned_dofs(),
                                               mpi_communicator,
                                               locally_relevant_dofs);

    system_matrix.reinit(locally_owned_dofs,
                         locally_owned_dofs,
                         dsp,
                         mpi_communicator);
    mass_matrix.reinit(locally_owned_dofs,
                       locally_owned_dofs,
                       dsp,
                       mpi_communicator);
  }

  template <int dim>
  void
  LaplaceProblem<dim>::assemble_system()
  {
#ifdef HEX
    const QGauss<dim> quadrature_formula(fe.degree + 1);
#else
    const QGaussSimplex<dim> quadrature_formula(fe.degree + 1);
#endif

    FEValues<dim> fe_values(mapping,
                            fe,
                            quadrature_formula,
                            update_values | update_gradients |
                              update_JxW_values);

    const unsigned int dofs_per_cell = fe.n_dofs_per_cell();
    const unsigned int n_q_points    = quadrature_formula.size();

    FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
    FullMatrix<double> cell_mass(dofs_per_cell, dofs_per_cell);


    std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators() |
                              IteratorFilters::LocallyOwnedCell())
      {
        cell_matrix = 0.;
        cell_mass   = 0.;

        fe_values.reinit(cell);

        for (unsigned int q_point = 0; q_point < n_q_points; ++q_point)
          {
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              {
                for (unsigned int j = 0; j < dofs_per_cell; ++j)
                  {
                    cell_matrix(i, j) += fe_values.shape_grad(i, q_point) *
                                           fe_values.shape_grad(j, q_point) *
                                           fe_values.JxW(q_point) +
                                         fe_values.shape_value(i, q_point) *
                                           fe_values.shape_value(j, q_point) *
                                           fe_values.JxW(q_point);

                    cell_mass(i, j) += fe_values.shape_value(i, q_point) *
                                       fe_values.shape_value(j, q_point) *
                                       fe_values.JxW(q_point);
                  }
              }
          }

        cell->get_dof_indices(local_dof_indices);
        constraints.distribute_local_to_global(cell_matrix,
                                               local_dof_indices,
                                               system_matrix);
        constraints.distribute_local_to_global(cell_mass,
                                               local_dof_indices,
                                               mass_matrix);
      }

    system_matrix.compress(VectorOperation::add);
    mass_matrix.compress(VectorOperation::add);
  }

  template <int dim>
  void
  LaplaceProblem<dim>::solve()
  {
    LA::MPI::Vector completely_distributed_solution(locally_owned_dofs,
                                                    mpi_communicator);

    SolverControl solver_control(dof_handler.n_dofs(), 1e-12);

#ifdef USE_PETSC_LA
    LA::SolverCG solver(solver_control, mpi_communicator);
#else
    LA::SolverCG             solver(solver_control);
#endif

    LA::MPI::PreconditionAMG preconditioner;

    LA::MPI::PreconditionAMG::AdditionalData data;

#ifdef USE_PETSC_LA
    data.symmetric_operator = true;
#else
    /* Trilinos defaults are good */
#endif
    preconditioner.initialize(system_matrix, data);

    solver.solve(system_matrix,
                 completely_distributed_solution,
                 system_rhs,
                 preconditioner);
    constraints.distribute(completely_distributed_solution);

    locally_relevant_solution = completely_distributed_solution;
  }

  template <int dim>
  void
  LaplaceProblem<dim>::output_results() const
  {
    DataOut<dim> data_out;
    data_out.attach_dof_handler(dof_handler);
    data_out.add_data_vector(locally_relevant_solution, "u");

    Vector<float> subdomain(triangulation.n_active_cells());
    for (unsigned int i = 0; i < subdomain.size(); ++i)
      subdomain(i) = triangulation.locally_owned_subdomain();
    data_out.add_data_vector(subdomain, "subdomain");

    data_out.build_patches(mapping);

    data_out.write_vtu_with_pvtu_record(
      "./", "solution", 0, mpi_communicator, 2, 8);
  }

  template <int dim>
  void
  LaplaceProblem<dim>::run()
  {
    deallog << "Running "
            << " on " << Utilities::MPI::n_mpi_processes(mpi_communicator)
            << " MPI rank(s)..." << std::endl;

    unsigned int m          = 1000;
    unsigned int n          = 1000;
    double       sum        = 0;
    const double pi_squared = numbers::PI * numbers::PI;
    for (unsigned int i = 1; i <= m; ++i)
      {
        for (unsigned int j = 1; j <= n; ++j)
          {
            const double denom = pi_squared * (j * j + i * i) + 1;
            sum += 1.0 / (denom * denom);
          }
      }

    const unsigned int n_subdivisions = 64;
    Point<dim>         a, b;

    switch (dim)
      {
        case 1:
          a = Point<dim>(0);
          b = Point<dim>(1);
          break;
        case 2:
          a = Point<dim>(0, 0);
          b = Point<dim>(1, 1);
          break;
        case 3:
          a = Point<dim>(0, 0, 0);
          b = Point<dim>(1, 1, 1);
          break;
        default:
          Assert(false, ExcInternalError());
      }

#ifdef HEX
    GridGenerator::subdivided_hyper_rectangle(
      triangulation, std::vector<unsigned int>(dim, n_subdivisions), a, b);
#else
    auto construction_data = TriangulationDescription::Utilities::
      create_description_from_triangulation_in_groups<dim, dim>(
        [n_subdivisions, a, b](Triangulation<dim> &tria_serial) {
          GridGenerator::subdivided_hyper_rectangle_with_simplices(
            tria_serial, std::vector<unsigned int>(dim, n_subdivisions), a, b);
        },
        [](Triangulation<dim> &tria_serial,
           const MPI_Comm      mpi_comm,
           const unsigned int /* group_size */) {
          GridTools::partition_triangulation(
            Utilities::MPI::n_mpi_processes(mpi_comm), tria_serial);
        },
        mpi_communicator,
        1);
    triangulation.create_triangulation(construction_data);
#endif

    setup_system();
    pcout << "   Number of active cells:       "
          << triangulation.n_global_active_cells() << std::endl
          << "   Number of degrees of freedom: " << dof_handler.n_dofs()
          << std::endl;
    assemble_system();

    double       approx     = 0;
    unsigned int n_sampling = 1000;


    for (unsigned int kk = 0; kk < n_sampling; ++kk)
      {
        random_vector_generator.get_distributed_random_rhs(dof_handler,
                                                           constraints,
                                                           system_rhs);
        solve();
        LA::MPI::Vector locally_owned_solution(locally_owned_dofs,
                                               mpi_communicator);
        locally_owned_solution = locally_relevant_solution;
        locally_owned_solution.compress(VectorOperation::insert);
        approx += mass_matrix.matrix_scalar_product(locally_owned_solution,
                                                    locally_owned_solution);
      }
    approx /= n_sampling;

    pcout << "   Approximation: " << approx << std::endl;
    pcout << "   Exact: " << sum << std::endl;
    pcout << "   Error: " << std::abs(approx - sum) << std::endl;

    // if (Utilities::MPI::n_mpi_processes(mpi_communicator) <= 32)
    //   {
    //     output_results();
    //   }
  }
} // namespace Step40

TEST(MPIRandomVectorTest, TestRun)
{
  Step40::LaplaceProblem<2> problem;
  problem.run();
}

TEST(MPIRandomVectorTest, DistributedRandomVector)
{
  using namespace dealii;
  MPI_Comm mpi_comm(MPI_COMM_WORLD);

  spde::DistributedRandomVectorGenerator<2> rvg(mpi_comm, 0, 1);
  int rank      = Utilities::MPI::this_mpi_process(mpi_comm);
  int n_process = Utilities::MPI::n_mpi_processes(mpi_comm);


  int                 total_size = 16;
  int                 local_size = total_size / n_process;
  std::vector<double> global_random_vector(total_size);
  std::vector<double> random_vector(local_size);
  for (unsigned int i = 0; i < global_random_vector.size(); ++i)
    global_random_vector[i] = rvg.get_random_number();
  if (rank == 0)
    {
      // Create and initialize the full vector on process 0
      for (int i = 0; i < local_size; ++i)
        {
          random_vector[i] = global_random_vector[i]; // Example data
        }
      // Send the second half (indices 50-99) to process 1
      for (int r = 1; r < n_process; ++r)
        {
          MPI_Send(global_random_vector.data() +
                     r * local_size, // Address of the second half
                   local_size,       // Number of elements (50)
                   MPI_DOUBLE,       // Data type
                   r,                // Destination rank (process 1)
                   0,                // Message tag
                   MPI_COMM_WORLD);
        }
    }
  else
    {
      // Receive the second half from process 0
      MPI_Recv(random_vector.data(), // Buffer to store received data
               local_size,           // Expected number of elements (50)
               MPI_DOUBLE,           // Data type
               0,                    // Source rank (process 0)
               0,                    // Message tag
               MPI_COMM_WORLD,
               MPI_STATUS_IGNORE); // Optional status
    }
  if (rank == 1)
    for (int i = 0; i < local_size; ++i)
      std::cout << random_vector[i] << "   ";
  std::cout << std::endl;
}

TEST(MPIRandomVectorTest, DistributedRandomVector2)
{
  using namespace dealii;
  MPI_Comm mpi_comm(MPI_COMM_WORLD);

  spde::DistributedRandomVectorGenerator<2> rvg(mpi_comm, 0, 1);
  int          rank      = Utilities::MPI::this_mpi_process(mpi_comm);
  unsigned int n_process = Utilities::MPI::n_mpi_processes(mpi_comm);


  unsigned int        total_size = 100000000;
  unsigned int        local_size = total_size / n_process;
  std::vector<double> global_random_vector(total_size);
  std::vector<double> random_vector(local_size);
  for (unsigned int i = 0; i < global_random_vector.size(); ++i)
    global_random_vector[i] = rvg.get_random_number();

  double mean = 0;
  for (unsigned int i = 0; i < total_size; ++i)
    mean += global_random_vector[i];
  double global_mean = Utilities::MPI::sum(mean, mpi_comm);

  global_mean /= total_size * n_process;

  double stdv = 0;
  for (unsigned int i = 0; i < total_size; ++i)
    {
      double diff = global_mean - global_random_vector[i];
      stdv += diff * diff;
    }
  double global_stdv = Utilities::MPI::sum(stdv, mpi_comm);
  global_stdv        = sqrt(global_stdv / (total_size * n_process));

  if (rank == 0)
    {
      std::cout << "MEAN: " << global_mean << std::endl;
      std::cout << "STDV: " << global_stdv << std::endl;
    }
}

TEST(MPIRandomVectorTest, DiskTest)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_random_tests.prm",
                  RESOURCE_DIR "/tests/used_mpi_random_tests.prm");

  MPIVariableOrder<dim> problem(prm);

  problem.run_random_problem();
  problem.get_timer().print_summary();
}