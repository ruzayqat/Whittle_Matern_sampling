#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/multigrid.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/grid/cell_id_translator.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>
#include <mkl_service.h>
#include <omp.h>

#include <chrono>
#include <map>

// Direct LAPACK / BLAS prototypes
extern "C"
{
  void dgetrf_(const int *m, const int *n, double *a, const int *lda,
               int *ipiv, int *info);
  void dgetri_(const int *n, double *a, const int *lda, const int *ipiv,
               double *work, const int *lwork, int *info);
  void dgemv_(const char *trans, int *m, int *n,
              double *alpha, const double *a, int *lda,
              const double *x, int *incx,
              double *beta, double *y, int *incy);
}

#include "FractionalVO/MGSmootherPrimitive.h"
#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;


// ---------------------------------------------------------------------------
// Helper: assemble interior-only mass matrix (material_id == 0 cells)
// Region: "" (all), "left" (x <= 0), "right" (x > 0)
// ---------------------------------------------------------------------------
namespace
{
  template <int dim>
  void
  assemble_interior_mass_matrix(MPIVariableOrder<dim>          &problem,
                                TrilinosWrappers::SparseMatrix &mass_matrix,
                                const std::string              &region   = "",
                                double                          box_half = 0.0)
  {
    const auto &dof_handler           = problem.get_dof_handler();
    const auto &fe                    = problem.get_fe();
    const auto  mapping               = problem.get_fe_mapping();
    const auto &far_field_constraints = problem.get_constraints();
    const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
    const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();
    MPI_Comm    mpi_communicator      = dof_handler.get_communicator();

    DynamicSparsityPattern dsp(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler,
                                    dsp,
                                    far_field_constraints,
                                    false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs,
                                               mpi_communicator,
                                               locally_relevant_dofs);
    far_field_constraints.condense(dsp);

    mass_matrix.reinit(locally_owned_dofs,
                       locally_owned_dofs,
                       dsp,
                       mpi_communicator);

    // Gauss rule of the cell type: QGauss on quadrilaterals, QGaussSimplex on triangles.
    // (QGauss<dim> on simplex cells puts points outside the reference triangle with the
    // weights of the unit square and gives a wrong, vertex-numbering-dependent mass matrix.)
    // MASS_LEGACY_QGAUSS=1 restores the old rule for comparison.
    const Quadrature<dim> quad =
      std::getenv("MASS_LEGACY_QGAUSS") ?
        Quadrature<dim>(QGauss<dim>(fe.degree + 1)) :
        fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
    FEValues<dim> fe_v(mapping, fe, quad, update_values | update_JxW_values);
    FullMatrix<double> local_mass(fe.dofs_per_cell, fe.dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() == 0)
        {
          // Check region filter
          bool in_region = true;
          if (region == "left")
            {
              in_region = (cell->center()[0] <= 0.0);
            }
          else if (region == "right")
            {
              in_region = (cell->center()[0] > 0.0);
            }
          else if (region == "box")
            {
              for (unsigned int d = 0; d < dim; ++d)
                if (std::abs(cell->center()[d]) > box_half)
                  in_region = false;
            }
          // else: region == "" means all cells, so in_region remains true

          if (!in_region)
            continue;

          local_mass = 0;
          cell->get_dof_indices(local_dof_indices);
          fe_v.reinit(cell);

          for (unsigned int q = 0; q < quad.size(); ++q)
            for (unsigned int i = 0; i < fe.dofs_per_cell; ++i)
              for (unsigned int j = 0; j < fe.dofs_per_cell; ++j)
                local_mass(i, j) +=
                  fe_v.shape_value(i, q) * fe_v.shape_value(j, q) * fe_v.JxW(q);

          far_field_constraints.distribute_local_to_global(local_mass,
                                                           local_dof_indices,
                                                           mass_matrix);
        }
    mass_matrix.compress(VectorOperation::add);
  }
} // namespace


// ===========================================================================
// Test 1: Generate N_SAMPLES MC samples at a given refinement level
// ===========================================================================
TEST(MPISquareTest, GenerateSamples)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level     = std::getenv("LEVEL");
  const char  *env_n_samples = std::getenv("N_SAMPLES");
  unsigned int level         = env_level ? std::atoi(env_level) : 1;
  unsigned int n_samples     = env_n_samples ? std::atoi(env_n_samples) : 100;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_spde_square_gen.prm");
  prm->triangulation_parameters.n_global_refinements =
    level + prm->triangulation_parameters.n_global_refinements;

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  if (rank == 0)
    std::cout << "GenerateSamples (square): level=" << level
              << " n_samples=" << n_samples << std::endl;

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
      problem.output_results("square_sample_l" + std::to_string(level) + "_" +
                               std::to_string(kk),
                             "output_results/");
      mean_solution.add(1.0 / n_samples, solution);

      if (rank == 0 && ((kk + 1) % 10 == 0))
        std::cout << "  sample " << kk + 1 << "/" << n_samples << std::endl;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results("square_mean_l" + std::to_string(level),
                         "output_results/");

  if (rank == 0)
    std::cout << "GenerateSamples done." << std::endl;
}


// ===========================================================================
// Test 2: Solution self-convergence using finest-level sampling.
//   Generate random RHS only on finest level, restrict to all coarser levels,
//   solve on all levels, prolongate each solution to finest level, and
//   compute E[||u_f - P_l^f u_l||^2_M]^{1/2} for all l in [min_level,
//   fine_level].
// ===========================================================================
TEST(MPISquareTest, SolutionSelfConvergence)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level     = std::getenv("LEVEL");
  const char  *env_min_level = std::getenv("MIN_LEVEL");
  const char  *env_n_samples = std::getenv("N_SAMPLES");
  const char  *env_dat_file  = std::getenv("DAT_FILE");
  const char  *env_use_mg    = std::getenv("USE_MG");
  unsigned int level         = env_level ? std::atoi(env_level) : 1;
  unsigned int n_samples     = env_n_samples ? std::atoi(env_n_samples) : 100;
  bool         use_multigrid = (env_use_mg != nullptr);

  // Backward compatibility:
  // - new mode: set MIN_LEVEL and LEVEL (LEVEL is finest)
  // - old mode: set LEVEL only, interpreted as pair (coarse=LEVEL,
  // fine=LEVEL+1)
  const bool         has_min_level = (env_min_level != nullptr);
  const unsigned int min_level =
    has_min_level ? std::atoi(env_min_level) : level;
  const unsigned int fine_level = has_min_level ? level : (level + 1);

  AssertThrow(min_level < fine_level,
              ExcMessage(
                "Require MIN_LEVEL < LEVEL for SolutionSelfConvergence"));

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_spde_square_sol_conv.prm");

  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, fine_level, prm);

  const auto        &mpi_comm = operators[fine_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "SolutionSelfConvergence (square): min_level=" << min_level
              << " fine_level=" << fine_level << " n_samples=" << n_samples
              << " solver=" << (use_multigrid ? "multigrid" : "identity")
              << std::endl;

  for (int l = fine_level; l >= static_cast<int>(min_level); --l)
    {
      prm->triangulation_parameters.n_global_refinements = l;
      operators[l].make_grid();
      operators[l].setup_system();
      operators[l].assemble_system();

      if (rank == 0)
        std::cout << "  level " << l
                  << " ndofs=" << operators[l].get_dof_handler().n_dofs()
                  << std::endl;
    }

  // Build transfer operators (prolongation P and restriction R)
  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);

  // Fine-level references
  const auto &fine_dh          = operators[fine_level].get_dof_handler();
  const auto &fine_constraints = operators[fine_level].get_constraints();
  const auto &fine_owned       = operators[fine_level].get_locally_owned_dofs();

  // Assemble interior mass matrices on fine level (for three regions: left,
  // right, global)  [used for reference-based errors]
  TrilinosWrappers::SparseMatrix fine_mass_left;
  TrilinosWrappers::SparseMatrix fine_mass_right;
  TrilinosWrappers::SparseMatrix fine_mass_global;
  assemble_interior_mass_matrix(operators[fine_level], fine_mass_left, "left");
  assemble_interior_mass_matrix(operators[fine_level],
                                fine_mass_right,
                                "right");
  assemble_interior_mass_matrix(operators[fine_level], fine_mass_global, "");

  // Assemble per-level mass matrices (for consecutive-pair self-convergence)
  // E_l = ||u_l - P_{l,l-1} u_{l-1}||_{M_l}
  std::map<unsigned int, TrilinosWrappers::SparseMatrix> level_mass_left;
  std::map<unsigned int, TrilinosWrappers::SparseMatrix> level_mass_right;
  std::map<unsigned int, TrilinosWrappers::SparseMatrix> level_mass_global;
  for (unsigned int l = min_level + 1; l <= fine_level; ++l)
    {
      assemble_interior_mass_matrix(operators[l], level_mass_left[l], "left");
      assemble_interior_mass_matrix(operators[l], level_mass_right[l], "right");
      assemble_interior_mass_matrix(operators[l], level_mass_global[l], "");
    }

  // Random generator (operates on fine mesh)
  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(mpi_comm,
                                                                       0.0,
                                                                       1.0);

  // Per-level vectors and accumulators (three error types each).
  std::map<unsigned int, TrilinosWrappers::MPI::Vector> rhs_by_level;
  std::map<unsigned int, TrilinosWrappers::MPI::Vector> solution_by_level;
  // Reference-based accumulators: ||u_fine - P_l^fine u_l||_{M_fine}
  std::map<unsigned int, double>                        sum_sq_error_left;
  std::map<unsigned int, double>                        sum_sq_error_right;
  std::map<unsigned int, double>                        sum_sq_error_global;
  // Consecutive-pair accumulators: ||u_l - P_{l,l-1} u_{l-1}||_{M_l}
  std::map<unsigned int, double>                        sum_sq_self_left;
  std::map<unsigned int, double>                        sum_sq_self_right;
  std::map<unsigned int, double>                        sum_sq_self_global;

  for (unsigned int l = min_level; l <= fine_level; ++l)
    {
      const auto &owned = operators[l].get_locally_owned_dofs();
      rhs_by_level.emplace(l, TrilinosWrappers::MPI::Vector(owned, mpi_comm));
      solution_by_level.emplace(l,
                                TrilinosWrappers::MPI::Vector(owned, mpi_comm));
      sum_sq_error_left[l]   = 0.0;
      sum_sq_error_right[l]  = 0.0;
      sum_sq_error_global[l] = 0.0;
      sum_sq_self_left[l]    = 0.0;
      sum_sq_self_right[l]   = 0.0;
      sum_sq_self_global[l]  = 0.0;
    }

  TrilinosWrappers::MPI::Vector diff(fine_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector M_diff_left(fine_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector M_diff_right(fine_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector M_diff_global(fine_owned, mpi_comm);

  std::map<unsigned int, unsigned int> solver_iterations;

  for (unsigned int kk = 0; kk < n_samples; ++kk)
    {
      // (a) Generate random RHS only on finest level.
      auto &rhs_fine = rhs_by_level[fine_level];
      rhs_fine       = 0;
      random_generator.get_distributed_random_rhs(fine_dh,
                                                  fine_constraints,
                                                  rhs_fine);

      // (b) Restrict finest RHS down to all coarser levels.
      for (unsigned int l = fine_level; l > min_level; --l)
        {
          auto &rhs_coarse = rhs_by_level[l - 1];
          rhs_coarse       = 0;
          transfers.restrict_and_add(l, rhs_coarse, rhs_by_level[l]);
          operators[l - 1].get_constraints().distribute(rhs_coarse);
        }

      // (c) Solve on all levels with their restricted RHS.
      //     - Coarsest level: identity preconditioner
      //     - Higher levels: optional MG preconditioner over [min_level, l]
      for (unsigned int l = min_level; l <= fine_level; ++l)
        {
          operators[l].get_rhs()      = rhs_by_level[l];
          operators[l].get_solution() = 0;

          if (!use_multigrid || l == min_level)
            {
              operators[l].solve();
              solver_iterations[l] =
                0; // Identity solver doesn't report iterations
            }
          else
            {
              using VectorType      = TrilinosWrappers::MPI::Vector;
              using LevelMatrixType = MPIVariableOrder<dim>;
              using SmootherType    = VOJacobi<LevelMatrixType>;
              using MGTransferType  = MGSimplexNestedTransfer<dim>;
              using PreconditionType =
                PreconditionMG<dim, VectorType, MGTransferType>;

              mg::Matrix<VectorType> mg_matrix(operators);

              MGLevelObject<typename SmootherType::AdditionalData>
                smoother_data(min_level,
                              fine_level,
                              prm->multigrid_parameters.smoother_parameter);

              MGSmootherPrimitivePrecondition<LevelMatrixType,
                                              SmootherType,
                                              VectorType>
                mg_smoother;
              mg_smoother.set_steps(prm->multigrid_parameters.smoother_n_steps);
              mg_smoother.initialize(operators, smoother_data);
              mg_smoother.set_symmetric(true);

              SolverControl coarse_grid_solver_control(
                prm->multigrid_parameters.coarse_solver_maxiter,
                prm->multigrid_parameters.coarse_solver_abstol,
                false,
                false);
              PreconditionIdentity              precondition_identity;
              PrimitiveVectorMemory<VectorType> coarse_mem;
              SolverCG<VectorType>              coarse_grid_solver(
                coarse_grid_solver_control, coarse_mem);
              MGCoarseGridIterativeSolver<VectorType,
                                          SolverCG<VectorType>,
                                          LevelMatrixType,
                                          PreconditionIdentity>
                mg_coarse_grid(coarse_grid_solver,
                               operators[min_level],
                               precondition_identity);

              Multigrid<VectorType> mg(mg_matrix,
                                       mg_coarse_grid,
                                       transfers,
                                       mg_smoother,
                                       mg_smoother,
                                       min_level,
                                       l);

              if (prm->multigrid_parameters.cycle_type == "w_cycle")
                mg.set_cycle(Multigrid<VectorType>::w_cycle);
              else
                mg.set_cycle(Multigrid<VectorType>::v_cycle);

              PreconditionType preconditioner(operators[l].get_dof_handler(),
                                              mg,
                                              transfers);

              SolverControl solver_control(prm->solver_parameters.maxiter,
                                           prm->solver_parameters.abstol);
              PrimitiveVectorMemory<VectorType> mem;
              SolverCG<VectorType>              solver(solver_control, mem);

              if (rank == 0)
                {
                  solver.connect_condition_number_slot(
                    [l](double condition_number) {
                      std::cout
                        << "  [MG level " << l
                        << "] Estimated condition number: " << condition_number
                        << std::endl;
                    });

                  solver.connect([l](const unsigned int iteration,
                                     const double       check_value,
                                     const VectorType &) {
                    std::cout << "  [MG level " << l << "] PCG iterate "
                              << iteration << ": " << check_value << std::endl;
                    return SolverControl::success;
                  });
                }

              bool nested_hierarchy = true;
              for (unsigned int k = min_level + 1; k <= l; ++k)
                nested_hierarchy = nested_hierarchy && transfers.is_nested(k);
              if (nested_hierarchy)
                solver.solve(operators[l],
                             operators[l].get_solution(),
                             operators[l].get_rhs(),
                             preconditioner);
              else
                {
                  // non-nested (graded) hierarchy: V-cycle only approximately
                  // symmetric, so use flexible GMRES instead of CG
                  SolverFGMRES<VectorType> fgmres(
                    solver_control,
                    mem,
                    typename SolverFGMRES<VectorType>::AdditionalData(50));
                  fgmres.solve(operators[l],
                               operators[l].get_solution(),
                               operators[l].get_rhs(),
                               preconditioner);
                }

              solver_iterations[l] = solver_control.last_step();
            }

          solution_by_level[l] = operators[l].get_solution();
        }

      // (d) Compare each level against finest solution in finest mass norm.
      const auto &u_fine = solution_by_level[fine_level];
      for (unsigned int l = min_level; l <= fine_level; ++l)
        {
          double sq_error_left   = 0.0;
          double sq_error_right  = 0.0;
          double sq_error_global = 0.0;

          if (l == fine_level)
            {
              sq_error_left   = 0.0;
              sq_error_right  = 0.0;
              sq_error_global = 0.0;
            }
          else
            {
              TrilinosWrappers::MPI::Vector u_lifted = solution_by_level[l];
              for (unsigned int up = l + 1; up <= fine_level; ++up)
                {
                  TrilinosWrappers::MPI::Vector u_next(
                    operators[up].get_locally_owned_dofs(), mpi_comm);
                  u_next = 0;
                  transfers.prolongate(up, u_next, u_lifted);
                  u_lifted = u_next;
                }

              diff = u_fine;
              diff -= u_lifted;

              // Compute three regional/global errors
              // Left region: x <= 0
              M_diff_left = 0;
              fine_mass_left.vmult(M_diff_left, diff);
              sq_error_left = diff * M_diff_left;

              // Right region: x > 0
              M_diff_right = 0;
              fine_mass_right.vmult(M_diff_right, diff);
              sq_error_right = diff * M_diff_right;

              // Global domain
              M_diff_global = 0;
              fine_mass_global.vmult(M_diff_global, diff);
              sq_error_global = diff * M_diff_global;
            }

          sum_sq_error_left[l] += sq_error_left;
          sum_sq_error_right[l] += sq_error_right;
          sum_sq_error_global[l] += sq_error_global;
        }

      // (e) Consecutive-pair self-convergence:
      //     E_l = ||u_l - P_{l,l-1} u_{l-1}||_{M_l}  for l > min_level
      for (unsigned int l = min_level + 1; l <= fine_level; ++l)
        {
          const auto &owned_l = operators[l].get_locally_owned_dofs();
          TrilinosWrappers::MPI::Vector u_coarse_prolongated(owned_l,
                                                             mpi_comm);
          u_coarse_prolongated = 0;
          transfers.prolongate(l, u_coarse_prolongated, solution_by_level[l - 1]);

          TrilinosWrappers::MPI::Vector diff_self(owned_l, mpi_comm);
          diff_self = solution_by_level[l];
          diff_self -= u_coarse_prolongated;

          TrilinosWrappers::MPI::Vector Mdiff(owned_l, mpi_comm);

          Mdiff = 0;
          level_mass_left[l].vmult(Mdiff, diff_self);
          sum_sq_self_left[l] += diff_self * Mdiff;

          Mdiff = 0;
          level_mass_right[l].vmult(Mdiff, diff_self);
          sum_sq_self_right[l] += diff_self * Mdiff;

          Mdiff = 0;
          level_mass_global[l].vmult(Mdiff, diff_self);
          sum_sq_self_global[l] += diff_self * Mdiff;
        }

      if (rank == 0 && ((kk + 1) % 10 == 0))
        std::cout << "  sample " << kk + 1 << "/" << n_samples
                  << "  sq_error_left(min_level)="
                  << sum_sq_error_left[min_level] / static_cast<double>(kk + 1)
                  << std::endl;
    }

  if (rank == 0)
    {
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "square_sol_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);

      // Header
      ofs << "# Reference-based errors: rmsE = sqrt(E[||u_fine - P u_l||^2_{M_fine}])\n";
      ofs << "# level ndofs rms_ref_left rms_ref_right rms_ref_global\n";

      for (unsigned int l = min_level; l <= fine_level; ++l)
        {
          const double rms_error_left =
            std::sqrt(sum_sq_error_left[l] / n_samples);
          const double rms_error_right =
            std::sqrt(sum_sq_error_right[l] / n_samples);
          const double rms_error_global =
            std::sqrt(sum_sq_error_global[l] / n_samples);
          const auto ndofs = operators[l].get_dof_handler().n_dofs();
          const auto iters = solver_iterations[l];

          std::string solver_info = "";
          if (use_multigrid && l > min_level)
            solver_info = " [MG iters=" + std::to_string(iters) + "]";
          else if (l == min_level && use_multigrid)
            solver_info = " [identity]";

          std::cout << "RefBased result: level=" << l
                    << " ndofs=" << ndofs
                    << " rms_error_left=" << rms_error_left
                    << " rms_error_right=" << rms_error_right
                    << " rms_error_global=" << rms_error_global << solver_info
                    << std::endl;
          ofs << l << " " << ndofs << " " << rms_error_left << " "
              << rms_error_right << " " << rms_error_global << "\n";
        }

      // Consecutive-pair self-convergence: E_l = ||u_l - P_{l,l-1} u_{l-1}||_{M_l}
      ofs << "# Consecutive-pair self-convergence: E_l = sqrt(E[||u_l - P u_{l-1}||^2_{M_l}])\n";
      ofs << "# level ndofs rms_self_left rms_self_right rms_self_global\n";

      for (unsigned int l = min_level + 1; l <= fine_level; ++l)
        {
          const double rms_self_left =
            std::sqrt(sum_sq_self_left[l] / n_samples);
          const double rms_self_right =
            std::sqrt(sum_sq_self_right[l] / n_samples);
          const double rms_self_global =
            std::sqrt(sum_sq_self_global[l] / n_samples);
          const auto ndofs = operators[l].get_dof_handler().n_dofs();

          std::cout << "SelfConv result: level=" << l
                    << " ndofs=" << ndofs
                    << " rms_self_left=" << rms_self_left
                    << " rms_self_right=" << rms_self_right
                    << " rms_self_global=" << rms_self_global
                    << std::endl;
          ofs << l << " " << ndofs << " " << rms_self_left << " "
              << rms_self_right << " " << rms_self_global << "\n";
        }

      ofs.close();
    }
}


// ===========================================================================
// Test 3: Covariance self-convergence  ||L^T (C_f - P C_c P^T) L||_F
//   Deterministic test: compute C = A^{-1} M A^{-T} on multiple levels,
//   consecutive-pair self-convergence with mass-weighted Frobenius norm.
//
//   Environment variables:
//     MIN_LEVEL  - coarsest level (default 1)
//     MAX_LEVEL  - finest level   (default 3)
//     DAT_FILE   - output file    (default "square_cov_conv.dat")
// ===========================================================================
TEST(MPISquareTest, CovarianceSelfConvergence)
{
  const unsigned int dim = 2;

  // Keep H2Opus / MPI phases single-threaded; we raise thread count
  // only inside the rank-0 dense block.
  omp_set_num_threads(1);
  mkl_set_num_threads(1);

  // Read env vars
  const char  *env_min      = std::getenv("MIN_LEVEL");
  const char  *env_max      = std::getenv("MAX_LEVEL");
  const char  *env_dat_file = std::getenv("DAT_FILE");
  unsigned int min_level    = env_min ? std::atoi(env_min) : 1;
  unsigned int max_level    = env_max ? std::atoi(env_max) : 3;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_spde_square_cov_conv.prm");

  // Build all levels
  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, max_level, prm);

  const auto        &mpi_comm = operators[max_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence (square): levels=" << min_level
              << ".." << max_level << std::endl;

  for (int l = max_level; l >= static_cast<int>(min_level); --l)
    {
      prm->triangulation_parameters.n_global_refinements = l;
      operators[l].make_grid();
      operators[l].setup_system();
      operators[l].assemble_system();

      if (rank == 0)
        std::cout << "  level " << l
                  << " ndofs=" << operators[l].get_dof_handler().n_dofs()
                  << std::endl;
    }

  // Build transfer operators
  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);

  // -----------------------------------------------------------------
  // Helper: gather a distributed sparse matrix to a *CSR* structure
  // on rank 0 via column-by-column vmult.  All ranks must participate.
  // We avoid building the dense n x n version (which costs n^2 doubles).
  // -----------------------------------------------------------------
  struct SparseCSR
  {
    std::vector<int>    row_ptr;
    std::vector<int>    col_ind;
    std::vector<double> vals;
    unsigned int        n = 0;

    // y = A * x (length n each)
    void apply(const double *x, double *y) const
    {
      for (unsigned int i = 0; i < n; ++i)
        {
          double s = 0.0;
          const int kbeg = row_ptr[i], kend = row_ptr[i + 1];
          for (int k = kbeg; k < kend; ++k)
            s += vals[k] * x[col_ind[k]];
          y[i] = s;
        }
    }

    void clear()
    {
      row_ptr.clear(); row_ptr.shrink_to_fit();
      col_ind.clear(); col_ind.shrink_to_fit();
      vals.clear();    vals.shrink_to_fit();
      n = 0;
    }
  };

  auto sparse_to_csr_rank0 =
    [&](const TrilinosWrappers::SparseMatrix &sparse,
        const unsigned int                    n,
        const IndexSet &owned) -> SparseCSR {
    SparseCSR csr;
    csr.n = n;

    // Per-row buffer of (col, value) pairs on rank 0
    std::vector<std::vector<std::pair<int, double>>> rows;
    if (rank == 0) rows.assign(n, {});

    TrilinosWrappers::MPI::Vector e(owned, mpi_comm);
    TrilinosWrappers::MPI::Vector col_out(owned, mpi_comm);
    IndexSet all(n); all.add_range(0, n);
    TrilinosWrappers::MPI::Vector col_gathered(all, mpi_comm);

    for (unsigned int j = 0; j < n; ++j)
      {
        e = 0;
        if (owned.is_element(j))
          e[j] = 1.0;
        e.compress(VectorOperation::insert);

        col_out = 0;
        sparse.vmult(col_out, e);
        col_gathered = col_out;

        if (rank == 0)
          for (unsigned int i = 0; i < n; ++i)
            {
              const double v = col_gathered[i];
              if (v != 0.0)
                rows[i].emplace_back(static_cast<int>(j), v);
            }
      }

    if (rank == 0)
      {
        csr.row_ptr.resize(n + 1, 0);
        for (unsigned int i = 0; i < n; ++i)
          csr.row_ptr[i + 1] = csr.row_ptr[i] +
                               static_cast<int>(rows[i].size());
        const int nnz = csr.row_ptr[n];
        csr.col_ind.resize(nnz);
        csr.vals.resize(nnz);
        for (unsigned int i = 0; i < n; ++i)
          {
            int k = csr.row_ptr[i];
            for (const auto &[j, v] : rows[i])
              {
                csr.col_ind[k] = j;
                csr.vals[k]    = v;
                ++k;
              }
          }
      }
    return csr;
  };

  // -----------------------------------------------------------------
  // Compute covariance C = A^{-1} M A^{-T} = G M G^T  (G = A^{-1})
  //
  // Memory-conscious version:
  //   - M is kept as sparse CSR (rank 0), never dense.
  //   - C is built column-by-column without forming the dense G*M
  //     intermediate.  Per-column cost: 1 sparse SpMV + 1 dgemv.
  //   - A_dense (G) is freed immediately after C is done.
  //   Peak rank-0 memory per level: G + C  =  2 * n^2 doubles.
  // -----------------------------------------------------------------
  std::map<unsigned int, LAPACKFullMatrix<double>> C_by_level;
  std::map<unsigned int, SparseCSR>                M_csr_by_level;
  std::map<unsigned int, std::vector<Point<dim>>>  dof_coords_by_level;

  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      auto       &prob  = operators[l];
      const auto &dh    = prob.get_dof_handler();
      const auto &owned = prob.get_locally_owned_dofs();
      const auto  n     = dh.n_dofs();

      if (rank == 0)
        std::cout << "  Level " << l << ": building dense A (" << n << " x "
                  << n << ") ..." << std::endl;

      // --- Gather DOF coordinates to rank 0 ---
      {
        auto local_map =
          DoFTools::map_dofs_to_support_points(prob.get_fe_mapping(), dh);
        // Each rank has locally relevant DOFs; flatten owned subset
        std::vector<double> local_flat(n * dim, 0.0);
        for (const auto &[dof, pt] : local_map)
          if (owned.is_element(dof))
            for (unsigned int d = 0; d < dim; ++d)
              local_flat[dof * dim + d] = pt[d];

        std::vector<double> global_flat(n * dim, 0.0);
        MPI_Reduce(local_flat.data(),
                   global_flat.data(),
                   n * dim,
                   MPI_DOUBLE,
                   MPI_SUM,
                   0,
                   mpi_comm);

        if (rank == 0)
          {
            std::vector<Point<dim>> pts(n);
            for (unsigned int i = 0; i < n; ++i)
              for (unsigned int d = 0; d < dim; ++d)
                pts[i][d] = global_flat[i * dim + d];
            dof_coords_by_level[l] = std::move(pts);
          }
      }

      // --- Build dense operator A via vmult on unit vectors ---
      LAPACKFullMatrix<double>      A_dense(n, n);
      TrilinosWrappers::MPI::Vector e(owned, mpi_comm);
      TrilinosWrappers::MPI::Vector Ae(owned, mpi_comm);
      IndexSet                      all(n);
      all.add_range(0, n);
      TrilinosWrappers::MPI::Vector col_gathered(all, mpi_comm);

      for (unsigned int j = 0; j < n; ++j)
        {
          e = 0;
          if (owned.is_element(j))
            e[j] = 1.0;
          e.compress(VectorOperation::insert);

          Ae = 0;
          prob.vmult(Ae, e);
          col_gathered = Ae;

          if (rank == 0)
            for (unsigned int i = 0; i < n; ++i)
              A_dense(i, j) = col_gathered[i];
        }

      // Fix constrained DOFs: set diagonal to 1 (vmult zeros their rows/cols)
      if (rank == 0)
        {
          for (unsigned int j = 0; j < n; ++j)
            if (std::abs(A_dense(j, j)) < 1e-15)
              A_dense(j, j) = 1.0;
        }

      // --- Build sparse interior mass on rank 0 (CSR) ---
      if (rank == 0)
        std::cout << "    Building sparse M (CSR) ..." << std::endl;

      TrilinosWrappers::SparseMatrix mass_sparse;
      assemble_interior_mass_matrix(prob, mass_sparse);
      SparseCSR M_csr = sparse_to_csr_rank0(mass_sparse, n, owned);
      // Free the distributed Trilinos copy now (rank 0 keeps its CSR).
      mass_sparse.clear();

      // --- Compute C = G M G^T on rank 0 ---
      if (rank == 0)
        {
          const char *env_threads = std::getenv("DENSE_THREADS");
          const int   mkl_threads = env_threads ? std::atoi(env_threads) : 52;
          omp_set_num_threads(mkl_threads);
          mkl_set_num_threads(mkl_threads);
          std::cout << "    Using " << mkl_threads
                    << " threads (omp_get_max=" << omp_get_max_threads()
                    << " mkl_get_max=" << mkl_get_max_threads()
                    << ") for dense ops" << std::endl;

          auto t0 = std::chrono::steady_clock::now();
          std::cout << "    Inverting A ..." << std::endl;
          {
            // Bypass deal.II's invert() which uses LWORK=N (unblocked,
            // extremely slow for large N).  Call dgetrf + dgetri directly
            // with optimal workspace.
            const int          nn = static_cast<int>(n);
            double            *vals = &A_dense(0, 0);
            std::vector<int>   ipiv(nn);
            int                info = 0;

            dgetrf_(&nn, &nn, vals, &nn, ipiv.data(), &info);
            Assert(info == 0,
                   dealii::ExcMessage("dgetrf failed, info=" +
                                      std::to_string(info)));

            // Query optimal workspace
            double work_query = 0;
            int    lwork      = -1;
            dgetri_(&nn, vals, &nn, ipiv.data(), &work_query, &lwork,
                    &info);
            lwork = static_cast<int>(work_query);
            std::cout << "    dgetri optimal LWORK=" << lwork
                      << " (N=" << nn << ", ratio=" << lwork / nn << ")"
                      << std::endl;

            std::vector<double> work(lwork);
            dgetri_(&nn, vals, &nn, ipiv.data(), work.data(), &lwork,
                    &info);
            Assert(info == 0,
                   dealii::ExcMessage("dgetri failed, info=" +
                                      std::to_string(info)));
          }
          auto t1 = std::chrono::steady_clock::now();

          // ---- Compute C = G * M * G^T column by column ----
          //   For each j:
          //     v(k) = G(j,k)               (j-th row of G  = column j of G^T)
          //     w    = M_csr * v            (sparse SpMV,  O(nnz))
          //     C(:,j) = G * w              (dgemv,        O(n^2))
          //
          // Memory: G (n^2) + C (n^2) + 2*n vectors. No GM intermediate.
          std::cout << "    Computing C = G M G^T (column-by-column, "
                       "no dense GM) ..." << std::endl;
          LAPACKFullMatrix<double> C(n, n);
          std::vector<double>      v(n), w(n);
          const double            *G   = &A_dense(0, 0); // column-major
          int                      nn  = static_cast<int>(n);
          const char               trN = 'N';
          double                   one = 1.0, zero = 0.0;
          int                      inc = 1;

          for (unsigned int j = 0; j < n; ++j)
            {
              // Extract row j of G into v: G(j,k) lives at G[k*n + j].
              for (unsigned int k = 0; k < n; ++k)
                v[k] = G[static_cast<size_t>(k) * n + j];
              // w = M * v
              M_csr.apply(v.data(), w.data());
              // C(:,j) = G * w  (dgemv into column j of C)
              dgemv_(&trN, &nn, &nn, &one, G, &nn, w.data(), &inc,
                     &zero, &C(0, j), &inc);
            }
          auto t2 = std::chrono::steady_clock::now();

          // Free A_dense (G) now; no longer needed.
          A_dense.reinit(0, 0);

          C_by_level[l]     = std::move(C);
          M_csr_by_level[l] = std::move(M_csr);

          const double inv_s =
            std::chrono::duration<double>(t1 - t0).count();
          const double mul_s =
            std::chrono::duration<double>(t2 - t1).count();
          std::cout << "    Done. invert=" << inv_s << "s  multiply="
                    << mul_s << "s  total=" << inv_s + mul_s << "s"
                    << std::endl;

          omp_set_num_threads(1);
          mkl_set_num_threads(1);
        }
    }

  // -----------------------------------------------------------------
  // Consecutive-pair self-convergence: for each pair (l, l+1),
  //   delta = C_{l+1} - P C_l P^T
  // Weighted Frobenius norm as in MATLAB reference:
  //   ||L^T delta L||_F, with M = L L^T
  // and equivalently
  //   ||M delta||_F^2 = tr(M delta M delta^T).
  // We report full-domain first, then interior-region variants.
  // -----------------------------------------------------------------
  struct PairResult
  {
    unsigned int fine_level;
    unsigned int n_fine;
    double       err_global;
    double       err_box_half;
    double       err_box_quarter;
  };
  std::vector<PairResult> results;

  for (unsigned int l = min_level + 1; l <= max_level; ++l)
    {
      const unsigned int n_fine =
        operators[l].get_dof_handler().n_dofs();
      const unsigned int n_coarse =
        operators[l - 1].get_dof_handler().n_dofs();
      const auto &fine_owned   = operators[l].get_locally_owned_dofs();
      const auto &coarse_owned = operators[l - 1].get_locally_owned_dofs();

      if (rank == 0)
        std::cout << "  Pair (" << l - 1 << "," << l
                  << "): building dense P ..." << std::endl;

      // --- Build dense prolongation P (all ranks) ---
      LAPACKFullMatrix<double>      P(n_fine, n_coarse);
      TrilinosWrappers::MPI::Vector e_c(coarse_owned, mpi_comm);
      TrilinosWrappers::MPI::Vector Pe(fine_owned, mpi_comm);
      IndexSet                      all_fine(n_fine);
      all_fine.add_range(0, n_fine);
      TrilinosWrappers::MPI::Vector Pe_gathered(all_fine, mpi_comm);

      for (unsigned int j = 0; j < n_coarse; ++j)
        {
          e_c = 0;
          if (coarse_owned.is_element(j))
            e_c[j] = 1.0;
          e_c.compress(VectorOperation::insert);

          Pe = 0;
          transfers.prolongate(l, Pe, e_c);
          Pe_gathered = Pe;

          if (rank == 0)
            for (unsigned int i = 0; i < n_fine; ++i)
              P(i, j) = Pe_gathered[i];
        }

      // --- Compute errors on rank 0 ---
      if (rank == 0)
        {
          // Switch to multi-threaded BLAS for the dense work below.
          const char *env_threads = std::getenv("DENSE_THREADS");
          const int   mkl_threads = env_threads ? std::atoi(env_threads) : 52;
          omp_set_num_threads(mkl_threads);
          mkl_set_num_threads(mkl_threads);

          std::cout << "    Computing delta = C_f - P C_c P^T ..."
                    << std::endl;

          // PC = P * C_coarse  (n_fine x n_coarse)
          LAPACKFullMatrix<double> PC(n_fine, n_coarse);
          P.mmult(PC, C_by_level[l - 1]);

          // Coarse data no longer needed (no further pair uses level l-1).
          C_by_level.erase(l - 1);
          M_csr_by_level[l - 1].clear();
          M_csr_by_level.erase(l - 1);

          // delta := P C_coarse P^T  (allocate the n_fine^2 buffer here)
          LAPACKFullMatrix<double> delta(n_fine, n_fine);
          PC.mTmult(delta, P);

          // Free P and PC immediately.
          PC.reinit(0, 0);
          P.reinit(0, 0);

          // delta := C_fine - delta  (in place)
          {
            const auto &Cf = C_by_level[l];
            for (unsigned int j = 0; j < n_fine; ++j)
              for (unsigned int i = 0; i < n_fine; ++i)
                delta(i, j) = Cf(i, j) - delta(i, j);
          }

          // If this is the last pair, free the fine covariance now: it is
          // no longer needed and dominates rank-0 memory at the highest
          // level (e.g. ~138 GB at L5).
          if (l == max_level)
            {
              C_by_level.erase(l);
            }

          // --- Region index sets ---
          // M_fine diagonal entries are needed to detect constrained
          // (boundary) DOFs.  Pull them out of the CSR once.
          const auto &M_csr = M_csr_by_level[l];
          const auto &pts   = dof_coords_by_level[l];
          std::vector<double> M_diag(n_fine, 0.0);
          for (unsigned int i = 0; i < n_fine; ++i)
            for (int k = M_csr.row_ptr[i]; k < M_csr.row_ptr[i + 1]; ++k)
              if (M_csr.col_ind[k] == static_cast<int>(i))
                {
                  M_diag[i] = M_csr.vals[k];
                  break;
                }

          // Interior subboxes: half- and quarter-size of the interior
          // domain.  The interior is [-D, D]^2 with D = domain_size from
          // the parameter file.  We use D from the corner DOF support
          // (largest |x|,|y|) so the test adapts automatically when the
          // .prm file is changed.
          double D = 0.0;
          for (unsigned int i = 0; i < n_fine; ++i)
            if (M_diag[i] >= 1e-15)
              for (unsigned int d = 0; d < dim; ++d)
                D = std::max(D, std::abs(pts[i][d]));
          const double half_side    = 0.5 * D;
          const double quarter_side = 0.25 * D;

          std::vector<unsigned int> idx_box_half, idx_box_quarter;
          for (unsigned int i = 0; i < n_fine; ++i)
            {
              if (M_diag[i] < 1e-15)
                continue;
              bool in_half = true, in_quarter = true;
              for (unsigned int d = 0; d < dim; ++d)
                {
                  if (std::abs(pts[i][d]) > half_side)    in_half    = false;
                  if (std::abs(pts[i][d]) > quarter_side) in_quarter = false;
                }
              if (in_half)    idx_box_half.push_back(i);
              if (in_quarter) idx_box_quarter.push_back(i);
            }

          std::cout << "    interior_side=" << D
                    << " n_box_half(side=" << half_side
                    << ")=" << idx_box_half.size()
                    << " n_box_quarter(side=" << quarter_side
                    << ")=" << idx_box_quarter.size() << std::endl;

          // ---------------------------------------------------------
          // Subblock weighted Frobenius norm.
          //   ||L_sub^T DC_sub L_sub||_F^2
          //     = tr( (M_sub * DC_sub)^2 )                  (DC sym)
          //     = sum_{a,b in idx} B(a,b) * B(b,a)
          //   where B = M_sub * DC_sub.
          //
          // We extract M_sub (sparse-restricted -> dense) and the
          // DC_sub block from delta.  Subblock dense buffers are kept
          // alive only inside this lambda.
          //
          // Memory while inside lambda: M_sub + DC_sub + B = 3 m^2.
          //   At L5 box (m ~ 33k): ~26 GB on top of delta.
          // ---------------------------------------------------------
          auto subblock_frob =
            [&](const std::vector<unsigned int> &idx) -> double {
            const unsigned int m = idx.size();
            if (m == 0)
              return 0.0;

            // Build a position map: global -> local-index-in-idx (or -1).
            std::vector<int> pos(n_fine, -1);
            for (unsigned int a = 0; a < m; ++a)
              pos[idx[a]] = static_cast<int>(a);

            // M_sub from CSR restriction (m x m, dense).
            LAPACKFullMatrix<double> M_sub(m, m);
            for (unsigned int a = 0; a < m; ++a)
              {
                const unsigned int gi = idx[a];
                for (int k = M_csr.row_ptr[gi]; k < M_csr.row_ptr[gi + 1];
                     ++k)
                  {
                    const int gj = M_csr.col_ind[k];
                    const int b  = pos[gj];
                    if (b >= 0)
                      M_sub(a, static_cast<unsigned int>(b)) = M_csr.vals[k];
                  }
              }

            // DC_sub from delta restriction (m x m).
            LAPACKFullMatrix<double> DC_sub(m, m);
            for (unsigned int b = 0; b < m; ++b)
              for (unsigned int a = 0; a < m; ++a)
                DC_sub(a, b) = delta(idx[a], idx[b]);

            // B = M_sub * DC_sub  (m x m, dgemm via deal.II)
            LAPACKFullMatrix<double> B(m, m);
            M_sub.mmult(B, DC_sub);

            // Free M_sub and DC_sub right away.
            M_sub.reinit(0, 0);
            DC_sub.reinit(0, 0);

            double fro_sq = 0.0;
            for (unsigned int b = 0; b < m; ++b)
              for (unsigned int a = 0; a < m; ++a)
                fro_sq += B(a, b) * B(b, a);
            return std::sqrt(std::max(fro_sq, 0.0));
          };

          PairResult pr;
          pr.fine_level = l;
          pr.n_fine     = n_fine;

          // Compute interior subblock norms first while delta still holds
          // the raw covariance difference.
          std::cout << "    Computing subblock(box_half) ..." << std::endl;
          pr.err_box_half = subblock_frob(idx_box_half);
          std::cout << "    Computing subblock(box_quarter) ..." << std::endl;
          pr.err_box_quarter = subblock_frob(idx_box_quarter);

          // -----------------------------------------------------------
          // Full-domain weighted Frobenius via in-place trick.
          //
          // Want ||L^T delta L||_F^2 = tr((M*delta)^2)  (delta symmetric).
          // Let X := M * delta (dense n x n).  We avoid an extra n^2
          // buffer by overwriting delta column-by-column with M * (its
          // own column).  After the loop, delta holds X.
          //
          // Memory during this step:  delta (n^2) + 2 vectors of size n.
          // -----------------------------------------------------------
          std::cout << "    Computing full-domain frob (in-place X = M*delta) "
                       "..." << std::endl;
          {
            std::vector<double> col_in(n_fine), col_out(n_fine);
            for (unsigned int j = 0; j < n_fine; ++j)
              {
                for (unsigned int i = 0; i < n_fine; ++i)
                  col_in[i] = delta(i, j);
                M_csr.apply(col_in.data(), col_out.data());
                for (unsigned int i = 0; i < n_fine; ++i)
                  delta(i, j) = col_out[i];
              }
          }
          // Now delta == X.
          double fro_sq = 0.0;
          for (unsigned int j = 0; j < n_fine; ++j)
            for (unsigned int i = 0; i < n_fine; ++i)
              fro_sq += delta(i, j) * delta(j, i);
          pr.err_global = std::sqrt(std::max(fro_sq, 0.0));

          // Free the n_fine x n_fine delta buffer.
          delta.reinit(0, 0);

          results.push_back(pr);

          std::cout << "  CovSelfConv(full) pair (" << l - 1 << "," << l
                    << "): ndofs=" << n_fine
                    << " err_global=" << pr.err_global << std::endl;
          std::cout << "  CovSelfConv(interior) pair (" << l - 1 << "," << l
                    << "): err_box_half=" << pr.err_box_half
                    << " err_box_quarter=" << pr.err_box_quarter
                    << std::endl;

          omp_set_num_threads(1);
          mkl_set_num_threads(1);
        }
    }

  // -----------------------------------------------------------------
  // Output results and rates
  // -----------------------------------------------------------------
  if (rank == 0)
    {
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "square_cov_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);

      ofs << "# Covariance self-convergence: "
             "||L^T (C_f - P C_c P^T) L||_F\n";
      ofs << "# Full-domain errors first\n";
      ofs << "# pair_fine ndofs err_global\n";
      for (const auto &pr : results)
        ofs << pr.fine_level << " " << pr.n_fine << " " << pr.err_global
            << "\n";

      ofs << "# Interior-region errors (reported separately)\n";
      ofs << "# pair_fine ndofs err_box_half err_box_quarter\n";
      for (const auto &pr : results)
        ofs << pr.fine_level << " " << pr.n_fine << " " << pr.err_box_half
            << " " << pr.err_box_quarter << "\n";

      // Consecutive-pair rates
      if (results.size() > 1)
        {
          ofs << "# Rates use ndofs-based denominator:"
                 " -log(e_i/e_{i-1})/(0.5*log(N_i/N_{i-1}))\n";
          ofs << "# pair_fine ndofs_i ndofs_im1 rate_global\n";
          for (size_t i = 1; i < results.size(); ++i)
            {
              const double n_i   = static_cast<double>(results[i].n_fine);
              const double n_im1 = static_cast<double>(results[i - 1].n_fine);
              const double denom = 0.5 * std::log(n_i / n_im1);

              const double rg =
                -std::log(results[i].err_global / results[i - 1].err_global) /
                denom;
              const double rh =
                -std::log(results[i].err_box_half /
                          results[i - 1].err_box_half) /
                denom;
              const double rq =
                -std::log(results[i].err_box_quarter /
                          results[i - 1].err_box_quarter) /
                denom;

              ofs << results[i].fine_level << " " << results[i].n_fine << " "
                  << results[i - 1].n_fine << " " << rg << "\n";
              std::cout << "  CovRate(full) pair=(" << results[i].fine_level - 1
                        << "," << results[i].fine_level
                        << "): global=" << rg << " (denom=" << denom
                        << ")" << std::endl;

              if (i == 1)
                {
                  ofs << "# pair_fine ndofs_i ndofs_im1 rate_box_half"
                         " rate_box_quarter\n";
                }
              ofs << results[i].fine_level << " " << results[i].n_fine << " "
                  << results[i - 1].n_fine << " " << rh << " " << rq << "\n";
              std::cout << "  CovRate(interior) pair=("
                        << results[i].fine_level - 1 << ","
                        << results[i].fine_level
                        << "): box_half=" << rh
                        << " box_quarter=" << rq << std::endl;
            }
        }

      ofs.close();
    }

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence done." << std::endl;
}

// ===========================================================================
// Diagnostics: build grids + transfers only (no assembly) and check that the
// nested prolongation reproduces a linear function exactly.
//   MIN_LEVEL, MAX_LEVEL, PRM (basename in resources/tests)
// ===========================================================================
TEST(MPISquareTest, TransferDiagnostics)
{
  const unsigned int dim = 2;
  const char *env_min = std::getenv("MIN_LEVEL");
  const char *env_max = std::getenv("MAX_LEVEL");
  const char *env_prm = std::getenv("PRM");
  const unsigned int min_level = env_min ? std::atoi(env_min) : 2;
  const unsigned int max_level = env_max ? std::atoi(env_max) : 4;
  const std::string  prm_name  = env_prm ? env_prm : "mpi_spde_square_bump_test.prm";

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR + ("/tests/" + prm_name),
                  RESOURCE_DIR + std::string("/tests/used_transfer_diag.prm"));
  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, max_level, prm);
  const auto        &mpi_comm = operators[max_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);
  const unsigned int n_ranks  = Utilities::MPI::n_mpi_processes(mpi_comm);

  for (int l = max_level; l >= static_cast<int>(min_level); --l)
    {
      prm->triangulation_parameters.n_global_refinements = l;
      operators[l].make_grid();
      operators[l].setup_system();
      if (rank == 0)
        std::cout << "  level " << l << " ndofs=" << operators[l].get_dof_handler().n_dofs() << std::endl;
    }

  // constraint consistency: owned constrained DoFs vs owned DoFs touching a visible exterior cell
  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      const auto &dh = operators[l].get_dof_handler();
      const auto &owned = operators[l].get_locally_owned_dofs();
      const auto &cst = operators[l].get_constraints();
      std::vector<bool> touch(owned.n_elements(), false);
      unsigned int n_ext_owned = 0, n_ext_ghost = 0, n_art = 0;
      for (const auto &c : dh.active_cell_iterators())
        {
          if (c->is_artificial()) { ++n_art; continue; }
          if (c->material_id() == 1)
            {
              if (c->is_locally_owned()) ++n_ext_owned; else ++n_ext_ghost;
              std::vector<types::global_dof_index> idx(dh.get_fe().dofs_per_cell);
              c->get_dof_indices(idx);
              for (auto i : idx) if (owned.is_element(i)) touch[owned.index_within_set(i)] = true;
            }
        }
      unsigned int n_cst = 0, n_touch = 0, n_cst_not_touch = 0, n_touch_not_cst = 0;
      for (const auto i : owned)
        {
          const bool c1 = cst.is_constrained(i), t1 = touch[owned.index_within_set(i)];
          n_cst += c1; n_touch += t1; n_cst_not_touch += (c1 && !t1); n_touch_not_cst += (t1 && !c1);
        }
      const unsigned int g_cst = Utilities::MPI::sum(n_cst, mpi_comm), g_touch = Utilities::MPI::sum(n_touch, mpi_comm),
        g_cnt = Utilities::MPI::sum(n_cst_not_touch, mpi_comm), g_tnc = Utilities::MPI::sum(n_touch_not_cst, mpi_comm),
        g_eo = Utilities::MPI::sum(n_ext_owned, mpi_comm), g_eg = Utilities::MPI::sum(n_ext_ghost, mpi_comm),
        g_art = Utilities::MPI::sum(n_art, mpi_comm);
      if (rank == 0) std::cout << "  level " << l << ": owned DoFs constrained " << g_cst
                               << ", touching exterior " << g_touch
                               << ", constrained-but-not-touching " << g_cnt
                               << ", touching-but-not-constrained " << g_tnc
                               << " | exterior cells owned " << g_eo << " ghost " << g_eg
                               << " artificial cells " << g_art << std::endl;
    }

  // count locally owned fine cells whose parent is absent from this rank's coarse triangulation
  for (unsigned int l = min_level; l < max_level; ++l)
    {
      const auto &coarse_tria = operators[l].get_dof_handler().get_triangulation();
      const auto &fine_dh     = operators[l + 1].get_dof_handler();
      internal::CellIDTranslator<dim> tr(fine_dh.get_triangulation().n_global_coarse_cells(),
                                         fine_dh.get_triangulation().n_global_levels());
      unsigned int missing = 0, total = 0;
      for (const auto &c : fine_dh.active_cell_iterators())
        if (c->is_locally_owned() && c->material_id() != 1)
          {
            ++total;
            const auto id = tr.to_cell_id(tr.translate(c->parent()));
            if (!coarse_tria.contains_cell(id))
              ++missing;
          }
      const unsigned int gm = Utilities::MPI::sum(missing, mpi_comm);
      const unsigned int mx = Utilities::MPI::max(missing, mpi_comm);
      if (rank == 0)
        std::cout << "  levels " << l << "->" << l + 1 << ": owned fine cells with parent absent on their rank: total "
                  << gm << " (max per rank " << mx << ") with " << n_ranks << " ranks" << std::endl;
    }

  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);
if (rank == 0) std::cout << "  nested transfer built" << std::endl;

  // exactness on a linear function, restricted to rows that carry entries
  ScalarFunctionFromFunctionObject<dim> lin(
    [](const Point<dim> &p) { return 1.0 + 2.0 * p[0] + 3.0 * p[1]; });
  for (unsigned int l = min_level + 1; l <= max_level; ++l)
    {
      TrilinosWrappers::MPI::Vector src(operators[l - 1].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector ones(operators[l - 1].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector ref(operators[l].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector dst(operators[l].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector mask(operators[l].get_locally_owned_dofs(), mpi_comm);
      VectorTools::interpolate(operators[l - 1].get_fe_mapping(), operators[l - 1].get_dof_handler(), lin, src);
      VectorTools::interpolate(operators[l].get_fe_mapping(), operators[l].get_dof_handler(), lin, ref);
      ones = 1.0;
      transfers.prolongate(l, dst, src);
      transfers.prolongate(l, mask, ones);
      std::map<types::global_dof_index, Point<dim>> sp;
      DoFTools::map_dofs_to_support_points(operators[l].get_fe_mapping(), operators[l].get_dof_handler(), sp);
      const auto &fc = operators[l].get_constraints();
      double err = 0.0; unsigned int n_rows = 0;
      for (const auto i : operators[l].get_locally_owned_dofs())
        if (std::abs(mask[i]) > 0.5)
          {
            ++n_rows; err = std::max(err, std::abs(dst[i] - ref[i]));
            if (std::abs(dst[i] - ref[i]) > 1e-8)
              std::cout << "    [rank " << rank << "] bad row dof " << i << " at " << sp[i]
                        << " constrained=" << fc.is_constrained(i) << " Pf=" << dst[i]
                        << " f=" << ref[i] << " P1=" << mask[i] << std::endl;
          }
      err = Utilities::MPI::max(err, mpi_comm);
      n_rows = Utilities::MPI::sum(n_rows, mpi_comm);
      if (rank == 0)
        std::cout << "  prolongation " << l - 1 << "->" << l << ": rows with entries " << n_rows
                  << ", max |P f - f| on linear f = " << std::scientific << err << std::endl;
      EXPECT_LT(err, 1e-10);
    }
}
