#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/multigrid.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <map>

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
                                const std::string              &region = "")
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

    QGauss<dim>   quad(fe.degree + 1);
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

              solver.solve(operators[l],
                           operators[l].get_solution(),
                           operators[l].get_rhs(),
                           preconditioner);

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
//   Deterministic test: compute C = A^{-1} M A^{-T} on two levels,
//   interpolate coarse covariance to fine grid via prolongation matrix.
// ===========================================================================
TEST(MPISquareTest, CovarianceSelfConvergence)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level    = std::getenv("LEVEL");
  const char  *env_dat_file = std::getenv("DAT_FILE");
  unsigned int level        = env_level ? std::atoi(env_level) : 1;

  const unsigned int coarse_level = level;
  const unsigned int fine_level   = level + 1;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_spde_square_cov_conv.prm");

  // Build both levels
  MGLevelObject<MPIVariableOrder<dim>> operators(coarse_level, fine_level, prm);

  const auto        &mpi_comm = operators[fine_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence (square): coarse_level="
              << coarse_level << " fine_level=" << fine_level << std::endl;

  for (int l = fine_level; l >= static_cast<int>(coarse_level); --l)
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

  // Assemble interior mass matrix on fine level
  TrilinosWrappers::SparseMatrix fine_mass;
  assemble_interior_mass_matrix(operators[fine_level], fine_mass);

  // -----------------------------------------------------------------
  // Compute covariance matrix C = A^{-1} M A^{-T} on each level.
  // Since A is symmetric: C = A^{-1} M A^{-1}.
  // Strategy: for each basis vector e_i, compute M e_i, then solve
  //   A z_i = M e_i, giving z_i = A^{-1} M e_i (column i of C).
  // -----------------------------------------------------------------

  // Lambda to compute dense covariance on a given level
  auto compute_covariance = [&](const unsigned int lvl) -> FullMatrix<double> {
    auto       &prob   = operators[lvl];
    const auto &dh     = prob.get_dof_handler();
    const auto &owned  = prob.get_locally_owned_dofs();
    const auto  n_dofs = dh.n_dofs();

    // Assemble mass matrix on this level (all interior cells)
    TrilinosWrappers::SparseMatrix lvl_mass;
    assemble_interior_mass_matrix(prob, lvl_mass);

    TrilinosWrappers::MPI::Vector e_i(owned, mpi_comm);
    TrilinosWrappers::MPI::Vector Me_i(owned, mpi_comm);

    // Gather columns of C into a dense matrix (on rank 0)
    FullMatrix<double> C(n_dofs, n_dofs);

    for (unsigned int i = 0; i < n_dofs; ++i)
      {
        // e_i = unit vector
        e_i = 0;
        if (owned.is_element(i))
          e_i[i] = 1.0;
        e_i.compress(VectorOperation::insert);

        // Me_i = M * e_i
        Me_i = 0;
        lvl_mass.vmult(Me_i, e_i);

        // Solve A z = Me_i  =>  z = A^{-1} M e_i
        prob.get_rhs()      = Me_i;
        prob.get_solution() = 0;
        prob.solve();

        // Gather solution to all processes
        TrilinosWrappers::MPI::Vector z_full(prob.get_locally_owned_dofs(),
                                             mpi_comm);
        z_full = prob.get_solution();

        // Collect on rank 0
        IndexSet all_dofs(n_dofs);
        all_dofs.add_range(0, n_dofs);
        TrilinosWrappers::MPI::Vector z_gathered(all_dofs, mpi_comm);
        z_gathered = z_full;

        if (rank == 0)
          for (unsigned int j = 0; j < n_dofs; ++j)
            C(j, i) = z_gathered[j];
      }

    return C;
  };

  if (rank == 0)
    std::cout << "  Computing covariance on coarse level..." << std::endl;
  FullMatrix<double> C_coarse = compute_covariance(coarse_level);

  if (rank == 0)
    std::cout << "  Computing covariance on fine level..." << std::endl;
  FullMatrix<double> C_fine = compute_covariance(fine_level);

  // -----------------------------------------------------------------
  // Interpolate coarse covariance to fine grid: C_proj = P C_c P^T
  // -----------------------------------------------------------------

  const unsigned int n_fine = operators[fine_level].get_dof_handler().n_dofs();
  const unsigned int n_coarse =
    operators[coarse_level].get_dof_handler().n_dofs();

  // Get the prolongation matrix P (fine_dofs x coarse_dofs) as dense on rank 0
  const auto &fine_owned   = operators[fine_level].get_locally_owned_dofs();
  const auto &coarse_owned = operators[coarse_level].get_locally_owned_dofs();

  FullMatrix<double> P_dense(n_fine, n_coarse);
  {
    TrilinosWrappers::MPI::Vector e_c(coarse_owned, mpi_comm);
    TrilinosWrappers::MPI::Vector p_col(fine_owned, mpi_comm);

    IndexSet all_fine(n_fine);
    all_fine.add_range(0, n_fine);
    TrilinosWrappers::MPI::Vector p_col_gathered(all_fine, mpi_comm);

    for (unsigned int j = 0; j < n_coarse; ++j)
      {
        e_c = 0;
        if (coarse_owned.is_element(j))
          e_c[j] = 1.0;
        e_c.compress(VectorOperation::insert);

        p_col = 0;
        transfers.prolongate(fine_level, p_col, e_c);

        p_col_gathered = p_col;

        if (rank == 0)
          for (unsigned int i = 0; i < n_fine; ++i)
            P_dense(i, j) = p_col_gathered[i];
      }
  }

  // Compute Frobenius-norm error on rank 0
  double frob_error = 0.0;
  if (rank == 0)
    {
      // C_proj = P * C_coarse * P^T
      FullMatrix<double> PC(n_fine, n_coarse);
      P_dense.mmult(PC, C_coarse); // PC = P * C_coarse
      FullMatrix<double> PCP(n_fine, n_fine);
      PC.mTmult(PCP, P_dense); // PCP = PC * P^T = P C_c P^T

      // delta = C_fine - P C_c P^T
      FullMatrix<double> delta(n_fine, n_fine);
      delta.copy_from(C_fine);
      delta.add(-1.0, PCP);

      frob_error = delta.frobenius_norm();

      std::cout << "CovarianceSelfConvergence: ndofs_fine=" << n_fine
                << " ||C_f - P C_c P^T||_F=" << frob_error << std::endl;

      // Append to .dat file
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "square_cov_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);
      ofs << n_fine << " " << frob_error << "\n";
      ofs.close();
    }

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence done." << std::endl;
}
