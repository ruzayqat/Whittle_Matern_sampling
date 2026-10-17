#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <map>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;


TEST(MPIMaTest, TestProblem)
{
  const unsigned int dim = 2;
  auto               prm = std::make_shared<TestParameters<dim>>();

  prm->initialize(RESOURCE_DIR "/tests/mpi_ma_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_ma_test.prm");

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);
  if (rank == 0)
    std::cout << "Constructing the discrete operator ... \n";

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();

  const auto &dof_handler           = problem.get_dof_handler();
  const auto &mapping               = problem.get_fe_mapping();
  const auto &far_field_constraints = problem.get_constraints();

  if (rank == 0)
    std::cout << "Performing MC simulation ... \n";

  unsigned int n_sampling = 10;

  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(
    mpi_communicator, 0.0, 1.0);

  auto &rhs      = problem.get_rhs();
  auto &solution = problem.get_solution();

  TrilinosWrappers::MPI::Vector mean_solution(problem.get_locally_owned_dofs(),
                                              mpi_communicator);
  mean_solution = 0;

  std::vector<TrilinosWrappers::MPI::Vector> sampling_vector(
    n_sampling,
    TrilinosWrappers::MPI::Vector(problem.get_locally_owned_dofs(),
                                  mpi_communicator));

  int next_milestone = 0; // Next milestone percentage (0, 10, 20,...)

  for (unsigned int kk = 0; kk < n_sampling; ++kk)
    {
      // Simulate work (replace with your actual workload)
      std::this_thread::sleep_for(std::chrono::milliseconds(30));

      // Calculate progress after current iteration (0-100)
      int current_percent = (100 * (kk + 1)) / n_sampling;

      // Print when reaching next milestone
      if (current_percent >= next_milestone)
        {
          std::cout << "\rProgress: " << next_milestone << "%" << std::flush;
          next_milestone += 5; // Update to next 10% milestone
        }

      solution = 0;
      rhs      = 0;
      random_generator.get_distributed_random_rhs(dof_handler,
                                                  far_field_constraints,
                                                  rhs);
      problem.solve();
      problem.output_results("ma_field" + std::to_string(kk));
      mean_solution.add(1.0 / n_sampling, solution);
      sampling_vector[kk] = solution;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results("ma_field_mean");
}


// ---------------------------------------------------------------------------
// Helper: assemble interior-only mass matrix (material_id == 0 cells)
// ---------------------------------------------------------------------------
namespace
{
  template <int dim>
  void
  assemble_mass_matrix_filtered(MPIVariableOrder<dim>          &problem,
                                TrilinosWrappers::SparseMatrix &mass_matrix,
                                const int                       user_index_target,
                                const bool                      interior_only)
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

    // Gauss rule of the cell type (QGaussSimplex on triangles)
    const Quadrature<dim> quad =
      fe.reference_cell().template get_gauss_type_quadrature<dim>(fe.degree + 1);
    FEValues<dim> fe_v(mapping, fe, quad, update_values | update_JxW_values);
    FullMatrix<double> local_mass(fe.dofs_per_cell, fe.dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      {
        if (!cell->is_locally_owned())
          continue;

        if (interior_only && cell->material_id() != 0)
          continue;

        if (user_index_target >= 0 &&
            static_cast<int>(cell->user_index()) != user_index_target)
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

  template <int dim>
  void
  assemble_interior_mass_matrix(MPIVariableOrder<dim>          &problem,
                                TrilinosWrappers::SparseMatrix &mass_matrix)
  {
    assemble_mass_matrix_filtered(problem, mass_matrix, -1, true);
  }

  template <int dim>
  void
  assemble_user_index_mass_matrix(MPIVariableOrder<dim>          &problem,
                                  TrilinosWrappers::SparseMatrix &mass_matrix,
                                  const unsigned int              user_index)
  {
    assemble_mass_matrix_filtered(problem,
                                  mass_matrix,
                                  static_cast<int>(user_index),
                                  false);
  }
} // namespace


// ===========================================================================
// Test 1: Generate 100 MC samples at a given refinement level
// ===========================================================================
TEST(MPIMaTest, GenerateSamples)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level     = std::getenv("LEVEL");
  const char  *env_n_samples = std::getenv("N_SAMPLES");
  unsigned int level         = env_level ? std::atoi(env_level) : 1;
  unsigned int n_samples     = env_n_samples ? std::atoi(env_n_samples) : 100;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_ma_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_ma_gen.prm");
  prm->triangulation_parameters.n_global_refinements =
    level + prm->triangulation_parameters.n_global_refinements;

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_communicator = problem.get_mpi_communicator();
  const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_communicator);

  if (rank == 0)
    std::cout << "GenerateSamples: level=" << level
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
      problem.output_results("ma_sample_l" + std::to_string(level) + "_" +
                               std::to_string(kk),
                             "output_results/");
      mean_solution.add(1.0 / n_samples, solution);

      if (rank == 0 && ((kk + 1) % 10 == 0))
        std::cout << "  sample " << kk + 1 << "/" << n_samples << std::endl;
    }
  mean_solution.compress(VectorOperation::add);

  solution = mean_solution;
  problem.output_results("ma_mean_l" + std::to_string(level),
                         "output_results/");

  if (rank == 0)
    std::cout << "GenerateSamples done." << std::endl;
}


// ===========================================================================
// Test 2: Solution self-convergence  E[||u_f - P u_c||^2_M]
//   Generate random RHS on fine mesh, restrict to coarse, solve both,
//   prolongate coarse solution, measure mass-weighted L2 difference.
// ===========================================================================
TEST(MPIMaTest, SolutionSelfConvergence)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level     = std::getenv("LEVEL");
  const char  *env_n_samples = std::getenv("N_SAMPLES");
  const char  *env_dat_file  = std::getenv("DAT_FILE");
  unsigned int level         = env_level ? std::atoi(env_level) : 1;
  unsigned int n_samples     = env_n_samples ? std::atoi(env_n_samples) : 100;

  // Coarse level = level, fine level = level + 1
  const unsigned int coarse_level = level;
  const unsigned int fine_level   = level + 1;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_ma_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_ma_sol_conv.prm");

  // Build both levels in an MGLevelObject
  MGLevelObject<MPIVariableOrder<dim>> operators(coarse_level, fine_level, prm);

  const auto        &mpi_comm = operators[fine_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "SolutionSelfConvergence: coarse_level=" << coarse_level
              << " fine_level=" << fine_level << " n_samples=" << n_samples
              << std::endl;

  // Initialize both levels (fine first, then coarse — same as MG solver)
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

  // Build transfer operators (prolongation P and restriction R)
  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);

  // Fine-level references
  const auto &fine_dh          = operators[fine_level].get_dof_handler();
  const auto &fine_constraints = operators[fine_level].get_constraints();
  const auto &fine_owned       = operators[fine_level].get_locally_owned_dofs();

  // Assemble fine-level mass matrices: per user_index (1..5) and global interior.
  std::map<unsigned int, TrilinosWrappers::SparseMatrix> fine_mass_by_ui;
  for (unsigned int ui = 1; ui <= 5; ++ui)
    {
      fine_mass_by_ui.emplace(ui, TrilinosWrappers::SparseMatrix());
      assemble_user_index_mass_matrix(operators[fine_level],
                                      fine_mass_by_ui[ui],
                                      ui);
    }

  TrilinosWrappers::SparseMatrix fine_mass_global;
  assemble_interior_mass_matrix(operators[fine_level], fine_mass_global);

  // Random generator (operates on fine mesh)
  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(mpi_comm,
                                                                       0.0,
                                                                       1.0);

  // Coarse-level references
  const auto &coarse_owned = operators[coarse_level].get_locally_owned_dofs();

  // Accumulators: per-user_index and global interior
  std::map<unsigned int, double> sum_sq_error_by_ui;
  for (unsigned int ui = 1; ui <= 5; ++ui)
    sum_sq_error_by_ui[ui] = 0.0;
  double sum_sq_error_global = 0.0;

  // Temporary vectors
  TrilinosWrappers::MPI::Vector b_coarse(coarse_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector P_u_coarse(fine_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector diff(fine_owned, mpi_comm);
  TrilinosWrappers::MPI::Vector M_diff(fine_owned, mpi_comm);

  for (unsigned int kk = 0; kk < n_samples; ++kk)
    {
      // (a) Generate random RHS on fine mesh: b_f = M_f^{1/2} xi
      auto &rhs_fine = operators[fine_level].get_rhs();
      rhs_fine       = 0;
      random_generator.get_distributed_random_rhs(fine_dh,
                                                  fine_constraints,
                                                  rhs_fine);

      // (b) Restrict fine RHS to coarse: b_c = R * b_f
      b_coarse = 0;
      transfers.restrict_and_add(fine_level, b_coarse, rhs_fine);

      // (c) Inject restricted RHS into coarse solver
      operators[coarse_level].get_rhs() = b_coarse;

      // (d) Solve on both levels
      operators[fine_level].get_solution()   = 0;
      operators[coarse_level].get_solution() = 0;
      operators[fine_level].solve();
      operators[coarse_level].solve();

      // (e) Prolongate coarse solution to fine grid: P * u_c
      P_u_coarse = 0;
      transfers.prolongate(fine_level,
                           P_u_coarse,
                           operators[coarse_level].get_solution());

      // (f) Compute diff = u_f - P u_c
      diff = operators[fine_level].get_solution();
      diff -= P_u_coarse;

      // (g) Compute user_index-specific and global errors
      std::map<unsigned int, double> sq_error_by_ui;
      for (unsigned int ui = 1; ui <= 5; ++ui)
        {
          M_diff = 0;
          fine_mass_by_ui[ui].vmult(M_diff, diff);
          sq_error_by_ui[ui] = diff * M_diff;
          sum_sq_error_by_ui[ui] += sq_error_by_ui[ui];
        }

      M_diff = 0;
      fine_mass_global.vmult(M_diff, diff);
      const double sq_error_global = diff * M_diff;
      sum_sq_error_global += sq_error_global;

      if (rank == 0 && ((kk + 1) % 10 == 0))
        std::cout << "  sample " << kk + 1 << "/" << n_samples
                  << "  sq_error_ui1=" << sq_error_by_ui[1]
                  << "  sq_error_global=" << sq_error_global << std::endl;
    }

  const unsigned int ndofs_fine = fine_dh.n_dofs();

  if (rank == 0)
    {
      std::map<unsigned int, double> rms_error_by_ui;
      for (unsigned int ui = 1; ui <= 5; ++ui)
        rms_error_by_ui[ui] =
          std::sqrt(sum_sq_error_by_ui[ui] / static_cast<double>(n_samples));
      const double rms_error_global =
        std::sqrt(sum_sq_error_global / static_cast<double>(n_samples));

      std::cout << "SolutionSelfConvergence result: ndofs=" << ndofs_fine
                << " rms_error_ui1=" << rms_error_by_ui[1]
                << " rms_error_ui2=" << rms_error_by_ui[2]
                << " rms_error_ui3=" << rms_error_by_ui[3]
                << " rms_error_ui4=" << rms_error_by_ui[4]
                << " rms_error_ui5=" << rms_error_by_ui[5]
                << " rms_error_global=" << rms_error_global << std::endl;

      // Append to .dat file
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "ma_sol_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);
      // Columns: ndofs ui1 ui2 ui3 ui4 ui5 global
      ofs << ndofs_fine;
      for (unsigned int ui = 1; ui <= 5; ++ui)
        ofs << " " << rms_error_by_ui[ui];
      ofs << " " << rms_error_global << "\n";
      ofs.close();
    }
}


// ===========================================================================
// Test 3: Covariance self-convergence  ||L^T (C_f - P C_c P^T) L||_F
//   Deterministic test: compute C = A^{-1} M A^{-T} on two levels,
//   interpolate coarse covariance to fine grid via prolongation matrix.
// ===========================================================================
TEST(MPIMaTest, DISABLED_CovarianceSelfConvergence)
{
  const unsigned int dim = 2;

  // Read env vars
  const char  *env_level    = std::getenv("LEVEL");
  const char  *env_dat_file = std::getenv("DAT_FILE");
  unsigned int level        = env_level ? std::atoi(env_level) : 1;

  const unsigned int coarse_level = level;
  const unsigned int fine_level   = level + 1;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_ma_test.prm",
                  RESOURCE_DIR "/tests/used_mpi_ma_cov_conv.prm");

  // Build both levels
  MGLevelObject<MPIVariableOrder<dim>> operators(coarse_level, fine_level, prm);

  const auto        &mpi_comm = operators[fine_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence: coarse_level=" << coarse_level
              << " fine_level=" << fine_level << std::endl;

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
  //
  // We compute P C_c P^T column by column:
  //   For each j: (P C_c P^T)[:,j] = P * (C_c * (P^T e_j))
  //   i.e., restrict e_j to coarse (via P^T), multiply by C_c, prolongate.
  //
  // But we have P as a sparse matrix, so we use it directly on rank 0
  // with dense operations.
  // -----------------------------------------------------------------

  const unsigned int n_fine = operators[fine_level].get_dof_handler().n_dofs();
  const unsigned int n_coarse =
    operators[coarse_level].get_dof_handler().n_dofs();

  // Get the prolongation matrix P (fine_dofs x coarse_dofs) as dense on rank 0
  // We extract it column-by-column using the sparse matrix vmult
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

      // Assemble interior mass matrix on fine level as dense for Cholesky
      // For the weighted norm: ||L^T delta L||_F where L = chol(M_fine)
      // For now, use plain Frobenius norm of delta
      // (The mass-weighted version requires dense Cholesky of M_fine)
      frob_error = delta.frobenius_norm();

      std::cout << "CovarianceSelfConvergence: ndofs_fine=" << n_fine
                << " ||C_f - P C_c P^T||_F=" << frob_error << std::endl;

      // Append to .dat file
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "ma_cov_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);
      ofs << n_fine << " " << frob_error << "\n";
      ofs.close();
    }

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence done." << std::endl;
}