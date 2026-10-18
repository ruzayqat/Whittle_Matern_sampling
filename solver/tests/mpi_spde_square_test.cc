#include <deal.II/dofs/dof_tools.h>

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/lac/la_parallel_vector.h>
#include <deal.II/lac/read_write_vector.h>

#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_matrix.h>
#include <deal.II/multigrid/multigrid.h>
#include <deal.II/multigrid/mg_transfer_global_coarsening.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/base/mpi_remote_point_evaluation.h>
#include <deal.II/numerics/vector_tools_evaluate.h>
#include <sstream>
#include <deal.II/base/timer.h>
#include <deal.II/numerics/vector_tools.h>
#include <deal.II/grid/cell_id_translator.h>

#include <gsl/gsl_sf_bessel.h>
#include <gsl/gsl_sf_gamma.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <stdexcept>

#include "mkl_stub.h"
#include "omp_stub.h"

// Direct LAPACK prototypes for inversion with optimal workspace
extern "C"
{
  void
  dgetrf_(const int *m,
          const int *n,
          double    *a,
          const int *lda,
          int       *ipiv,
          int       *info);
  void
  dgetri_(const int *n,
          double    *a,
          const int *lda,
          const int *ipiv,
          double    *work,
          const int *lwork,
          int       *info);
}

#include "FractionalVO/MGSmootherPrimitive.h"
#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/gmsh_ellipse.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;


// ---------------------------------------------------------------------------
// Non-nested inter-level transfer for varsigma-graded covariance convergence.
//
// The graded mesh family is built by re-meshing independently at every level
// (h_bulk = h_base / 2^level, with boundary elements ~ h_bulk^varsigma), so
// consecutive meshes are NOT nested and the cell-parent based MG transfer
// cannot be used. This wrapper builds a geometric (interpolation) transfer
// between the two DoFHandlers using deal.II's MGTwoLevelTransferNonNested
// (RemotePointEvaluation under the hood, supports FE_SimplexP). It exposes the
// same prolongate()/restrict_and_add() API the test previously used.
//
// Trilinos vectors (used everywhere else in the solver) are bridged to/from
// LinearAlgebra::distributed::Vector (required by the non-nested transfer) via
// ReadWriteVector on the locally-owned range.
// ---------------------------------------------------------------------------
template <int dim>
class MGSimplexNonNestedTransfer
{
public:
  using TVec = dealii::TrilinosWrappers::MPI::Vector;
  using DVec = dealii::LinearAlgebra::distributed::Vector<double>;

  void
  build(dealii::MGLevelObject<MPIVariableOrder<dim>> &mg_problem)
  {
    min_level = mg_problem.min_level();
    max_level = mg_problem.max_level();

    const unsigned int n_pairs = max_level - min_level;
    transfers.resize(n_pairs);
    mappings.resize(2 * n_pairs);
    owned.resize(max_level - min_level + 1);
    relevant.resize(max_level - min_level + 1);

    for (unsigned int l = min_level; l <= max_level; ++l)
      {
        owned[l - min_level]    = mg_problem[l].get_locally_owned_dofs();
        relevant[l - min_level] = mg_problem[l].get_locally_relevant_dofs();
      }
    comm = mg_problem[min_level].get_mpi_communicator();

    for (unsigned int l = min_level + 1; l <= max_level; ++l)
      {
        auto &fine_op   = mg_problem[l];
        auto &coarse_op = mg_problem[l - 1];

        const unsigned int p = l - min_level - 1;

        // Persist mappings: reinit() reads them; keep alive for safety.
        mappings[2 * p] =
          std::make_shared<dealii::MappingFE<dim, dim>>(fine_op.get_fe_mapping());
        mappings[2 * p + 1] =
          std::make_shared<dealii::MappingFE<dim, dim>>(coarse_op.get_fe_mapping());

        auto t = std::make_shared<
          dealii::MGTwoLevelTransferNonNested<dim, DVec>>(
          typename dealii::MGTwoLevelTransferNonNested<dim, DVec>::AdditionalData(
            1e-6, 0, /*enforce_all_points_found=*/false));

        t->reinit(fine_op.get_dof_handler(),
                  coarse_op.get_dof_handler(),
                  *mappings[2 * p],
                  *mappings[2 * p + 1],
                  fine_op.get_constraints(),
                  coarse_op.get_constraints());

        transfers[p] = t;
      }
  }

  // dst (fine) = P * src (coarse). The caller zeroes dst beforehand.
  void
  prolongate(const unsigned int to_level,
             TVec              &dst,
             const TVec        &src) const
  {
    const unsigned int p = to_level - min_level - 1;
    DVec src_d = make_dvec(to_level - 1);
    DVec dst_d = make_dvec(to_level);
    to_dvec(src, to_level - 1, src_d);
    dst_d = 0.0;
    transfers[p]->prolongate_and_add(dst_d, src_d);
    from_dvec(dst_d, to_level, dst);
  }

  // dst (coarse) += R * src (fine), R = P^T. Caller zeroes dst beforehand.
  void
  restrict_and_add(const unsigned int from_level,
                   TVec              &dst,
                   const TVec        &src) const
  {
    const unsigned int p = from_level - min_level - 1;
    DVec src_d = make_dvec(from_level);
    DVec dst_d = make_dvec(from_level - 1);
    to_dvec(src, from_level, src_d);
    dst_d = 0.0;
    transfers[p]->restrict_and_add(dst_d, src_d);
    add_from_dvec(dst_d, from_level - 1, dst);
  }

private:
  DVec
  make_dvec(const unsigned int level) const
  {
    DVec v(owned[level - min_level], relevant[level - min_level], comm);
    return v;
  }

  void
  to_dvec(const TVec &t, const unsigned int level, DVec &d) const
  {
    dealii::LinearAlgebra::ReadWriteVector<double> rw(owned[level - min_level]);
    rw.import_elements(t, dealii::VectorOperation::insert);
    d.import_elements(rw, dealii::VectorOperation::insert);
    d.update_ghost_values();
  }

  void
  from_dvec(const DVec &d, const unsigned int level, TVec &t) const
  {
    dealii::LinearAlgebra::ReadWriteVector<double> rw(owned[level - min_level]);
    rw.import_elements(d, dealii::VectorOperation::insert);
    t.import_elements(rw, dealii::VectorOperation::insert);
  }

  void
  add_from_dvec(const DVec &d, const unsigned int level, TVec &t) const
  {
    dealii::LinearAlgebra::ReadWriteVector<double> rw(owned[level - min_level]);
    rw.import_elements(d, dealii::VectorOperation::insert);
    t.import_elements(rw, dealii::VectorOperation::add);
  }

  unsigned int min_level = 0;
  unsigned int max_level = 0;
  MPI_Comm     comm      = MPI_COMM_WORLD;

  std::vector<std::shared_ptr<dealii::MGTwoLevelTransferNonNested<dim, DVec>>>
                                                            transfers;
  std::vector<std::shared_ptr<dealii::MappingFE<dim, dim>>> mappings;
  std::vector<dealii::IndexSet>                             owned;
  std::vector<dealii::IndexSet>                             relevant;
};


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


namespace
{
  template <int dim>
  void
  run_solution_self_convergence(const std::string &prm_file,
                                const std::string &used_prm_file,
                                const std::string &default_dat_file,
                                const std::string &label)
  {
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

    // SOL_PRM=<name>: parameter file under resources/tests instead of the default one
    const char *env_sol_prm = std::getenv("SOL_PRM");
    auto        prm         = std::make_shared<TestParameters<dim>>();
    prm->initialize(RESOURCE_DIR + ("/tests/" + (env_sol_prm ? std::string(env_sol_prm) : prm_file)),
                    RESOURCE_DIR + ("/tests/" + used_prm_file));

    MGLevelObject<MPIVariableOrder<dim>> operators(min_level, fine_level, prm);

    const auto        &mpi_comm = operators[fine_level].get_mpi_communicator();
    const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

    if (rank == 0)
      std::cout << "SolutionSelfConvergence (" << label
                << "): min_level=" << min_level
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
        assemble_interior_mass_matrix(operators[l],
                                      level_mass_right[l],
                                      "right");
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
    std::map<unsigned int, double> sum_sq_error_left;
    std::map<unsigned int, double> sum_sq_error_right;
    std::map<unsigned int, double> sum_sq_error_global;
    // Consecutive-pair accumulators: ||u_l - P_{l,l-1} u_{l-1}||_{M_l}
    std::map<unsigned int, double> sum_sq_self_left;
    std::map<unsigned int, double> sum_sq_self_right;
    std::map<unsigned int, double> sum_sq_self_global;

    for (unsigned int l = min_level; l <= fine_level; ++l)
      {
        const auto &owned = operators[l].get_locally_owned_dofs();
        rhs_by_level.emplace(l,
                             TrilinosWrappers::MPI::Vector(owned, mpi_comm));
        solution_by_level.emplace(
          l, TrilinosWrappers::MPI::Vector(owned, mpi_comm));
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
                mg_smoother.set_steps(
                  prm->multigrid_parameters.smoother_n_steps);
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
                        std::cout << "  [MG level " << l
                                  << "] Estimated condition number: "
                                  << condition_number << std::endl;
                      });

                    solver.connect([l](const unsigned int iteration,
                                       const double       check_value,
                                       const VectorType &) {
                      std::cout << "  [MG level " << l << "] PCG iterate "
                                << iteration << ": " << check_value
                                << std::endl;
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
            transfers.prolongate(l,
                                 u_coarse_prolongated,
                                 solution_by_level[l - 1]);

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
          std::cout
            << "  sample " << kk + 1 << "/" << n_samples
            << "  sq_error_left(min_level)="
            << sum_sq_error_left[min_level] / static_cast<double>(kk + 1)
            << std::endl;
      }

    if (rank == 0)
      {
        std::string dat_path =
          env_dat_file ? std::string(env_dat_file) : default_dat_file;
        std::ofstream ofs(dat_path, std::ios::app);

        // Header
        ofs
          << "# Reference-based errors: rmsE = sqrt(E[||u_fine - P u_l||^2_{M_fine}])\\n";
        ofs << "# level ndofs rms_ref_left rms_ref_right rms_ref_global\\n";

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

            std::cout << "RefBased result: level=" << l << " ndofs=" << ndofs
                      << " rms_error_left=" << rms_error_left
                      << " rms_error_right=" << rms_error_right
                      << " rms_error_global=" << rms_error_global
                      << solver_info << std::endl;
            ofs << l << " " << ndofs << " " << rms_error_left << " "
                << rms_error_right << " " << rms_error_global << "\\n";
          }

        // Consecutive-pair self-convergence: E_l = ||u_l - P_{l,l-1}
        // u_{l-1}||_{M_l}
        ofs
          << "# Consecutive-pair self-convergence: E_l = sqrt(E[||u_l - P u_{l-1}||^2_{M_l}])\\n";
        ofs << "# level ndofs rms_self_left rms_self_right rms_self_global\\n";

        for (unsigned int l = min_level + 1; l <= fine_level; ++l)
          {
            const double rms_self_left =
              std::sqrt(sum_sq_self_left[l] / n_samples);
            const double rms_self_right =
              std::sqrt(sum_sq_self_right[l] / n_samples);
            const double rms_self_global =
              std::sqrt(sum_sq_self_global[l] / n_samples);
            const auto ndofs = operators[l].get_dof_handler().n_dofs();

            std::cout << "SelfConv result: level=" << l << " ndofs=" << ndofs
                      << " rms_self_left=" << rms_self_left
                      << " rms_self_right=" << rms_self_right
                      << " rms_self_global=" << rms_self_global << std::endl;
            ofs << l << " " << ndofs << " " << rms_self_left << " "
                << rms_self_right << " " << rms_self_global << "\\n";
          }

        ofs.close();
      }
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
  run_solution_self_convergence<dim>("mpi_spde_square_test.prm",
                                     "used_mpi_spde_square_sol_conv.prm",
                                     "square_sol_conv.dat",
                                     "square");
}


TEST(MPISquareTest, SolutionSelfConvergenceBump)
{
  const unsigned int dim = 2;
  run_solution_self_convergence<dim>("mpi_spde_square_bump_test.prm",
                                     "used_mpi_spde_square_bump_sol_conv.prm",
                                     "square_bump_sol_conv.dat",
                                     "square-bump");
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
#ifdef HAS_MKL
  mkl_set_num_threads(1);
#endif

  // Read env vars
  const char  *env_min      = std::getenv("MIN_LEVEL");
  const char  *env_max      = std::getenv("MAX_LEVEL");
  const char  *env_dat_file = std::getenv("DAT_FILE");
  unsigned int min_level    = env_min ? std::atoi(env_min) : 1;
  unsigned int max_level    = env_max ? std::atoi(env_max) : 3;

  auto prm = std::make_shared<TestParameters<dim>>();
  const char *env_prm_file = std::getenv("PRM_FILE");
  prm->initialize(env_prm_file ? std::string(env_prm_file) :
                                 std::string(RESOURCE_DIR "/tests/mpi_spde_square_test.prm"),
                  std::string(RESOURCE_DIR "/tests/used_mpi_spde_square_cov_conv.prm"));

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
  MGSimplexNestedTransfer<dim> transfers;  // library transfer: geometric if nested, explicit interpolation otherwise
  transfers.build(operators);

  // -----------------------------------------------------------------
  // Helper: gather a distributed sparse matrix to a dense matrix
  // on rank 0 via column-by-column vmult.  All ranks must participate.
  // -----------------------------------------------------------------
  auto sparse_to_dense =
    [&](const TrilinosWrappers::SparseMatrix &sparse,
        const unsigned int                    n,
        const IndexSet &owned) -> LAPACKFullMatrix<double> {
    LAPACKFullMatrix<double>      dense(n, n);
    TrilinosWrappers::MPI::Vector e(owned, mpi_comm);
    TrilinosWrappers::MPI::Vector col_out(owned, mpi_comm);

    IndexSet all(n);
    all.add_range(0, n);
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
            dense(i, j) = col_gathered[i];
      }
    return dense;
  };

  // -----------------------------------------------------------------
  // Compute covariance C = A^{-1} M A^{-T} = G M G^T  (G = A^{-1})
  //
  // Steps per level:
  //   1. Build dense A via operator vmult on unit vectors (all ranks)
  //   2. Build dense M from sparse interior mass (all ranks)
  //   3. On rank 0: invert A → G, compute C = G M G^T
  // -----------------------------------------------------------------
  std::map<unsigned int, LAPACKFullMatrix<double>> C_by_level;
  std::map<unsigned int, LAPACKFullMatrix<double>> M_by_level;
  std::map<unsigned int, std::vector<Point<dim>>>  dof_coords_by_level;
  std::map<unsigned int, std::vector<bool>>        constrained_by_level;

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

      // Constrained (exterior) DoFs on all ranks: their columns of A are the
      // identity, so the (expensive) operator application can be skipped.
      std::vector<int> is_constrained_all(n, 0);
      {
        std::vector<int> loc(n, 0);
        for (const auto i : owned)
          if (prob.get_constraints().is_constrained(i))
            loc[i] = 1;
        MPI_Allreduce(loc.data(), is_constrained_all.data(), n, MPI_INT, MPI_SUM, mpi_comm);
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
          if (is_constrained_all[j])
            {
              if (rank == 0)
                A_dense(j, j) = 1.0;
              continue;
            }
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

      // --- Build dense interior mass matrix ---
      if (rank == 0)
        std::cout << "    Building dense M ..." << std::endl;

      TrilinosWrappers::SparseMatrix mass_sparse;
      assemble_interior_mass_matrix(prob, mass_sparse);
      LAPACKFullMatrix<double> M_dense = sparse_to_dense(mass_sparse, n, owned);
      // Constrained (exterior / interface) DoFs are not degrees of freedom of
      // the field: remove them from the white-noise mass matrix so that the
      // covariance C = G M G^T vanishes on them (G is the identity there).
      {
        const auto         &cst = prob.get_constraints();
        std::vector<double> local_flag(n, 0.0), flag(n, 0.0);
        for (const auto i : owned)
          if (cst.is_constrained(i))
            local_flag[i] = 1.0;
        MPI_Reduce(local_flag.data(), flag.data(), n, MPI_DOUBLE, MPI_SUM, 0, mpi_comm);
        if (rank == 0)
          {
            std::vector<bool> c(n, false);
            unsigned int      n_c = 0;
            for (unsigned int i = 0; i < n; ++i)
              if (flag[i] > 0.5) { c[i] = true; ++n_c; }
            for (unsigned int i = 0; i < n; ++i)
              if (c[i])
                for (unsigned int j = 0; j < n; ++j)
                  { M_dense(i, j) = 0.0; M_dense(j, i) = 0.0; }
            constrained_by_level[l] = c;
            std::cout << "    constrained DoFs removed from M: " << n_c << std::endl;
          }
      }

      // --- Compute C = G M G^T on rank 0 ---
      if (rank == 0)
        {
          const char *env_threads = std::getenv("DENSE_THREADS");
          const int   mkl_threads = env_threads ? std::atoi(env_threads) : 52;
          omp_set_num_threads(mkl_threads);
#ifdef HAS_MKL
          mkl_set_num_threads(mkl_threads);
#endif
          std::cout << "    Using " << mkl_threads
                    << " threads (omp_get_max=" << omp_get_max_threads()
#ifdef HAS_MKL
                    << " mkl_get_max=" << mkl_get_max_threads()
#endif
                    << ") for dense ops" << std::endl;

          auto t0 = std::chrono::steady_clock::now();
          std::cout << "    Inverting A ..." << std::endl;
          {
            // Bypass deal.II's invert() which uses LWORK=N (unblocked,
            // extremely slow for large N).  Call dgetrf + dgetri directly
            // with optimal workspace.
            const int        nn   = static_cast<int>(n);
            double          *vals = &A_dense(0, 0);
            std::vector<int> ipiv(nn);
            int              info = 0;

            dgetrf_(&nn, &nn, vals, &nn, ipiv.data(), &info);
            Assert(info == 0,
                   dealii::ExcMessage("dgetrf failed, info=" +
                                      std::to_string(info)));

            // Query optimal workspace
            double work_query = 0;
            int    lwork      = -1;
            dgetri_(&nn, vals, &nn, ipiv.data(), &work_query, &lwork, &info);
            lwork = static_cast<int>(work_query);
            std::cout << "    dgetri optimal LWORK=" << lwork << " (N=" << nn
                      << ", ratio=" << lwork / nn << ")" << std::endl;

            std::vector<double> work(lwork);
            dgetri_(&nn, vals, &nn, ipiv.data(), work.data(), &lwork, &info);
            Assert(info == 0,
                   dealii::ExcMessage("dgetri failed, info=" +
                                      std::to_string(info)));
          }
          auto t1 = std::chrono::steady_clock::now();

          std::cout << "    Computing C = G M G^T ..." << std::endl;
          LAPACKFullMatrix<double> GM(n, n);
          A_dense.mmult(GM, M_dense); // GM = G * M
          LAPACKFullMatrix<double> C(n, n);
          GM.mTmult(C, A_dense); // C = GM * G^T = G M G^T
          auto t2 = std::chrono::steady_clock::now();

          C_by_level[l] = std::move(C);
          M_by_level[l] = std::move(M_dense);

          const double inv_s = std::chrono::duration<double>(t1 - t0).count();
          const double mul_s = std::chrono::duration<double>(t2 - t1).count();
          std::cout << "    Done. invert=" << inv_s << "s  multiply=" << mul_s
                    << "s  total=" << inv_s + mul_s << "s" << std::endl;

          omp_set_num_threads(1);
#ifdef HAS_MKL
          mkl_set_num_threads(1);
#endif
        }
    }

  // -----------------------------------------------------------------
  // Consecutive-pair self-convergence: for each pair (l, l+1),
  //   delta = C_{l+1} - P C_l P^T
  //   For a region R, extract DOF indices idx in R, then:
  //     M_sub = M_global[idx, idx],  DC_sub = delta[idx, idx]
  //     L_sub = chol(M_sub),  err = ||L_sub^T DC_sub L_sub||_F
  // -----------------------------------------------------------------
  struct PairResult
  {
    unsigned int fine_level;
    unsigned int n_fine;
    double       err_global;
    double       err_left;
    double       err_right;
    double       err_box05;
  };
  std::vector<PairResult> results;

  for (unsigned int l = min_level + 1; l <= max_level; ++l)
    {
      const unsigned int n_fine   = operators[l].get_dof_handler().n_dofs();
      const unsigned int n_coarse = operators[l - 1].get_dof_handler().n_dofs();
      const auto        &fine_owned = operators[l].get_locally_owned_dofs();
      const auto &coarse_owned      = operators[l - 1].get_locally_owned_dofs();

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
          std::cout << "    Computing delta ..." << std::endl;

          // C_proj = P * C_coarse * P^T
          LAPACKFullMatrix<double> PC(n_fine, n_coarse);
          P.mmult(PC, C_by_level[l - 1]); // PC = P * C_c
          LAPACKFullMatrix<double> PCP(n_fine, n_fine);
          PC.mTmult(PCP, P); // PCP = PC * P^T

          // delta = C_fine - PCP  (full size n_fine x n_fine)
          FullMatrix<double> delta(n_fine, n_fine);
          for (unsigned int i = 0; i < n_fine; ++i)
            for (unsigned int j = 0; j < n_fine; ++j)
              delta(i, j) = C_by_level[l](i, j) - PCP(i, j);

          // --- Sub-block Cholesky-weighted Frobenius norm ---
          // For a set of DOF indices idx, extract sub-blocks:
          //   M_sub = M_global[idx, idx],  DC_sub = delta[idx, idx]
          //   L_sub = chol(M_sub, 'lower')
          //   err   = || L_sub^T * DC_sub * L_sub ||_F
          const auto &M_fine = M_by_level[l];
          const auto &pts    = dof_coords_by_level[l];

          auto subblock_frob =
            [&](const std::vector<unsigned int> &idx) -> double {
            const unsigned int       m = idx.size();
            LAPACKFullMatrix<double> M_sub(m, m);
            LAPACKFullMatrix<double> DC_sub(m, m);
            for (unsigned int a = 0; a < m; ++a)
              for (unsigned int b = 0; b < m; ++b)
                {
                  M_sub(a, b)  = M_fine(idx[a], idx[b]);
                  DC_sub(a, b) = delta(idx[a], idx[b]);
                }
            // Cholesky: M_sub = L L^T
            M_sub.compute_cholesky_factorization();
            // Solve L X = DC_sub  →  X = L^{-1} DC_sub
            // Then W = X^T L  is not directly available.
            // Instead use: ||L^T DC L||_F^2 = tr(M DC M DC)
            // with the sub-block M and DC.
            // B_sub = M_sub * DC_sub via BLAS (M_sub is in factored state,
            //   so we rebuild it).
            // Actually simpler: rebuild M_sub, use mmult.
            LAPACKFullMatrix<double> M_sub2(m, m);
            for (unsigned int a = 0; a < m; ++a)
              for (unsigned int b = 0; b < m; ++b)
                M_sub2(a, b) = M_fine(idx[a], idx[b]);
            LAPACKFullMatrix<double> B(m, m);
            M_sub2.mmult(B, DC_sub);
            double trace = 0.0;
            for (unsigned int a = 0; a < m; ++a)
              for (unsigned int b = 0; b < m; ++b)
                trace += B(a, b) * B(b, a);
            return std::sqrt(std::max(trace, 0.0));
          };

          // Build index sets for each region
          std::vector<unsigned int> idx_all, idx_left, idx_right, idx_box;
          for (unsigned int i = 0; i < n_fine; ++i)
            {
              // Skip boundary / constrained DOFs (M diagonal ~ 0)
              if (M_fine(i, i) < 1e-15 || constrained_by_level[l][i])
                continue;
              idx_all.push_back(i);
              if (pts[i][0] <= 0.0)
                idx_left.push_back(i);
              if (pts[i][0] > 0.0)
                idx_right.push_back(i);
              bool in_box = true;
              for (unsigned int d = 0; d < dim; ++d)
                if (std::abs(pts[i][d]) > 0.5)
                  in_box = false;
              if (in_box)
                idx_box.push_back(i);
            }

          std::cout << "    n_all=" << idx_all.size()
                    << " n_left=" << idx_left.size()
                    << " n_right=" << idx_right.size()
                    << " n_box=" << idx_box.size() << std::endl;

          PairResult pr;
          pr.fine_level = l;
          pr.n_fine     = n_fine;
          pr.err_global = subblock_frob(idx_all);
          pr.err_left   = subblock_frob(idx_left);
          pr.err_right  = subblock_frob(idx_right);
          pr.err_box05  = subblock_frob(idx_box);
          results.push_back(pr);

          std::cout << "  CovSelfConv pair (" << l - 1 << "," << l
                    << "): ndofs=" << n_fine << " err_global=" << pr.err_global
                    << " err_left=" << pr.err_left
                    << " err_right=" << pr.err_right
                    << " err_box05=" << pr.err_box05 << std::endl;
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
      ofs << "# pair_fine ndofs err_global err_left err_right err_box05\n";
      for (const auto &pr : results)
        ofs << pr.fine_level << " " << pr.n_fine << " " << pr.err_global << " "
            << pr.err_left << " " << pr.err_right << " " << pr.err_box05
            << "\n";

      // Consecutive-pair rates
      if (results.size() > 1)
        {
          ofs << "# Rates (dof-aware: alpha = log(e_c/e_f) / ((1/d)*log(N_f/N_c)))\n";
          ofs << "# pair_fine rate_global rate_left rate_right rate_box05\n";
          auto dof_rate_cov = [&](double e_c, double e_f, unsigned int N_c,
                                  unsigned int N_f) {
            return std::log(e_c / e_f) /
                   ((1.0 / dim) *
                    std::log(static_cast<double>(N_f) /
                             static_cast<double>(N_c)));
          };
          for (size_t i = 1; i < results.size(); ++i)
            {
              double rg = dof_rate_cov(results[i - 1].err_global,
                                       results[i].err_global,
                                       results[i - 1].n_fine,
                                       results[i].n_fine);
              double rl = dof_rate_cov(results[i - 1].err_left,
                                       results[i].err_left,
                                       results[i - 1].n_fine,
                                       results[i].n_fine);
              double rr = dof_rate_cov(results[i - 1].err_right,
                                       results[i].err_right,
                                       results[i - 1].n_fine,
                                       results[i].n_fine);
              double rb = dof_rate_cov(results[i - 1].err_box05,
                                       results[i].err_box05,
                                       results[i - 1].n_fine,
                                       results[i].n_fine);
              ofs << results[i].fine_level << " " << rg << " " << rl << " "
                  << rr << " " << rb << "\n";

              std::cout << "  CovRate pair=(" << results[i].fine_level - 1
                        << "," << results[i].fine_level << "): global=" << rg
                        << " left=" << rl << " right=" << rr << " box05=" << rb
                        << std::endl;
            }
        }

      ofs.close();
    }

  if (rank == 0)
    std::cout << "CovarianceSelfConvergence done." << std::endl;
}

// ===========================================================================
// Test 4: Monte Carlo covariance self-convergence on graded meshes.
//   Uses Hutchinson trace estimation:  e_I^2 = (1/N) sum_k ||Pi_I M_f Delta z_k||^2
//   where Delta = C_f - P C_c P^T,  C = A^{-1} M A^{-1},
//   and Pi_I is the indicator for DOF subset I.
//
//   Each sample requires 4 CG solves (2 fine + 2 coarse) — no dense matrices.
//
//   Environment variables:
//     MIN_LEVEL  - coarsest level
//     MAX_LEVEL  - finest level
//     DAT_FILE   - output file (default "square_graded_cov_conv.dat")
//     PRM_FILE   - parameter file (default: mpi_spde_square_graded_test.prm)
//     N_SAMPLES  - number of Hutchinson samples (default 100)
// ===========================================================================
TEST(MPISquareTest, GradedCovarianceSelfConvergence)
{
  const unsigned int dim = 2;

  omp_set_num_threads(1);
#ifdef HAS_MKL
  mkl_set_num_threads(1);
#endif

  const char  *env_min      = std::getenv("MIN_LEVEL");
  const char  *env_max      = std::getenv("MAX_LEVEL");
  const char  *env_dat_file = std::getenv("DAT_FILE");
  const char  *env_prm_file = std::getenv("PRM_FILE");
  const char  *env_nsamples = std::getenv("N_SAMPLES");
  const char  *env_ckpt     = std::getenv("CKPT_FILE");
  unsigned int min_level    = env_min ? std::atoi(env_min) : 1;
  unsigned int max_level    = env_max ? std::atoi(env_max) : 3;
  const int    N            = env_nsamples ? std::atoi(env_nsamples) : 100;

  const std::string prm_file =
    env_prm_file ? env_prm_file :
    RESOURCE_DIR "/tests/mpi_spde_square_graded_test.prm";

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(prm_file,
                  RESOURCE_DIR "/tests/used_graded_cov_conv.prm");

  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, max_level, prm);

  const auto        &mpi_comm = operators[max_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "GradedCovarianceSelfConvergence (MC): levels=" << min_level
              << ".." << max_level << " N=" << N
              << " prm=" << prm_file << std::endl;

  // --- Assemble all levels (finest first for multigrid) ---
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

  MGSimplexNestedTransfer<dim> transfers; // library transfer (explicit interpolation on non-nested levels)
  transfers.build(operators);

  // --- Gather DOF coordinates per level (for subregion masks) ---
  std::map<unsigned int, std::vector<Point<dim>>> dof_coords_by_level;
  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      auto       &prob  = operators[l];
      const auto &dh    = prob.get_dof_handler();
      const auto &owned = prob.get_locally_owned_dofs();
      const auto  n     = dh.n_dofs();

      auto local_map =
        DoFTools::map_dofs_to_support_points(prob.get_fe_mapping(), dh);
      std::vector<double> local_flat(n * dim, 0.0);
      for (const auto &[dof_idx, pt] : local_map)
        if (owned.is_element(dof_idx))
          for (unsigned int d = 0; d < dim; ++d)
            local_flat[dof_idx * dim + d] = pt[d];

      std::vector<double> global_flat(n * dim, 0.0);
      MPI_Reduce(local_flat.data(), global_flat.data(), n * dim, MPI_DOUBLE,
                 MPI_SUM, 0, mpi_comm);

      if (rank == 0)
        {
          std::vector<Point<dim>> pts(n);
          for (unsigned int i = 0; i < n; ++i)
            for (unsigned int d = 0; d < dim; ++d)
              pts[i][d] = global_flat[i * dim + d];
          dof_coords_by_level[l] = std::move(pts);
        }
    }

  // --- Assemble interior mass matrices per level ---
  std::map<unsigned int, TrilinosWrappers::SparseMatrix> M_by_level;
  for (unsigned int l = min_level; l <= max_level; ++l)
    assemble_interior_mass_matrix(operators[l], M_by_level[l], "", 0.0);

  // --- Random vector generator (from spde_utilities) ---
  dealii::spde::DistributedRandomVectorGenerator<dim> rng(mpi_comm, 0.0, 1.0);
  rng.reseed(42);

  struct PairResult
  {
    unsigned int fine_level;
    unsigned int n_fine;
    double       err_global;
    double       err_left;
    double       err_right;
    double       err_box05;
  };
  std::vector<PairResult> results;

  const bool is_disk_regions =
    (prm->triangulation_parameters.domain_type == "graded_disk" ||
     prm->triangulation_parameters.domain_type == "disk");
  const double      interface_radius = 0.5;
  const std::string region_a_label =
    is_disk_regions ? "small_circle" : "left";
  const std::string region_b_label =
    is_disk_regions ? "big_circle" : "right";

  // --- Checkpoint state (crash-resilient MC accumulation) -------------------
  // The distributed H-matrix vmult can segfault intermittently (uncatchable by
  // try/catch), so persist per-fine-level running sums after every sample; a
  // relaunch then resumes instead of restarting from scratch.
  const std::string ckpt_path = env_ckpt ? std::string(env_ckpt) : "";
  std::map<unsigned int, int>                   ckpt_k_done; // slots attempted
  std::map<unsigned int, int>                   ckpt_n_ok;   // successes
  std::map<unsigned int, std::array<double, 4>> ckpt_sums;   // g,l,r,box sums
  if (!ckpt_path.empty())
    {
      std::ifstream cf(ckpt_path);
      if (cf)
        {
          unsigned int lv;
          int          kd, nok;
          double       sg, sl, sr, sb;
          while (cf >> lv >> kd >> nok >> sg >> sl >> sr >> sb)
            {
              ckpt_k_done[lv] = kd;
              ckpt_n_ok[lv]   = nok;
              ckpt_sums[lv]   = {sg, sl, sr, sb};
            }
          if (rank == 0)
            std::cout << "  [ckpt] resumed " << ckpt_k_done.size()
                      << " level(s) from " << ckpt_path << std::endl;
        }
    }
  // Atomically rewrite the whole checkpoint (rank 0 only).
  auto write_ckpt = [&]() {
    if (rank != 0 || ckpt_path.empty())
      return;
    const std::string tmp = ckpt_path + ".tmp";
    std::ofstream     of(tmp, std::ios::trunc);
    of << std::setprecision(17);
    for (const auto &kv : ckpt_k_done)
      {
        const unsigned int lv = kv.first;
        const auto        &s  = ckpt_sums[lv];
        of << lv << " " << ckpt_k_done[lv] << " " << ckpt_n_ok[lv] << " "
           << s[0] << " " << s[1] << " " << s[2] << " " << s[3] << "\n";
      }
    of.close();
    std::rename(tmp.c_str(), ckpt_path.c_str());
  };

  for (unsigned int l = min_level + 1; l <= max_level; ++l)
    {
      auto       &fine_op    = operators[l];
      auto       &coarse_op  = operators[l - 1];
      const auto &fine_owned   = fine_op.get_locally_owned_dofs();
      const auto &coarse_owned = coarse_op.get_locally_owned_dofs();
      const auto  n_fine   = fine_op.get_dof_handler().n_dofs();
      const auto &M_fine   = M_by_level[l];
      const auto &M_coarse = M_by_level[l - 1];


      IndexSet all_fine(n_fine);
      all_fine.add_range(0, n_fine);
      TrilinosWrappers::MPI::Vector y_gathered(all_fine, mpi_comm);

      double e2_global = 0, e2_left = 0, e2_right = 0, e2_box = 0;
      int    k_start = 0;
      if (ckpt_k_done.count(l))
        {
          k_start   = ckpt_k_done[l];
          e2_global = ckpt_sums[l][0];
          e2_left   = ckpt_sums[l][1];
          e2_right  = ckpt_sums[l][2];
          e2_box    = ckpt_sums[l][3];
        }

      // --- Fine-grid solve: CG (works with smooth RHS from generator) ---
      auto solve_fine = [&](MPIVariableOrder<dim>                &op,
                            TrilinosWrappers::MPI::Vector        &x,
                            const TrilinosWrappers::MPI::Vector  &b) {
        op.get_rhs() = b;
        op.solve();       // CG from PRM, converges for smooth RHS
        x = op.get_solution();
      };
      // --- Coarse-grid solve: CG ---
      auto solve_coarse = [&](MPIVariableOrder<dim>                &op,
                              TrilinosWrappers::MPI::Vector        &x,
                              const TrilinosWrappers::MPI::Vector  &b) {
        op.get_rhs() = b;
        op.solve();
        x = op.get_solution();
      };

      if (rank == 0)
        std::cout << "  Pair (" << l - 1 << "," << l
                  << "): n_fine=" << n_fine
                  << " running " << N << " MC samples ..." << std::endl;

      const auto t_start = std::chrono::steady_clock::now();

      // Number of successfully completed MC samples (failed CG solves on a
      // given random vector are retried with a fresh draw, then skipped).
      int                n_ok          = ckpt_n_ok.count(l) ? ckpt_n_ok[l] : 0;
      int                n_failed      = 0;
      // Outlier rejection: a rare random RHS makes the indefinite coarse
      // H-matrix operator return a finite-but-garbage solution (MINRES meets
      // abstol on the residual yet the solution error is enormous). Such a
      // sample's |y|^2 is orders of magnitude above the running mean. Treat it
      // as a failed solve (retry with a fresh draw) rather than letting it
      // corrupt the Monte-Carlo estimate.
      const double       outlier_factor = 50.0;
      const int          outlier_min_n  = 3;
      const int          max_attempts  = 4;

      for (int k = k_start; k < N; ++k)
        {
          bool sample_ok = false;

          for (int attempt = 0; attempt < max_attempts && !sample_ok;
               ++attempt)
            {
              // Deterministic per-(level,sample,attempt) seed: independent
              // across samples and reproducible across resumes.
              rng.reseed(7919u * l + 131u * static_cast<unsigned>(k) +
                         977u * static_cast<unsigned>(attempt) + 1u);
              try
                {
                  // --- Random vector z (from spde_utilities generator) ---
                  TrilinosWrappers::MPI::Vector z(fine_owned, mpi_comm);
                  rng.get_distributed_random_rhs(
                    fine_op.get_dof_handler(),
                    fine_op.get_constraints(),
                    z);

                  // --- u_f = C_f z = A_f^{-1} M_f A_f^{-1} z  (2 solves) ---
                  TrilinosWrappers::MPI::Vector w(fine_owned, mpi_comm);
                  solve_fine(fine_op, w, z);

                  TrilinosWrappers::MPI::Vector v(fine_owned, mpi_comm);
                  M_fine.vmult(v, w);

                  TrilinosWrappers::MPI::Vector u_f(fine_owned, mpi_comm);
                  solve_fine(fine_op, u_f, v);

                  // --- u_c = C_c (P^T z)  (restrict + 2 coarse solves) ---
                  TrilinosWrappers::MPI::Vector z_c(coarse_owned, mpi_comm);
                  z_c = 0;
                  transfers.restrict_and_add(l, z_c, z);

                  // Quick sanity check on restricted vector.
                  // NOTE: l2_norm() is a COLLECTIVE MPI operation and must be
                  // called on all ranks; only the printing is guarded by rank.
                  const double z_c_norm = z_c.l2_norm();
                  if (k == 0 && attempt == 0 && rank == 0)
                    std::cout << "    coarse: ||z_c||=" << z_c_norm
                              << std::endl;

                  TrilinosWrappers::MPI::Vector w_c(coarse_owned, mpi_comm);
                  solve_coarse(coarse_op, w_c, z_c);

                  TrilinosWrappers::MPI::Vector v_c(coarse_owned, mpi_comm);
                  M_coarse.vmult(v_c, w_c);

                  TrilinosWrappers::MPI::Vector u_c(coarse_owned, mpi_comm);
                  solve_coarse(coarse_op, u_c, v_c);

                  // --- y = M_f u_f - M_f (P u_c) ---
                  TrilinosWrappers::MPI::Vector P_u_c(fine_owned, mpi_comm);
                  P_u_c = 0;
                  transfers.prolongate(l, P_u_c, u_c);

                  TrilinosWrappers::MPI::Vector M_u_f(fine_owned, mpi_comm);
                  M_fine.vmult(M_u_f, u_f);

                  TrilinosWrappers::MPI::Vector M_P_u_c(fine_owned, mpi_comm);
                  M_fine.vmult(M_P_u_c, P_u_c);

                  M_u_f -= M_P_u_c; // now M_u_f = y

                  // Guard against any non-finite result before accumulating.
                  const double s = M_u_f.norm_sqr();
                  if (!std::isfinite(s))
                    throw std::runtime_error("non-finite sample norm");

                  // Reject finite-but-garbage solves (rare indefinite coarse
                  // breakdown): |y|^2 hugely above the running mean.
                  if (n_ok >= outlier_min_n)
                    {
                      const double mean_s = e2_global / n_ok;
                      if (s > outlier_factor * mean_s)
                        throw std::runtime_error("outlier sample (garbage solve)");
                    }

                  // --- Global norm ---
                  e2_global += s;

                  // --- Subregion norms (gather y to rank 0 for masking) ---
                  y_gathered = M_u_f;

                  if (rank == 0)
                    {
                      const auto &pts = dof_coords_by_level[l];
                      for (unsigned int i = 0; i < n_fine; ++i)
                        {
                          const double yi2 = y_gathered[i] * y_gathered[i];
                          if (is_disk_regions)
                            {
                              const double r = std::sqrt(
                                pts[i][0] * pts[i][0] +
                                pts[i][1] * pts[i][1]);
                              if (r <= interface_radius)
                                e2_left += yi2; // small circle
                              else
                                e2_right += yi2; // big circle + exterior
                            }
                          else
                            {
                              if (pts[i][0] <= 0.0)
                                e2_left += yi2;
                              if (pts[i][0] > 0.0)
                                e2_right += yi2;
                            }

                          if (std::abs(pts[i][0]) <= 0.5 &&
                              std::abs(pts[i][1]) <= 0.5)
                            e2_box += yi2;
                        }
                    }

                  sample_ok = true;
                  ++n_ok;

                  // Persist progress so an intermittent segfault on a later
                  // sample does not discard the work done so far.
                  ckpt_k_done[l] = k + 1;
                  ckpt_n_ok[l]   = n_ok;
                  ckpt_sums[l]   = {e2_global, e2_left, e2_right, e2_box};
                  write_ckpt();
                }
              catch (const std::exception &exc)
                {
                  // A CG solve broke down (the H-matrix approximation of A is
                  // not exactly SPD, so a rare random RHS triggers divergence).
                  // Retry with a fresh random draw; skip if it keeps failing.
                  if (rank == 0)
                    std::cout << "    [warn] sample " << k << " attempt "
                              << attempt << " failed (" << exc.what()
                              << "); retrying" << std::endl;
                }
            } // attempt loop

          if (!sample_ok)
            {
              ++n_failed;
              // Advance past the skipped slot so a resume does not redo it.
              ckpt_k_done[l] = k + 1;
              ckpt_n_ok[l]   = n_ok;
              ckpt_sums[l]   = {e2_global, e2_left, e2_right, e2_box};
              write_ckpt();
              if (rank == 0)
                std::cout << "    [warn] sample " << k
                          << " skipped after " << max_attempts
                          << " attempts" << std::endl;
            }
        } // sample loop

      const auto t_end = std::chrono::steady_clock::now();
      const double elapsed =
        std::chrono::duration<double>(t_end - t_start).count();

      const int n_used = std::max(n_ok, 1);
      if (rank == 0 && n_failed > 0)
        std::cout << "  Pair (" << l - 1 << "," << l << "): used " << n_ok
                  << "/" << N << " samples (" << n_failed << " skipped)"
                  << std::endl;

      e2_global /= n_used;
      e2_left   /= n_used;
      e2_right  /= n_used;
      e2_box    /= n_used;

      PairResult pr;
      pr.fine_level = l;
      pr.n_fine     = n_fine;
      pr.err_global = std::sqrt(e2_global);
      pr.err_left   = std::sqrt(e2_left);
      pr.err_right  = std::sqrt(e2_right);
      pr.err_box05  = std::sqrt(e2_box);
      results.push_back(pr);

      if (rank == 0)
        std::cout << "  GradedCovSelfConv pair (" << l - 1 << "," << l
                  << "): ndofs=" << n_fine
                  << " err_global=" << pr.err_global
                  << " err_" << region_a_label << "=" << pr.err_left
                  << " err_" << region_b_label << "=" << pr.err_right
                  << " err_box05=" << pr.err_box05
                  << " wall=" << elapsed << "s"
                  << " (" << elapsed / N << "s/sample)" << std::endl;
    } // level-pair loop

  // --- Output ---
  if (rank == 0)
    {
      std::string dat_path =
        env_dat_file ? std::string(env_dat_file) : "square_graded_cov_conv.dat";
      std::ofstream ofs(dat_path, std::ios::app);

      ofs << "# Monte Carlo covariance self-convergence (N=" << N << ")\n";
        ofs << "# pair_fine ndofs err_global err_" << region_a_label
          << " err_" << region_b_label << " err_box05\n";
      for (const auto &pr : results)
        ofs << pr.fine_level << " " << pr.n_fine << " "
            << pr.err_global << " " << pr.err_left << " "
            << pr.err_right << " " << pr.err_box05 << "\n";

      if (results.size() > 1)
        {
          ofs << "# Rates (dof-aware: alpha = log(e_c/e_f) / log((N_f/N_c)^(1/d)))\n";
          ofs << "# pair_fine rate_global rate_" << region_a_label
              << " rate_" << region_b_label << " rate_box05\n";
          auto dof_rate = [&](double e_c, double e_f, unsigned int N_c,
                              unsigned int N_f) {
            // error ~ h^alpha,  h ~ N^{-1/dim}
            return std::log(e_c / e_f) /
                   ((1.0 / dim) *
                    std::log(static_cast<double>(N_f) /
                             static_cast<double>(N_c)));
          };
          for (size_t i = 1; i < results.size(); ++i)
            {
              double rg = dof_rate(results[i - 1].err_global,
                                   results[i].err_global,
                                   results[i - 1].n_fine, results[i].n_fine);
              double rl = dof_rate(results[i - 1].err_left,
                                   results[i].err_left,
                                   results[i - 1].n_fine, results[i].n_fine);
              double rr = dof_rate(results[i - 1].err_right,
                                   results[i].err_right,
                                   results[i - 1].n_fine, results[i].n_fine);
              double rb = dof_rate(results[i - 1].err_box05,
                                   results[i].err_box05,
                                   results[i - 1].n_fine, results[i].n_fine);
              ofs << results[i].fine_level << " " << rg << " " << rl << " "
                  << rr << " " << rb << "\n";

              std::cout << "  GradedCovRate pair=("
                        << results[i].fine_level - 1 << ","
                        << results[i].fine_level << "): global=" << rg
                    << " " << region_a_label << "=" << rl
                    << " " << region_b_label << "=" << rr
                        << " box05=" << rb << std::endl;
            }
        }

      ofs.close();
    }

  if (rank == 0)
    std::cout << "GradedCovarianceSelfConvergence done." << std::endl;
}

// ===========================================================================
// Test 5: GradedRectangleMeshVerification
//   Verify structured graded rectangle mesh (quad -> simplex conversion).
//   Uses the analytically-generated MSH2 file with tensor-product grading.
//
//   Environment variables:
//     LEVEL     - refinement level (default 1)
// ===========================================================================
TEST(MPISquareTest, GradedRectangleMeshVerification)
{
  const unsigned int dim = 2;

  const char  *env_level = std::getenv("LEVEL");
  unsigned int level     = env_level ? std::atoi(env_level) : 1;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR "/tests/mpi_spde_rectangle_graded_test.prm",
                  RESOURCE_DIR
                  "/tests/used_mpi_spde_rectangle_graded_gen.prm");
  prm->triangulation_parameters.n_global_refinements = level;

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_comm = problem.get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "GradedRectangleMeshVerification: level=" << level
              << std::endl;

  problem.make_grid();

  const auto &tria = problem.get_triangulation();
  const double D   = prm->triangulation_parameters.domain_size;

  struct ElemData
  {
    double h_T, dist, cx, cy;
  };
  std::vector<ElemData> local_data;

  for (const auto &cell : tria.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        const Point<dim> c = cell->center();
        double           h_T = 0.0;
        for (unsigned int i = 0; i < cell->n_vertices(); ++i)
          for (unsigned int j = i + 1; j < cell->n_vertices(); ++j)
            h_T = std::max(
              h_T, cell->vertex(i).distance(cell->vertex(j)));
        double dist =
          std::min({D + c[0], D - c[0], D + c[1], D - c[1]});
        dist = std::max(dist, 0.0);
        local_data.push_back({h_T, dist, c[0], c[1]});
      }

  const unsigned int       n_local = local_data.size();
  std::vector<unsigned int> all_sizes;
  if (rank == 0)
    all_sizes.resize(Utilities::MPI::n_mpi_processes(mpi_comm));
  MPI_Gather(&n_local, 1, MPI_UNSIGNED, all_sizes.data(), 1,
             MPI_UNSIGNED, 0, mpi_comm);

  std::vector<int> recvcounts, displs;
  int              total = 0;
  if (rank == 0)
    {
      recvcounts.resize(all_sizes.size());
      displs.resize(all_sizes.size());
      for (std::size_t i = 0; i < all_sizes.size(); ++i)
        {
          recvcounts[i] =
            all_sizes[i] * sizeof(ElemData) / sizeof(double);
          displs[i] = total;
          total += recvcounts[i];
        }
    }

  std::vector<double> sendbuf(n_local * 4), recvbuf;
  for (unsigned int i = 0; i < n_local; ++i)
    {
      sendbuf[i * 4 + 0] = local_data[i].h_T;
      sendbuf[i * 4 + 1] = local_data[i].dist;
      sendbuf[i * 4 + 2] = local_data[i].cx;
      sendbuf[i * 4 + 3] = local_data[i].cy;
    }
  if (rank == 0)
    recvbuf.resize(total * sizeof(double) / sizeof(ElemData) * 4);
  MPI_Gatherv(sendbuf.data(), n_local * 4, MPI_DOUBLE, recvbuf.data(),
              recvcounts.data(), displs.data(), MPI_DOUBLE, 0, mpi_comm);

  if (rank == 0)
    {
      const int            n = total * 4 / (int)sizeof(ElemData);
      std::vector<ElemData> all_data;
      for (int i = 0; i < n; ++i)
        all_data.push_back({recvbuf[i * 4 + 0], recvbuf[i * 4 + 1],
                            recvbuf[i * 4 + 2], recvbuf[i * 4 + 3]});

      double min_h = 1e10, max_h = 0.0;
      double min_h_int = 1e10, max_h_int = 0.0;
      double min_h_ext = 1e10, max_h_ext = 0.0;
      for (const auto &d : all_data)
        {
          min_h = std::min(min_h, d.h_T);
          max_h = std::max(max_h, d.h_T);
          const bool interior =
            (std::abs(d.cx) <= D && std::abs(d.cy) <= D);
          if (interior)
            {
              min_h_int = std::min(min_h_int, d.h_T);
              max_h_int = std::max(max_h_int, d.h_T);
            }
          else
            {
              min_h_ext = std::min(min_h_ext, d.h_T);
              max_h_ext = std::max(max_h_ext, d.h_T);
            }
        }

      std::cout << "  n_elements       = " << all_data.size() << "\n";
      std::cout << "  h_min            = " << min_h << "\n";
      std::cout << "  h_max            = " << max_h << "\n";
      std::cout << "  grading_ratio    = " << max_h / min_h << "\n";
      std::cout << "  h_int_range      = [" << min_h_int << ", "
                << max_h_int << "]\n";
      std::cout << "  h_ext_range      = [" << min_h_ext << ", "
                << max_h_ext << "]\n";
      std::cout << "  int_grading_ratio = "
                << max_h_int / min_h_int << "\n";

      EXPECT_GT(all_data.size(), 100u);
      EXPECT_GT(max_h / min_h, 1.5);
      EXPECT_GT(max_h_int / min_h_int, 1.5);
    }

  if (rank == 0)
    std::cout << "GradedRectangleMeshVerification done." << std::endl;
}

// ===========================================================================
// Test: CGSolverDiagnostic
//   Minimal test: assemble A at level 0, generate one Rademacher vector z,
//   run CG manually with per-iteration diagnostics to understand solver
//   behavior on non-smooth RHS.
// ===========================================================================
TEST(MPISquareTest, CGSolverDiagnostic)
{
  const unsigned int dim = 2;

  const char *env_prm_file = std::getenv("PRM_FILE");
  const std::string prm_file =
    env_prm_file ? env_prm_file :
    RESOURCE_DIR "/tests/mpi_spde_square_test.prm";

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(prm_file,
                  RESOURCE_DIR "/tests/used_cg_diag.prm");
  prm->triangulation_parameters.n_global_refinements = 0;

  MPIVariableOrder<dim> problem(prm);

  const auto        &mpi_comm = problem.get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);

  if (rank == 0)
    std::cout << "\n=== CG Solver Diagnostic ===" << std::endl;

  problem.make_grid();
  problem.setup_system();
  problem.assemble_system();

  const unsigned int     n     = problem.get_dof_handler().n_dofs();
  const dealii::IndexSet owned = problem.get_locally_owned_dofs();
  if (rank == 0)
    std::cout << "ndofs = " << n << " locally_owned = " << owned.n_elements()
              << std::endl;

  // --- Generate one Rademacher vector z ---
  TrilinosWrappers::MPI::Vector z(owned, mpi_comm);
  for (auto it = owned.begin(); it != owned.end(); ++it)
    z[*it] = (std::rand() % 2) ? 1.0 : -1.0;
  z.compress(VectorOperation::insert);

  double z_norm = z.l2_norm();
  if (rank == 0)
    std::cout << "||z|| = " << z_norm << std::endl;

  // --- Test 1: Check if vmult produces valid values ---
  {
    TrilinosWrappers::MPI::Vector Az(owned, mpi_comm);
    problem.vmult(Az, z);
    double Az_norm = Az.l2_norm();
    if (rank == 0)
      std::cout << "||A*z|| = " << Az_norm << " (nan=" << std::isnan(Az_norm)
                << ")" << std::endl;

    // Check inner product for symmetry test
    TrilinosWrappers::MPI::Vector x(owned, mpi_comm);
    for (auto it = owned.begin(); it != owned.end(); ++it)
      x[*it] = (std::rand() % 2) ? 1.0 : -1.0;
    x.compress(VectorOperation::insert);

    TrilinosWrappers::MPI::Vector y(owned, mpi_comm);
    for (auto it = owned.begin(); it != owned.end(); ++it)
      y[*it] = (std::rand() % 2) ? 1.0 : -1.0;
    y.compress(VectorOperation::insert);

    TrilinosWrappers::MPI::Vector Ax(owned, mpi_comm);
    problem.vmult(Ax, x);
    TrilinosWrappers::MPI::Vector Ay(owned, mpi_comm);
    problem.vmult(Ay, y);

    double xAy = Ax * y;
    double yAx = Ay * x;
    if (rank == 0)
      std::cout << "Symmetry test: x^T A y = " << xAy
                << ", y^T A x = " << yAx
                << ", diff = " << std::abs(xAy - yAx) << std::endl;
  }

  // --- Test 2: Run CG manually with residual logging ---
  {
    const double         abstol = prm->solver_parameters.abstol;
    const unsigned int   maxiter = 10000;
    SolverControl        ctrl(maxiter, abstol);
    SolverCG<TrilinosWrappers::MPI::Vector> cg(ctrl);

    // Log first 20 iterations
    cg.connect([&](const unsigned int iter,
                   const double       check,
                   const TrilinosWrappers::MPI::Vector &) {
      if (rank == 0 && (iter < 20 || iter % 500 == 0))
        std::cout << "  CG iter " << iter << ": residual = " << check
                  << " (nan=" << std::isnan(check) << ")" << std::endl;
      return SolverControl::success;
    });

    TrilinosWrappers::MPI::Vector solution(owned, mpi_comm);
    solution = 0;
    try
      {
        cg.solve(problem, solution, z, PreconditionIdentity());
        if (rank == 0)
          std::cout << "CG converged in " << ctrl.last_step()
                    << " iterations" << std::endl;
      }
    catch (std::exception &e)
      {
        if (rank == 0)
          std::cout << "CG failed: " << e.what() << std::endl;
      }
  }

  // --- Test 3: Try GMRES ---
  {
    const double         abstol = prm->solver_parameters.abstol;
    const unsigned int   maxiter = 10000;
    SolverControl        ctrl(maxiter, abstol);
    SolverGMRES<TrilinosWrappers::MPI::Vector> gmres(ctrl);

    gmres.connect([&](const unsigned int iter,
                      const double       check,
                      const TrilinosWrappers::MPI::Vector &) {
      if (rank == 0 && (iter < 20 || iter % 500 == 0))
        std::cout << "  GMRES iter " << iter << ": residual = " << check
                  << " (nan=" << std::isnan(check) << ")" << std::endl;
      return SolverControl::success;
    });

    TrilinosWrappers::MPI::Vector solution(owned, mpi_comm);
    solution = 0;
    try
      {
        gmres.solve(problem, solution, z, PreconditionIdentity());
        if (rank == 0)
          std::cout << "GMRES converged in " << ctrl.last_step()
                    << " iterations" << std::endl;
      }
    catch (std::exception &e)
      {
        if (rank == 0)
          std::cout << "GMRES failed: " << e.what() << std::endl;
      }
  }

  if (rank == 0)
    std::cout << "CGSolverDiagnostic done." << std::endl;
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
      if (fine_dh.get_triangulation().n_global_levels() < 2)
        {
          if (rank == 0) std::cout << "  levels " << l << "->" << l + 1 << ": fine mesh is not a refinement (regenerated); parent check skipped" << std::endl;
          continue;
        }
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
  MGSimplexNonNestedTransfer<dim> nn_transfers;
  nn_transfers.build(operators);
  if (rank == 0) std::cout << "  nested and non-nested transfers built" << std::endl;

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
      // smooth non-polynomial function: nodal interpolation error should be O(h^2)
      ScalarFunctionFromFunctionObject<dim> smooth(
        [](const Point<dim> &p) { return std::sin(2.0 * p[0]) * std::cos(3.0 * p[1]); });
      TrilinosWrappers::MPI::Vector src2(operators[l - 1].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector ref2(operators[l].get_locally_owned_dofs(), mpi_comm);
      TrilinosWrappers::MPI::Vector dst2(operators[l].get_locally_owned_dofs(), mpi_comm);
      VectorTools::interpolate(operators[l - 1].get_fe_mapping(), operators[l - 1].get_dof_handler(), smooth, src2);
      VectorTools::interpolate(operators[l].get_fe_mapping(), operators[l].get_dof_handler(), smooth, ref2);
      transfers.prolongate(l, dst2, src2);
      double err = 0.0, err_s = 0.0; unsigned int n_rows = 0, n_free = 0, n_free_incomplete = 0, n_print = 0;
      for (const auto i : operators[l].get_locally_owned_dofs())
        {
          const bool free = !fc.is_constrained(i);
          if (free)
            {
              ++n_free;
              if (std::abs(mask[i] - 1.0) > 1e-8)
                {
                  ++n_free_incomplete;
                  if (n_print++ < 3)
                    std::cout << "    [rank " << rank << "] free dof " << i << " at " << sp[i] << " has P*1 = " << mask[i] << std::endl;
                }
            }
          if (std::abs(mask[i]) > 0.5)
            {
              ++n_rows;
              if (free && std::abs(mask[i] - 1.0) < 1e-8)
                {
                  err   = std::max(err, std::abs(dst[i] - ref[i]));
                  err_s = std::max(err_s, std::abs(dst2[i] - ref2[i]));
                }
            }
        }
      // direct point evaluation of the coarse function at the fine free DoF support points
      {
        LinearAlgebra::distributed::Vector<double> v_c(operators[l - 1].get_locally_owned_dofs(),
                                                       operators[l - 1].get_locally_relevant_dofs(), mpi_comm);
        {
          LinearAlgebra::ReadWriteVector<double> rw(operators[l - 1].get_locally_owned_dofs());
          rw.import_elements(src2, VectorOperation::insert);
          v_c.import_elements(rw, VectorOperation::insert);
          v_c.update_ghost_values();
        }
        std::vector<Point<dim>> pts; std::vector<types::global_dof_index> ids;
        for (const auto i : operators[l].get_locally_owned_dofs())
          if (!fc.is_constrained(i) && sp.count(i)) { pts.push_back(sp[i]); ids.push_back(i); }
        Utilities::MPI::RemotePointEvaluation<dim> rpe;
        const auto mapping_c = operators[l - 1].get_fe_mapping();
        const auto vals = VectorTools::point_values<1>(mapping_c, operators[l - 1].get_dof_handler(), v_c, pts, rpe);
        double e_dir = 0.0, e_tvd = 0.0; unsigned int n_cmp = 0, n_bad = 0;
        for (unsigned int k = 0; k < pts.size(); ++k)
          {
            e_dir = std::max(e_dir, std::abs(vals[k] - ref2[ids[k]]));
            if (std::abs(mask[ids[k]] - 1.0) < 1e-8)
              {
                ++n_cmp;
                const double d = std::abs(dst2[ids[k]] - vals[k]);
                e_tvd = std::max(e_tvd, d);
                if (d > 1e-6 && n_bad++ < 3)
                  std::cout << "    [rank " << rank << "] dof " << ids[k] << " at " << pts[k] << ": transfer " << dst2[ids[k]]
                            << " direct " << vals[k] << " exact " << ref2[ids[k]] << std::endl;
              }
          }
        e_dir = Utilities::MPI::max(e_dir, mpi_comm); e_tvd = Utilities::MPI::max(e_tvd, mpi_comm);
        n_cmp = Utilities::MPI::sum(n_cmp, mpi_comm); n_bad = Utilities::MPI::sum(n_bad, mpi_comm);
        if (rank == 0)
          std::cout << "  level " << l << ": direct point evaluation max |f_c(x)-f(x)| over free fine DoFs = " << std::scientific << e_dir
                    << "; transfer vs direct on " << n_cmp << " complete rows: max diff " << e_tvd << std::defaultfloat
                    << " (" << n_bad << " rows differ)" << std::endl;
      }
      err_s = Utilities::MPI::max(err_s, mpi_comm);
      n_free = Utilities::MPI::sum(n_free, mpi_comm);
      n_free_incomplete = Utilities::MPI::sum(n_free_incomplete, mpi_comm);
      if (rank == 0)
        std::cout << "  level " << l << ": free fine DoFs " << n_free << ", with P*1 != 1: " << n_free_incomplete
                  << "; smooth f: max |P f_c - f_f| on complete free rows = " << std::scientific << err_s << std::defaultfloat << std::endl;
      err = Utilities::MPI::max(err, mpi_comm);
      n_rows = Utilities::MPI::sum(n_rows, mpi_comm);
      if (rank == 0)
        std::cout << "  prolongation " << l - 1 << "->" << l << ": rows with entries " << n_rows
                  << ", max |P f - f| on linear f = " << std::scientific << err << std::endl;
      EXPECT_LT(err, 1e-10);
      // same check with the point-evaluation (non-nested) transfer
      {
        TrilinosWrappers::MPI::Vector dst2(operators[l].get_locally_owned_dofs(), mpi_comm);
        TrilinosWrappers::MPI::Vector mask2(operators[l].get_locally_owned_dofs(), mpi_comm);
        nn_transfers.prolongate(l, dst2, src);
        nn_transfers.prolongate(l, mask2, ones);
        double err2 = 0.0; unsigned int n2 = 0;
        for (const auto i : operators[l].get_locally_owned_dofs())
          if (std::abs(mask2[i]) > 0.5)
            { ++n2; err2 = std::max(err2, std::abs(dst2[i] - ref[i])); }
        err2 = Utilities::MPI::max(err2, mpi_comm);
        n2 = Utilities::MPI::sum(n2, mpi_comm);
        if (rank == 0)
          std::cout << "  non-nested transfer " << l - 1 << "->" << l << ": rows with entries " << n2
                    << ", max |P f - f| on linear f = " << std::scientific << err2 << std::endl;
      }
    }
}

// ===========================================================================
// Multigrid solver diagnostics: assemble levels [MIN_LEVEL, MAX_LEVEL], then
// for a few random right-hand sides compare plain CG with MG-preconditioned CG
// for several smoother weights / coarse tolerances.
//   MIN_LEVEL, MAX_LEVEL, PRM (basename), N_RHS (default 2),
//   WEIGHTS (comma list, default "1.0,0.67,0.5"),
//   COARSE_ABSTOLS (comma list, default "<prm value>,1e-8"),
//   N_STEPS (default: prm value)
// ===========================================================================
TEST(MPISquareTest, MGSolverDiagnostics)
{
  const unsigned int dim = 2;
  const auto getenv_or = [](const char *k, const std::string &d) {
    const char *v = std::getenv(k); return v ? std::string(v) : d; };
  const auto split = [](const std::string &s) {
    std::vector<double> out; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(std::stod(tok));
    return out; };
  const unsigned int min_level = std::stoul(getenv_or("MIN_LEVEL", "2"));
  const unsigned int max_level = std::stoul(getenv_or("MAX_LEVEL", "4"));
  const unsigned int n_rhs     = std::stoul(getenv_or("N_RHS", "2"));
  const std::string  prm_name  = getenv_or("PRM", "mpi_spde_square_bump_test.prm");
  const std::vector<double> weights = split(getenv_or("WEIGHTS", "1.0,0.67,0.5"));

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(RESOURCE_DIR + ("/tests/" + prm_name),
                  RESOURCE_DIR + std::string("/tests/used_mg_diag.prm"));
  if (const char *a = std::getenv("ABSTOL")) prm->solver_parameters.abstol = std::stod(a);
  std::vector<double> coarse_tols = split(getenv_or("COARSE_ABSTOLS", ""));
  if (coarse_tols.empty())
    coarse_tols = {prm->multigrid_parameters.coarse_solver_abstol, 1e-8};
  const unsigned int n_steps = std::stoul(getenv_or("N_STEPS", std::to_string(prm->multigrid_parameters.smoother_n_steps)));

  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, max_level, prm);
  const auto        &mpi_comm = operators[max_level].get_mpi_communicator();
  const unsigned int rank     = Utilities::MPI::this_mpi_process(mpi_comm);
  for (int l = max_level; l >= static_cast<int>(min_level); --l)
    {
      prm->triangulation_parameters.n_global_refinements = l;
      operators[l].make_grid();
      operators[l].setup_system();
      operators[l].assemble_system();
      if (rank == 0) std::cout << "  level " << l << " ndofs=" << operators[l].get_dof_handler().n_dofs() << std::endl;
    }
  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);
  if (rank == 0)
    for (unsigned int l = min_level + 1; l <= max_level; ++l)
      std::cout << "  transfer " << l - 1 << "->" << l << ": " << (transfers.is_nested(l) ? "geometric (nested)" : "point evaluation (non-nested)") << std::endl;

  using VectorType      = TrilinosWrappers::MPI::Vector;
  using LevelMatrixType = MPIVariableOrder<dim>;
  using SmootherType    = VOJacobi<LevelMatrixType>;
  using MGTransferType  = MGSimplexNestedTransfer<dim>;
  using PreconditionType = PreconditionMG<dim, VectorType, MGTransferType>;

  const auto &fine_dh          = operators[max_level].get_dof_handler();
  const auto &fine_constraints = operators[max_level].get_constraints();
  const auto &fine_owned       = operators[max_level].get_locally_owned_dofs();
  dealii::spde::DistributedRandomVectorGenerator<dim> random_generator(mpi_comm, 0.0, 1.0);

  const std::string solvers_env = getenv_or("SOLVERS", "cg");
  // MG-preconditioned solve (CG or flexible GMRES); returns iterations (or -1 on failure)
  const auto solve_mg = [&](const double weight, const double coarse_abstol, VectorType &sol,
                            const VectorType &rhs, std::vector<double> &history, const std::string &solver_name) -> int {
    mg::Matrix<VectorType> mg_matrix(operators);
    MGLevelObject<typename SmootherType::AdditionalData> smoother_data(min_level, max_level, weight);
    MGSmootherPrimitivePrecondition<LevelMatrixType, SmootherType, VectorType> mg_smoother;
    mg_smoother.set_steps(n_steps);
    mg_smoother.initialize(operators, smoother_data);
    mg_smoother.set_symmetric(true);
    SolverControl coarse_ctrl(prm->multigrid_parameters.coarse_solver_maxiter, coarse_abstol, false, false);
    PreconditionIdentity              precondition_identity;
    PrimitiveVectorMemory<VectorType> coarse_mem;
    SolverCG<VectorType>              coarse_solver(coarse_ctrl, coarse_mem);
    MGCoarseGridIterativeSolver<VectorType, SolverCG<VectorType>, LevelMatrixType, PreconditionIdentity>
      mg_coarse(coarse_solver, operators[min_level], precondition_identity);
    Multigrid<VectorType> mg(mg_matrix, mg_coarse, transfers, mg_smoother, mg_smoother, min_level, max_level);
    if (prm->multigrid_parameters.cycle_type == "w_cycle") mg.set_cycle(Multigrid<VectorType>::w_cycle);
    else mg.set_cycle(Multigrid<VectorType>::v_cycle);
    PreconditionType preconditioner(fine_dh, mg, transfers);
    // --- probe: is the MG preconditioner symmetric and positive definite? (collective; all ranks)
    {
      VectorType x(fine_owned, mpi_comm), y(fine_owned, mpi_comm), Bx(fine_owned, mpi_comm), By(fine_owned, mpi_comm);
      x = 0; y = 0;
      random_generator.get_distributed_random_rhs(fine_dh, fine_constraints, x);
      random_generator.get_distributed_random_rhs(fine_dh, fine_constraints, y);
      preconditioner.vmult(Bx, x); preconditioner.vmult(By, y);
      const double sxy = Bx * y, syx = By * x, nx = Bx.l2_norm() * y.l2_norm();
      const double rq_x = (Bx * x) / (x * x), rq_y = (By * y) / (y * y);
      if (rank == 0) std::cout << "    preconditioner probe: |<Bx,y>-<x,By>|/(|Bx||y|) = " << std::scientific << std::abs(sxy - syx) / nx
                               << ", Rayleigh quotients <z,Bz>/<z,z> = " << rq_x << ", " << rq_y << std::defaultfloat << std::endl;
    }
    SolverControl ctrl(prm->solver_parameters.maxiter, prm->solver_parameters.abstol);
    PrimitiveVectorMemory<VectorType> mem;
    history.clear();
    dealii::Timer it_timer; it_timer.start();
    bool stalled = false;
    const auto slot = [&](const unsigned int it, const double check, const VectorType &) {
      history.push_back(check);
      if (rank == 0 && (it < 10 || it % 10 == 0))
        std::cout << "      [" << solver_name << " w=" << weight << " ctol=" << coarse_abstol << " steps=" << n_steps << "] it " << it << " res " << std::scientific << check
                  << std::defaultfloat << "  t=" << it_timer.wall_time() << " s" << std::endl;
      // stall guard: no factor-10 reduction after 60 iterations
      if (it >= 60 && check > 0.1 * history.front()) { stalled = true; return SolverControl::failure; }
      return SolverControl::success; };
    sol = 0;
    try
      {
        if (solver_name == "fgmres")
          {
            SolverFGMRES<VectorType> solver(ctrl, mem, typename SolverFGMRES<VectorType>::AdditionalData(50));
            solver.connect(slot);
            solver.solve(operators[max_level], sol, rhs, preconditioner);
          }
        else
          {
            SolverCG<VectorType> solver(ctrl, mem);
            solver.connect(slot);
            solver.solve(operators[max_level], sol, rhs, preconditioner);
          }
      }
    catch (const std::exception &e)
      {
        if (rank == 0) std::cout << "    MG-" << solver_name << " " << (stalled ? "STALLED (guard)" : "FAILED") << ": " << std::string(e.what()).substr(0, 200) << std::endl;
        return -1;
      }
    return static_cast<int>(ctrl.last_step());
  };

  for (unsigned int k = 0; k < n_rhs; ++k)
    {
      VectorType rhs(fine_owned, mpi_comm), u_ref(fine_owned, mpi_comm), u(fine_owned, mpi_comm);
      rhs = 0;
      random_generator.get_distributed_random_rhs(fine_dh, fine_constraints, rhs);
      // reference: plain CG
      SolverControl ctrl(prm->solver_parameters.maxiter, prm->solver_parameters.abstol);
      PrimitiveVectorMemory<VectorType> mem;
      SolverCG<VectorType> cg(ctrl, mem);
      u_ref = 0;
      dealii::Timer timer; timer.start();
      cg.solve(operators[max_level], u_ref, rhs, PreconditionIdentity());
      timer.stop();
      const double t_ref  = timer.wall_time();
      const double u_norm = u_ref.l2_norm(); // collective: outside the rank-0 branch
      if (rank == 0) std::cout << "rhs " << k << ": plain CG " << ctrl.last_step() << " iterations, " << t_ref << " s, |u|=" << u_norm << std::endl;
      std::vector<std::string> solver_names; { std::stringstream ss(solvers_env); std::string tok; while (std::getline(ss, tok, ',')) if (!tok.empty()) solver_names.push_back(tok); }
      for (const std::string &sname : solver_names)
      for (const double ctol : coarse_tols)
        for (const double w : weights)
          {
            std::vector<double> hist;
            dealii::Timer t2; t2.start();
            const int its = solve_mg(w, ctol, u, rhs, hist, sname);
            t2.stop();
            VectorType d(u_ref); d -= u;
            const double rel = d.l2_norm() / u_norm;
            if (rank == 0)
              {
                std::cout << "  MG-" << sname << " weight=" << w << " coarse_abstol=" << ctol << " steps=" << n_steps << ": "
                          << (its < 0 ? std::string("FAILED") : std::to_string(its) + " iterations") << ", " << t2.wall_time()
                          << " s, rel diff to CG = " << std::scientific << rel << std::defaultfloat << "  residuals:";
                for (unsigned int i = 0; i < hist.size(); ++i)
                  if (i < 6 || i + 1 == hist.size() || i % 10 == 0) std::cout << " " << std::scientific << hist[i] << std::defaultfloat;
                std::cout << std::endl;
              }
            EXPECT_GE(its, 0);
          }
    }
}


// ===========================================================================
// Covariance self-convergence restricted to the free (interior, unconstrained)
// DoFs, memory-lean version of CovarianceSelfConvergence:
//   - dense matrices only over free DoFs (peak about 3 n_free^2 doubles),
//   - mass matrix and interpolation matrix kept sparse,
//   - Delta = C_f - P C_c P^T formed in place,
//   - tr(M Delta M Delta) evaluated column by column (no extra dense matrix).
// The error is ||R_f - I R_c||_{L2(G x G)} = tr(M Delta M Delta)^{1/2}.
//   MIN_LEVEL, MAX_LEVEL, PRM_FILE, DAT_FILE, DENSE_THREADS
// ===========================================================================
namespace
{
  double
  rss_gb_total(MPI_Comm comm)
  {
    double        kb = 0.0;
    std::ifstream f("/proc/self/status");
    std::string   line;
    while (std::getline(f, line))
      if (line.rfind("VmRSS:", 0) == 0)
        kb = std::atof(line.substr(6).c_str());
    return Utilities::MPI::sum(kb, comm) / 1048576.0;
  }
} // namespace

TEST(MPISquareTest, CovarianceSelfConvergenceFree)
{
  const unsigned int dim = 2;
  omp_set_num_threads(1);
#ifdef HAS_MKL
  mkl_set_num_threads(1);
#endif
  const char *env_min = std::getenv("MIN_LEVEL"), *env_max = std::getenv("MAX_LEVEL");
  const char *env_dat = std::getenv("DAT_FILE"), *env_prm = std::getenv("PRM_FILE");
  const char *env_thr = std::getenv("DENSE_THREADS");
  const unsigned int min_level = env_min ? std::atoi(env_min) : 1;
  const unsigned int max_level = env_max ? std::atoi(env_max) : 3;
  const int          dense_threads = env_thr ? std::atoi(env_thr) : 16;

  auto prm = std::make_shared<TestParameters<dim>>();
  prm->initialize(env_prm ? std::string(env_prm) :
                            std::string(RESOURCE_DIR "/tests/mpi_spde_square_test.prm"),
                  std::string(RESOURCE_DIR "/tests/used_cov_free.prm"));
  MGLevelObject<MPIVariableOrder<dim>> operators(min_level, max_level, prm);
  const auto        &comm    = operators[max_level].get_mpi_communicator();
  const unsigned int rank    = Utilities::MPI::this_mpi_process(comm);
  const unsigned int n_ranks = Utilities::MPI::n_mpi_processes(comm);
  for (int l = max_level; l >= static_cast<int>(min_level); --l)
    {
      prm->triangulation_parameters.n_global_refinements = l;
      operators[l].make_grid();
      operators[l].setup_system();
      operators[l].assemble_system();
      const double mem = rss_gb_total(comm);
      if (rank == 0)
        std::cout << "  level " << l << " ndofs=" << operators[l].get_dof_handler().n_dofs()
                  << "  [memory " << mem << " GB]" << std::endl;
    }
  MGSimplexNestedTransfer<dim> transfers;
  transfers.build(operators);

  struct LevelData
  {
    unsigned int                         n = 0, nf = 0;
    std::vector<types::global_dof_index> free;  // global indices of free DoFs (sorted)
    std::vector<int>                     pos;   // global -> free position, or -1
    std::vector<Point<dim>>              pts;   // rank 0: coordinates of free DoFs
    std::vector<std::vector<std::pair<int, double>>> Mrow; // rank 0: sparse mass (free x free)
    std::vector<double>                  C;     // rank 0: covariance, column-major nf x nf
    std::vector<double>                  u;     // rank 0: solution for f = (1 - |x|^2)^2
  };
  std::map<unsigned int, LevelData> L;
  std::ofstream                     ofs;
  if (rank == 0)
    {
      ofs.open(env_dat ? env_dat : "cov_free.dat", std::ios::app);
      ofs << "# level n_total n_free err_global err_left err_right err_box05\n";
    }

  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      auto       &prob  = operators[l];
      const auto &dh    = prob.get_dof_handler();
      const auto &owned = prob.get_locally_owned_dofs();
      const auto &cst   = prob.get_constraints();
      LevelData  &D     = L[l];
      D.n               = dh.n_dofs();
      {
        std::vector<int> loc(D.n, 0), isc(D.n, 0);
        for (const auto i : owned)
          if (cst.is_constrained(i))
            loc[i] = 1;
        MPI_Allreduce(loc.data(), isc.data(), D.n, MPI_INT, MPI_SUM, comm);
        D.pos.assign(D.n, -1);
        for (unsigned int i = 0; i < D.n; ++i)
          if (!isc[i])
            {
              D.pos[i] = D.free.size();
              D.free.push_back(i);
            }
        D.nf = D.free.size();
      }
      const int nf = D.nf;
      // owned free rows on this rank, gathered positions on rank 0
      std::vector<int>                     my_pos;
      std::vector<types::global_dof_index> my_rows;
      for (const auto i : owned)
        if (D.pos[i] >= 0)
          {
            my_rows.push_back(i);
            my_pos.push_back(D.pos[i]);
          }
      int              my_n = my_pos.size();
      std::vector<int> counts(n_ranks, 0), displs(n_ranks, 0), all_pos;
      MPI_Gather(&my_n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
      if (rank == 0)
        {
          for (unsigned int r = 1; r < n_ranks; ++r)
            displs[r] = displs[r - 1] + counts[r - 1];
          all_pos.resize(displs[n_ranks - 1] + counts[n_ranks - 1]);
        }
      MPI_Gatherv(my_pos.data(), my_n, MPI_INT, all_pos.data(), counts.data(), displs.data(),
                  MPI_INT, 0, comm);
      // coordinates of free DoFs
      {
        const auto          sp = DoFTools::map_dofs_to_support_points(prob.get_fe_mapping(), dh);
        std::vector<double> mine(2 * my_n), all(rank == 0 ? 2 * nf : 0);
        for (int k = 0; k < my_n; ++k)
          for (unsigned int d = 0; d < dim; ++d)
            mine[2 * k + d] = sp.at(my_rows[k])[d];
        std::vector<int> c2(n_ranks), d2(n_ranks);
        for (unsigned int r = 0; r < n_ranks; ++r)
          {
            c2[r] = 2 * counts[r];
            d2[r] = 2 * displs[r];
          }
        MPI_Gatherv(mine.data(), 2 * my_n, MPI_DOUBLE, all.data(), c2.data(), d2.data(),
                    MPI_DOUBLE, 0, comm);
        if (rank == 0)
          {
            D.pts.resize(nf);
            for (int k = 0; k < nf; ++k)
              D.pts[all_pos[k]] = Point<dim>(all[2 * k], all[2 * k + 1]);
          }
      }
      // sparse mass matrix restricted to free DoFs
      {
        TrilinosWrappers::SparseMatrix mass;
        assemble_interior_mass_matrix(prob, mass);
        std::vector<int>    ri, ci;
        std::vector<double> vv;
        for (const auto i : my_rows)
          for (auto it = mass.begin(i); it != mass.end(i); ++it)
            if (D.pos[it->column()] >= 0 && it->value() != 0.0)
              {
                ri.push_back(D.pos[i]);
                ci.push_back(D.pos[it->column()]);
                vv.push_back(it->value());
              }
        int              nloc = ri.size();
        std::vector<int> cnt(n_ranks), dsp(n_ranks, 0);
        MPI_Gather(&nloc, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
        int tot = 0;
        if (rank == 0)
          {
            for (unsigned int r = 1; r < n_ranks; ++r)
              dsp[r] = dsp[r - 1] + cnt[r - 1];
            tot = dsp[n_ranks - 1] + cnt[n_ranks - 1];
          }
        std::vector<int>    RI(tot), CI(tot);
        std::vector<double> VV(tot);
        MPI_Gatherv(ri.data(), nloc, MPI_INT, RI.data(), cnt.data(), dsp.data(), MPI_INT, 0, comm);
        MPI_Gatherv(ci.data(), nloc, MPI_INT, CI.data(), cnt.data(), dsp.data(), MPI_INT, 0, comm);
        MPI_Gatherv(vv.data(), nloc, MPI_DOUBLE, VV.data(), cnt.data(), dsp.data(), MPI_DOUBLE, 0, comm);
        if (rank == 0)
          {
            D.Mrow.assign(nf, {});
            double total = 0.0;
            for (int k = 0; k < tot; ++k)
              {
                D.Mrow[RI[k]].emplace_back(CI[k], VV[k]);
                total += VV[k];
              }
            // 1^T M 1 over the free DoFs: close to |D| = pi for a correct mass matrix
            std::cout << "  level " << l << ": mass matrix total 1^T M 1 = " << total << std::endl;
          }
      }
      // dense operator over free DoFs, one column per free DoF
      std::vector<double> A(rank == 0 ? static_cast<size_t>(nf) * nf : 0);
      {
        TrilinosWrappers::MPI::Vector e(owned, comm), Ae(owned, comm);
        std::vector<double>           mine(my_n), all(rank == 0 ? nf : 0);
        if (rank == 0)
          std::cout << "  level " << l << ": n=" << D.n << " free=" << nf
                    << ", building dense A over free DoFs ..." << std::endl;
        for (int c = 0; c < nf; ++c)
          {
            const auto j = D.free[c];
            e            = 0;
            if (owned.is_element(j))
              e[j] = 1.0;
            e.compress(VectorOperation::insert);
            Ae = 0;
            prob.vmult(Ae, e);
            for (int k = 0; k < my_n; ++k)
              mine[k] = Ae[my_rows[k]];
            MPI_Gatherv(mine.data(), my_n, MPI_DOUBLE, all.data(), counts.data(), displs.data(),
                        MPI_DOUBLE, 0, comm);
            if (rank == 0)
              for (int k = 0; k < nf; ++k)
                A[all_pos[k] + static_cast<size_t>(nf) * c] = all[k];
            if (rank == 0 && (c + 1) % 2000 == 0)
              std::cout << "    column " << c + 1 << "/" << nf << std::endl;
          }
      }
      // rank 0: G = A^{-1};  C = (G M) G^T
      if (rank == 0)
        {
          omp_set_num_threads(dense_threads);
#ifdef HAS_MKL
          mkl_set_num_threads(dense_threads);
#endif
          // operator energies f^T A f for two fixed functions: a bump supported in r < 0.25
          // (exact value known from the Fourier symbol) and (1 - |x|^2)^2 (touches the boundary)
          {
            std::vector<double> fb(nf), fg(nf);
            for (int i = 0; i < nf; ++i)
              {
                const double r2 = D.pts[i].square();
                fb[i]           = std::pow(std::max(0.0, 1.0 - 16.0 * r2), 4);
                fg[i]           = std::pow(std::max(0.0, 1.0 - r2), 2);
              }
            long double eb = 0, eg = 0;
            for (int j = 0; j < nf; ++j)
              {
                const double *a = A.data() + static_cast<size_t>(nf) * j;
                long double   sb = 0, sg = 0;
                for (int i = 0; i < nf; ++i)
                  {
                    sb += static_cast<long double>(a[i]) * fb[i];
                    sg += static_cast<long double>(a[i]) * fg[i];
                  }
                eb += sb * fb[j];
                eg += sg * fg[j];
              }
            std::cout << "  OperatorEnergy level " << l << ": E_bump=" << std::setprecision(12)
                      << static_cast<double>(eb) << " E_bnd=" << static_cast<double>(eg)
                      << std::setprecision(6) << std::endl;
          }
          int              info = 0;
          std::vector<int> ipiv(nf);
          dgetrf_(&nf, &nf, A.data(), &nf, ipiv.data(), &info);
          AssertThrow(info == 0, ExcMessage("dgetrf failed: " + std::to_string(info)));
          double wq = 0;
          int    lw = -1;
          dgetri_(&nf, A.data(), &nf, ipiv.data(), &wq, &lw, &info);
          lw = static_cast<int>(wq);
          std::vector<double> work(lw);
          dgetri_(&nf, A.data(), &nf, ipiv.data(), work.data(), &lw, &info);
          AssertThrow(info == 0, ExcMessage("dgetri failed: " + std::to_string(info)));
          std::vector<double>().swap(work);
          std::vector<double> GM(static_cast<size_t>(nf) * nf, 0.0);
          for (int j = 0; j < nf; ++j) // GM(:,j) = sum_k G(:,k) M(k,j), M symmetric
            for (const auto &kv : D.Mrow[j])
              {
                const double *g  = A.data() + static_cast<size_t>(nf) * kv.first;
                double       *gm = GM.data() + static_cast<size_t>(nf) * j;
                for (int i = 0; i < nf; ++i)
                  gm[i] += kv.second * g[i];
              }
          D.C.assign(static_cast<size_t>(nf) * nf, 0.0);
          int    mm = nf, nn = nf, kk = nf, ld = nf;
          double one = 1.0, zero = 0.0;
          dgemm_("N", "T", &mm, &nn, &kk, &one, GM.data(), &ld, A.data(), &ld, &zero, D.C.data(), &ld);
          // deterministic solution u = G M f_h for f = (1 - |x|^2)^2, which vanishes on the
          // boundary of D, so the load is the same function on every level
          {
            std::vector<double> fh(nf), b(nf, 0.0);
            for (int i = 0; i < nf; ++i)
              fh[i] = std::pow(std::max(0.0, 1.0 - D.pts[i].square()), 2);
            for (int i = 0; i < nf; ++i)
              for (const auto &kv : D.Mrow[i])
                b[i] += kv.second * fh[kv.first];
            D.u.assign(nf, 0.0);
            for (int j = 0; j < nf; ++j)
              {
                const double *g = A.data() + static_cast<size_t>(nf) * j;
                for (int i = 0; i < nf; ++i)
                  D.u[i] += g[i] * b[j];
              }
          }
          omp_set_num_threads(1);
#ifdef HAS_MKL
          mkl_set_num_threads(1);
#endif
        }
      std::vector<double>().swap(A);
      {
        const double mem = rss_gb_total(comm);
        if (rank == 0)
          std::cout << "  level " << l << ": covariance done  [memory " << mem << " GB]" << std::endl;
      }
      if (l == min_level)
        continue;

      // ---- pair (l-1, l): sparse P over free DoFs, by prolongating coarse unit vectors
      LevelData &Dc  = L[l - 1];
      const int  nc  = Dc.nf;
      const auto &cown = operators[l - 1].get_locally_owned_dofs();
      std::vector<std::vector<std::pair<int, double>>> Prow(rank == 0 ? nf : 0);
      {
        TrilinosWrappers::MPI::Vector ec(cown, comm), Pe(owned, comm);
        for (int c = 0; c < nc; ++c)
          {
            const auto jc = Dc.free[c];
            ec            = 0;
            if (cown.is_element(jc))
              ec[jc] = 1.0;
            ec.compress(VectorOperation::insert);
            Pe = 0;
            transfers.prolongate(l, Pe, ec);
            std::vector<int>    rr;
            std::vector<double> vv;
            for (int k = 0; k < my_n; ++k)
              {
                const double v = Pe[my_rows[k]];
                if (std::abs(v) > 1e-14)
                  {
                    rr.push_back(my_pos[k]);
                    vv.push_back(v);
                  }
              }
            int              nl = rr.size();
            std::vector<int> cnt(n_ranks), dsp(n_ranks, 0);
            MPI_Gather(&nl, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, comm);
            int tot = 0;
            if (rank == 0)
              {
                for (unsigned int r = 1; r < n_ranks; ++r)
                  dsp[r] = dsp[r - 1] + cnt[r - 1];
                tot = dsp[n_ranks - 1] + cnt[n_ranks - 1];
              }
            std::vector<int>    RR(tot);
            std::vector<double> VV(tot);
            MPI_Gatherv(rr.data(), nl, MPI_INT, RR.data(), cnt.data(), dsp.data(), MPI_INT, 0, comm);
            MPI_Gatherv(vv.data(), nl, MPI_DOUBLE, VV.data(), cnt.data(), dsp.data(), MPI_DOUBLE, 0, comm);
            if (rank == 0)
              for (int k = 0; k < tot; ++k)
                Prow[RR[k]].emplace_back(c, VV[k]);
          }
      }
      if (rank == 0)
        {
          // PC = P C_c  (nf x nc, column-major)
          std::vector<double> PC(static_cast<size_t>(nf) * nc, 0.0);
          for (int cc = 0; cc < nc; ++cc)
            {
              const double *ccol = Dc.C.data() + static_cast<size_t>(nc) * cc;
              double       *out = PC.data() + static_cast<size_t>(nf) * cc;
              for (int i = 0; i < nf; ++i)
                {
                  double sum = 0.0;
                  for (const auto &jw : Prow[i])
                    sum += jw.second * ccol[jw.first];
                  out[i] = sum;
                }
            }
          // Delta = C_f - PC P^T in its own buffer (C_f is still needed as the
          // coarse covariance of the next pair)
          std::vector<double> DeltaBuf(D.C);
          double *Delta = DeltaBuf.data();
          for (int k = 0; k < nf; ++k)
            for (const auto &jw : Prow[k])
              {
                const double *pc = PC.data() + static_cast<size_t>(nf) * jw.first;
                double       *dk = Delta + static_cast<size_t>(nf) * k;
                for (int i = 0; i < nf; ++i)
                  dk[i] -= jw.second * pc[i];
              }
          std::vector<double>().swap(PC);
          // error on a region S: tr(M_S Delta_S M_S Delta_S)^{1/2}
          const auto region_error = [&](const std::vector<char> &inS) -> double {
            long double tr = 0.0;
            std::vector<double> x(nf), y(nf);
            for (int b = 0; b < nf; ++b)
              {
                if (!inS[b])
                  continue;
                const double *db = Delta + static_cast<size_t>(nf) * b;
                std::fill(y.begin(), y.end(), 0.0);
                for (const auto &kv : D.Mrow[b]) // (Delta M)(:,b) = sum_k Delta(:,k) M(k,b)
                  if (inS[kv.first])
                    {
                      const double *dk = Delta + static_cast<size_t>(nf) * kv.first;
                      for (int a = 0; a < nf; ++a)
                        y[a] += kv.second * dk[a];
                    }
                for (int a = 0; a < nf; ++a)
                  if (inS[a])
                    {
                      double xa = 0.0; // (M Delta)(a,b) = sum_k M(a,k) Delta(k,b)
                      for (const auto &kv : D.Mrow[a])
                        if (inS[kv.first])
                          xa += kv.second * db[kv.first];
                      tr += static_cast<long double>(xa) * y[a];
                    }
              }
            return std::sqrt(std::max(0.0, static_cast<double>(tr)));
          };
          std::vector<char> all(nf, 1), left(nf), right(nf), box(nf);
          for (int i = 0; i < nf; ++i)
            {
              left[i]  = D.pts[i][0] <= 0.0;
              right[i] = D.pts[i][0] > 0.0;
              box[i]   = std::abs(D.pts[i][0]) <= 0.5 && std::abs(D.pts[i][1]) <= 0.5;
            }
          const double eg = region_error(all), el = region_error(left), er = region_error(right),
                       eb = region_error(box);
          std::cout << "  CovSelfConvFree pair (" << l - 1 << "," << l << "): ndofs=" << D.n
                    << " nfree=" << nf << " err_global=" << eg << " err_left=" << el
                    << " err_right=" << er << " err_box05=" << eb << std::endl;
          ofs << l << " " << D.n << " " << nf << " " << std::setprecision(10) << eg << " " << el
              << " " << er << " " << eb << std::endl;
          // self-convergence of the deterministic solution: ||u_f - P u_c||_M
          {
            std::vector<double> du(D.u);
            for (int k = 0; k < nf; ++k)
              for (const auto &jw : Prow[k])
                du[k] -= jw.second * Dc.u[jw.first];
            const auto sol_err = [&](const std::vector<char> &inS) {
              long double s2 = 0.0;
              for (int a = 0; a < nf; ++a)
                if (inS[a])
                  for (const auto &kv : D.Mrow[a])
                    if (inS[kv.first])
                      s2 += static_cast<long double>(du[a]) * kv.second * du[kv.first];
              return std::sqrt(std::max(0.0, static_cast<double>(s2)));
            };
            std::cout << "  SolSelfConvFree pair (" << l - 1 << "," << l
                      << "): err_global=" << sol_err(all) << " err_left=" << sol_err(left)
                      << " err_right=" << sol_err(right) << " err_box05=" << sol_err(box)
                      << std::endl;
            // where is the difference located: radial bands of du^T M du, covariance error
            // on the same bands, and the largest |du| with their positions
            const std::vector<double> edges = {0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.0 + 1e-9};
            std::vector<long double>  band(edges.size() - 1, 0.0);
            std::vector<int>          band_of(nf);
            for (int a = 0; a < nf; ++a)
              {
                const double r = D.pts[a].norm();
                int          b = 0;
                while (b + 2 < static_cast<int>(edges.size()) && r >= edges[b + 1])
                  ++b;
                band_of[a] = b;
                double row = 0.0;
                for (const auto &kv : D.Mrow[a])
                  row += kv.second * du[kv.first];
                band[b] += static_cast<long double>(du[a]) * row;
              }
            std::cout << "  SolDiffBands pair (" << l - 1 << "," << l << "):";
            for (std::size_t b = 0; b + 1 < edges.size(); ++b)
              std::cout << " r[" << edges[b] << "," << std::min(edges[b + 1], 1.0)
                        << ")=" << std::sqrt(std::max(0.0L, band[b]));
            std::cout << std::endl;
            std::cout << "  CovDiffBands pair (" << l - 1 << "," << l << "):";
            for (std::size_t b = 0; b + 1 < edges.size(); ++b)
              {
                std::vector<char> inb(nf);
                for (int a = 0; a < nf; ++a)
                  inb[a] = band_of[a] == static_cast<int>(b);
                std::cout << " r[" << edges[b] << "," << std::min(edges[b + 1], 1.0)
                          << ")=" << region_error(inb);
              }
            std::cout << std::endl;
            std::vector<int> order(nf);
            std::iota(order.begin(), order.end(), 0);
            const int top = std::min(nf, 12);
            std::partial_sort(order.begin(), order.begin() + top, order.end(),
                              [&](int a, int b) { return std::abs(du[a]) > std::abs(du[b]); });
            for (int k = 0; k < top; ++k)
              {
                const int a = order[k];
                std::cout << "    SolDiffTop |du|=" << std::abs(du[a]) << " u=" << D.u[a]
                          << " at (" << D.pts[a][0] << "," << D.pts[a][1]
                          << ") r=" << D.pts[a].norm() << std::endl;
              }
          }
          std::vector<double>().swap(DeltaBuf);
          std::vector<double>().swap(Dc.C); // coarse covariance no longer needed
          std::vector<double>().swap(Dc.u);
        }
      MPI_Barrier(comm);
    }
}
