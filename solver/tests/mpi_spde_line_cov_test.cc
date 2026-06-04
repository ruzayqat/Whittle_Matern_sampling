// =============================================================================
// Multi-line covariance self-convergence test (deterministic).
//
// We avoid the n x n covariance C = A^{-1} M A^{-1} entirely and avoid any
// prolongation matrix.  For each of several user-defined 1-D lines Gamma_q
// inside the domain we restrict C to the m_q vertices of that line and form
//
//     C_line^q = R_q A^{-1} M A^{-1} R_q^T  in R^{m_q x m_q}
//              = Z_q^T M Z_q,    Z_q := A^{-1} R_q^T  in R^{n x m_q}.
//
// On nested P1 meshes, vertices of the coarsest tested mesh stay vertices of
// every finer mesh; R_q^T just stacks unit DoF vectors.  Each column of Z_q
// is one CG solve with the existing H-matrix operator.  No P, no full C.
//
// Self-convergence per line: e_l^q = || C_line^{q,(l)} - C_line^{q,(l-1)} ||_F.
// Self-convergence average: e_l^avg = mean_q e_l^q.
// Rate: -log(e_l/e_{l-1}) / (0.5 * log(N_l/N_{l-1})).
//
// Lines (within the interior square [-D, D]^2, D = domain_size):
//   q=0  edge x = -D, y in [-D, D]
//   q=1  edge x = +D, y in [-D, D]
//   q=2  edge y = -D, x in [-D, D]
//   q=3  edge y = +D, x in [-D, D]
//   q=4  horizontal y = +0.2, x in [-D, D]
//   q=5  horizontal y = +0.4, x in [-D, D]
//
// Environment:
//   MIN_LEVEL, MAX_LEVEL : level range (default 1..4)
//   LINE_REFINE          : extra global refinements used only to pick the
//                          line-vertex set, increasing m per line by ~2^k.
//                          The coarsest TESTED level remains MIN_LEVEL, so
//                          all chosen vertices must be vertices of mesh at
//                          MIN_LEVEL: we therefore enumerate them at
//                          mesh level MIN_LEVEL (LINE_REFINE is added to the
//                          temporary "picker" mesh used for harvesting only
//                          when LINE_REFINE > 0 -- in that case MIN_LEVEL
//                          is automatically bumped to MIN_LEVEL+LINE_REFINE
//                          so the picked vertices are valid).  Default: 0.
//   LINE_DAT_FILE        : output .dat file (default "square_multiline_cov_conv.dat")
// =============================================================================

#include <deal.II/base/utilities.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/lac/lapack_full_matrix.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>
#include <deal.II/lac/trilinos_vector.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <map>
#include <vector>

#include "FractionalVO/dealii_utilities.h"
#include "FractionalVO/mpi_variable_order.h"
#include "FractionalVO/parameter.h"
#include "FractionalVO/spde_utilities.h"

using namespace dealii;

namespace
{
  // -------------------------------------------------------------
  // Line specification: axis-aligned segment in 2D.
  //   axis == 0 => vary x at fixed y == fixed
  //   axis == 1 => vary y at fixed x == fixed
  // -------------------------------------------------------------
  struct LineSpec
  {
    std::string label;
    int         axis;   // 0 = horizontal (vary x), 1 = vertical (vary y)
    double      fixed;  // fixed coordinate value
  };


  // -------------------------------------------------------------
  // Build interior (material 0) mass matrix as a distributed sparse
  // matrix using QGauss(fe.degree+1).
  // -------------------------------------------------------------
  template <int dim>
  void
  assemble_interior_mass_matrix_full(
    MPIVariableOrder<dim>          &problem,
    TrilinosWrappers::SparseMatrix &mass_matrix)
  {
    const auto &dof_handler           = problem.get_dof_handler();
    const auto &fe                    = problem.get_fe();
    const auto  mapping               = problem.get_fe_mapping();
    const auto &far_field_constraints = problem.get_constraints();
    const auto &locally_relevant_dofs = problem.get_locally_relevant_dofs();
    const auto &locally_owned_dofs    = problem.get_locally_owned_dofs();
    MPI_Comm    mpi_comm              = dof_handler.get_communicator();

    DynamicSparsityPattern dsp(locally_relevant_dofs);
    DoFTools::make_sparsity_pattern(dof_handler,
                                    dsp,
                                    far_field_constraints,
                                    false);
    SparsityTools::distribute_sparsity_pattern(dsp,
                                               locally_owned_dofs,
                                               mpi_comm,
                                               locally_relevant_dofs);
    far_field_constraints.condense(dsp);

    mass_matrix.reinit(locally_owned_dofs,
                       locally_owned_dofs,
                       dsp,
                       mpi_comm);

    QGauss<dim>   quad(fe.degree + 1);
    FEValues<dim> fe_v(mapping, fe, quad, update_values | update_JxW_values);
    FullMatrix<double>                   local_mass(fe.dofs_per_cell,
                                  fe.dofs_per_cell);
    std::vector<types::global_dof_index> local_dof_indices(fe.dofs_per_cell);

    for (const auto &cell : dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() == 0)
        {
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


  // -------------------------------------------------------------
  // Find global DoF index for each requested point via two-pass
  // MPI_Allreduce(MIN) on (squared distance, dof index).
  // -------------------------------------------------------------
  template <int dim>
  std::vector<types::global_dof_index>
  find_dofs_at_points(MPIVariableOrder<dim>           &problem,
                      const std::vector<Point<dim>>   &pts,
                      const double                     tol = 1e-7)
  {
    const auto &dof_handler = problem.get_dof_handler();
    MPI_Comm    mpi_comm    = dof_handler.get_communicator();
    const auto  mapping     = problem.get_fe_mapping();

    std::map<types::global_dof_index, Point<dim>> sp_local;
    DoFTools::map_dofs_to_support_points(mapping, dof_handler, sp_local);

    const std::size_t m = pts.size();
    std::vector<double>             local_d(m, std::numeric_limits<double>::infinity());
    std::vector<unsigned long long> local_id(m,
                                             std::numeric_limits<unsigned long long>::max());
    std::vector<types::global_dof_index> best_dof(m,
                                                  numbers::invalid_dof_index);
    std::vector<double>                  best_d(m,
                                                std::numeric_limits<double>::infinity());

    for (const auto &kv : sp_local)
      {
        const types::global_dof_index dof = kv.first;
        const Point<dim>             &p   = kv.second;
        for (std::size_t k = 0; k < m; ++k)
          {
            const double d2 = (p - pts[k]).norm_square();
            if (d2 < best_d[k])
              {
                best_d[k]   = d2;
                best_dof[k] = dof;
              }
          }
      }
    for (std::size_t k = 0; k < m; ++k)
      local_d[k] = best_d[k];

    std::vector<double> global_d(m);
    MPI_Allreduce(local_d.data(),
                  global_d.data(),
                  static_cast<int>(m),
                  MPI_DOUBLE,
                  MPI_MIN,
                  mpi_comm);

    const unsigned long long sentinel =
      std::numeric_limits<unsigned long long>::max();
    for (std::size_t k = 0; k < m; ++k)
      local_id[k] = (best_d[k] == global_d[k] && std::isfinite(best_d[k]))
                      ? static_cast<unsigned long long>(best_dof[k])
                      : sentinel;
    std::vector<unsigned long long> global_id(m);
    MPI_Allreduce(local_id.data(),
                  global_id.data(),
                  static_cast<int>(m),
                  MPI_UNSIGNED_LONG_LONG,
                  MPI_MIN,
                  mpi_comm);

    std::vector<types::global_dof_index> result(m,
                                                numbers::invalid_dof_index);
    for (std::size_t k = 0; k < m; ++k)
      {
        const bool good = std::isfinite(global_d[k]) &&
                          global_d[k] <= tol * tol &&
                          global_id[k] != sentinel;
        result[k] = good ? static_cast<types::global_dof_index>(global_id[k])
                         : numbers::invalid_dof_index;
      }
    return result;
  }


  // -------------------------------------------------------------
  // Harvest line vertex coordinates from the current mesh: gather
  // local support-point coordinates that lie on a given axis-aligned
  // line within the interior |x|,|y| <= D, dedup + sort, broadcast.
  // -------------------------------------------------------------
  template <int dim>
  std::vector<double>
  harvest_line_coords(MPIVariableOrder<dim> &problem,
                      const LineSpec        &line,
                      const double           D)
  {
    const auto &dof_handler = problem.get_dof_handler();
    const auto  mapping     = problem.get_fe_mapping();
    MPI_Comm    mpi_comm    = dof_handler.get_communicator();
    const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_comm);
    const unsigned int n_proc =
      Utilities::MPI::n_mpi_processes(mpi_comm);

    std::map<types::global_dof_index, Point<dim>> sp_local;
    DoFTools::map_dofs_to_support_points(mapping, dof_handler, sp_local);

    std::vector<double> local_v;
    for (const auto &kv : sp_local)
      {
        const Point<dim> &p = kv.second;
        if (line.axis == 0)
          {
            if (std::abs(p[1] - line.fixed) <= 1e-10 &&
                std::abs(p[0]) <= D + 1e-10)
              local_v.push_back(p[0]);
          }
        else
          {
            if (std::abs(p[0] - line.fixed) <= 1e-10 &&
                std::abs(p[1]) <= D + 1e-10)
              local_v.push_back(p[1]);
          }
      }

    std::vector<int> counts(n_proc), displs(n_proc, 0);
    int              my_count = static_cast<int>(local_v.size());
    MPI_Gather(&my_count, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, mpi_comm);
    int total = 0;
    if (rank == 0)
      for (unsigned int r = 0; r < n_proc; ++r)
        {
          displs[r] = total;
          total += counts[r];
        }
    std::vector<double> all_v(rank == 0 ? total : 0);
    MPI_Gatherv(local_v.data(),
                my_count,
                MPI_DOUBLE,
                all_v.data(),
                counts.data(),
                displs.data(),
                MPI_DOUBLE,
                0,
                mpi_comm);

    std::vector<double> uniq;
    if (rank == 0)
      {
        std::sort(all_v.begin(), all_v.end());
        for (double v : all_v)
          if (uniq.empty() || std::abs(v - uniq.back()) > 1e-9)
            uniq.push_back(v);
      }
    int m_int = static_cast<int>(uniq.size());
    MPI_Bcast(&m_int, 1, MPI_INT, 0, mpi_comm);
    if (rank != 0)
      uniq.resize(m_int);
    if (m_int > 0)
      MPI_Bcast(uniq.data(), m_int, MPI_DOUBLE, 0, mpi_comm);
    return uniq;
  }


  struct LineLevelData
  {
    LAPACKFullMatrix<double> C; // m_q x m_q deterministic line covariance
  };

  struct LevelResult
  {
    unsigned int                level;
    unsigned int                ndofs;
    std::vector<LineLevelData>  per_line;
  };
} // namespace


// ===========================================================================
// TEST: multi-line covariance self-convergence
// ===========================================================================
TEST(MPISquareLineCovTest, MultiLineCovarianceSelfConvergence)
{
  const unsigned int dim = 2;

  const char *env_min   = std::getenv("MIN_LEVEL");
  const char *env_max   = std::getenv("MAX_LEVEL");
  const char *env_ref   = std::getenv("LINE_REFINE");
  const char *env_dat   = std::getenv("LINE_DAT_FILE");

  unsigned int min_level   = env_min ? std::atoi(env_min) : 1;
  unsigned int max_level   = env_max ? std::atoi(env_max) : 4;
  unsigned int line_refine = env_ref ? std::atoi(env_ref) : 0;
  std::string  dat_path    = env_dat ? std::string(env_dat)
                                     : std::string("square_multiline_cov_conv.dat");

  // If LINE_REFINE > 0 we want denser line vertices, but those points
  // must be vertices of every TESTED mesh.  We therefore bump MIN_LEVEL
  // by LINE_REFINE so that the picker level equals the coarsest tested
  // level.  (The picker level is min_level; LINE_REFINE just shifts the
  // entire chain.)
  if (line_refine > 0)
    {
      min_level += line_refine;
      max_level += line_refine;
    }
  AssertThrow(min_level <= max_level,
              ExcMessage("Require MIN_LEVEL <= MAX_LEVEL"));

  // ----------------------------------------------------------
  // Step 1: build the COARSEST tested level only, harvest line points
  // for all 6 lines.  These coordinates are then fixed across all
  // tested levels (nested mesh => still vertices on every finer level).
  // ----------------------------------------------------------
  std::vector<LineSpec> lines;
  std::vector<std::vector<Point<dim>>> line_points; // line_points[q]
  double D = 0.0;
  {
    auto prm = std::make_shared<TestParameters<dim>>();
    prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                    RESOURCE_DIR "/tests/used_mpi_spde_square_line.prm");
    prm->triangulation_parameters.n_global_refinements =
      min_level + prm->triangulation_parameters.n_global_refinements;
    D = prm->triangulation_parameters.domain_size;

    // 6 lines: 4 near-edge + 2 interior horizontals.  Coordinates are
    // chosen on the level-1 vertex grid (spacing 0.09375 in the interior
    // [-0.5, 0.5]) so they remain vertices on every finer mesh:
    //   near-edge: |coord| = 0.46875 (one vertex inside x=±D=±0.5)
    //   interior:  y = 0.1875 (~0.2),  y = 0.375 (~0.4).
    (void)D;
    const double e  = 0.46875;
    const double y1 = 0.1875;
    const double y2 = 0.375;
    lines = {
      LineSpec{"near_edge_x_minus", /*axis*/ 1, /*fixed*/ -e},
      LineSpec{"near_edge_x_plus",  /*axis*/ 1, /*fixed*/ +e},
      LineSpec{"near_edge_y_minus", /*axis*/ 0, /*fixed*/ -e},
      LineSpec{"near_edge_y_plus",  /*axis*/ 0, /*fixed*/ +e},
      LineSpec{"horiz_y_0p1875",    /*axis*/ 0, /*fixed*/  y1},
      LineSpec{"horiz_y_0p375",     /*axis*/ 0, /*fixed*/  y2},
    };

    MPIVariableOrder<dim> coarse(prm);
    coarse.make_grid();
    coarse.setup_system();
    MPI_Comm mpi_comm = coarse.get_dof_handler().get_communicator();
    const unsigned int rank = Utilities::MPI::this_mpi_process(mpi_comm);

    line_points.resize(lines.size());
    for (std::size_t q = 0; q < lines.size(); ++q)
      {
        std::vector<double> coords = harvest_line_coords(coarse, lines[q], D);
        line_points[q].reserve(coords.size());
        for (double v : coords)
          {
            if (lines[q].axis == 0)
              line_points[q].emplace_back(v, lines[q].fixed);
            else
              line_points[q].emplace_back(lines[q].fixed, v);
          }
        if (rank == 0)
          std::cout << "  line " << q << " [" << lines[q].label
                    << "]  m=" << coords.size() << std::endl;
      }
    if (rank == 0)
      std::cout << "MultiLineCov: coarsest level=" << min_level
                << "  ndofs=" << coarse.get_dof_handler().n_dofs()
                << "  domain_size=" << D
                << "  line_refine=" << line_refine << std::endl;
  }

  // ----------------------------------------------------------
  // Step 2: per-level deterministic line covariances.
  // ----------------------------------------------------------
  std::vector<LevelResult> all_results;

  for (unsigned int l = min_level; l <= max_level; ++l)
    {
      auto prm = std::make_shared<TestParameters<dim>>();
      prm->initialize(RESOURCE_DIR "/tests/mpi_spde_square_test.prm",
                      RESOURCE_DIR "/tests/used_mpi_spde_square_line.prm");
      prm->triangulation_parameters.n_global_refinements =
        l + prm->triangulation_parameters.n_global_refinements;

      MPIVariableOrder<dim> problem(prm);
      MPI_Comm              mpi_comm = problem.get_mpi_communicator();
      const unsigned int    rank =
        Utilities::MPI::this_mpi_process(mpi_comm);

      if (rank == 0)
        std::cout << "\n=== Level " << l << " ===" << std::endl;
      problem.make_grid();
      problem.setup_system();
      problem.assemble_system();

      const auto    &dh    = problem.get_dof_handler();
      const auto     owned = problem.get_locally_owned_dofs();
      const unsigned int n = dh.n_dofs();

      if (rank == 0)
        std::cout << "  ndofs=" << n << std::endl;

      // Locate global DoF for every line vertex on every line.
      std::vector<std::vector<types::global_dof_index>> line_dofs(lines.size());
      for (std::size_t q = 0; q < lines.size(); ++q)
        {
          line_dofs[q] = find_dofs_at_points(problem, line_points[q], 1e-6);
          for (std::size_t k = 0; k < line_dofs[q].size(); ++k)
            AssertThrow(line_dofs[q][k] != numbers::invalid_dof_index,
                        ExcMessage("Line " + lines[q].label + " point " +
                                   std::to_string(k) +
                                   " not found at level " + std::to_string(l)));
        }

      // Interior mass matrix.
      TrilinosWrappers::SparseMatrix M_sparse;
      assemble_interior_mass_matrix_full(problem, M_sparse);

      // Total number of solves needed = sum of unique line DoFs.
      // Many lines may share corner vertices, so we deduplicate.
      std::map<types::global_dof_index, unsigned int> dof_to_idx;
      for (std::size_t q = 0; q < lines.size(); ++q)
        for (auto d : line_dofs[q])
          if (dof_to_idx.find(d) == dof_to_idx.end())
            {
              const unsigned int idx = dof_to_idx.size();
              dof_to_idx[d]          = idx;
            }
      const unsigned int M_total = dof_to_idx.size();
      if (rank == 0)
        std::cout << "  unique line DoFs to solve: " << M_total
                  << " (sum over lines = "
                  << [&]() {
                       std::size_t s = 0;
                       for (auto &v : line_dofs)
                         s += v.size();
                       return s;
                     }()
                  << ")" << std::endl;

      // Solve A z_k = e_{dof_k} for each unique line DoF; store Z, MZ as
      // distributed vectors.
      std::vector<TrilinosWrappers::MPI::Vector> Z_cols(M_total);
      std::vector<TrilinosWrappers::MPI::Vector> MZ_cols(M_total);
      for (unsigned int k = 0; k < M_total; ++k)
        {
          Z_cols[k].reinit(owned, mpi_comm);
          MZ_cols[k].reinit(owned, mpi_comm);
        }

      auto         &rhs         = problem.get_rhs();
      auto         &solution    = problem.get_solution();
      const auto   &constraints = problem.get_constraints();
      TrilinosWrappers::MPI::Vector Mz(owned, mpi_comm);

      auto t0 = std::chrono::steady_clock::now();
      double total_solve_time = 0.0;
      unsigned int done       = 0;
      for (const auto &kv : dof_to_idx)
        {
          const types::global_dof_index dof_k = kv.first;
          const unsigned int            idx   = kv.second;

          rhs = 0;
          if (owned.is_element(dof_k))
            rhs(dof_k) = 1.0;
          rhs.compress(VectorOperation::insert);
          constraints.set_zero(rhs);

          solution = 0;
          auto ts0 = std::chrono::steady_clock::now();
          problem.solve();
          auto ts1 = std::chrono::steady_clock::now();
          total_solve_time +=
            std::chrono::duration<double>(ts1 - ts0).count();

          M_sparse.vmult(Mz, solution);
          Z_cols[idx]  = solution;
          MZ_cols[idx] = Mz;

          ++done;
          if (rank == 0 && (done % 25 == 0 || done == M_total))
            std::cout << "    deterministic solve " << done << "/" << M_total
                      << "  cum_solve=" << total_solve_time << "s"
                      << std::endl;
        }
      auto t1 = std::chrono::steady_clock::now();
      if (rank == 0)
        std::cout << "  deterministic: " << M_total << " solves, total "
                  << std::chrono::duration<double>(t1 - t0).count() << "s"
                  << std::endl;

      // Build per-line C^q (m_q x m_q) via dot products on distributed vecs.
      LevelResult R;
      R.level = l;
      R.ndofs = n;
      R.per_line.resize(lines.size());
      for (std::size_t q = 0; q < lines.size(); ++q)
        {
          const unsigned int m = line_dofs[q].size();
          R.per_line[q].C.reinit(m, m);
          for (unsigned int i = 0; i < m; ++i)
            {
              const unsigned int ii = dof_to_idx[line_dofs[q][i]];
              for (unsigned int j = 0; j < m; ++j)
                {
                  const unsigned int jj = dof_to_idx[line_dofs[q][j]];
                  R.per_line[q].C(i, j) = Z_cols[ii] * MZ_cols[jj];
                }
            }
        }
      Z_cols.clear();
      MZ_cols.clear();
      all_results.push_back(std::move(R));
    }

  // ----------------------------------------------------------
  // Step 3: rates and output.
  // ----------------------------------------------------------
  const int rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  if (rank != 0)
    return;

  auto frob = [](const LAPACKFullMatrix<double> &A,
                 const LAPACKFullMatrix<double> &B) {
    const unsigned int m = A.m();
    double             s = 0.0;
    for (unsigned int i = 0; i < m; ++i)
      for (unsigned int j = 0; j < m; ++j)
        {
          const double d = A(i, j) - B(i, j);
          s += d * d;
        }
    return std::sqrt(s);
  };

  std::ofstream ofs(dat_path);
  ofs << "# Multi-line covariance self-convergence (deterministic)\n";
  ofs << "# Lines:";
  for (std::size_t q = 0; q < lines.size(); ++q)
    ofs << " [" << q << "]" << lines[q].label;
  ofs << "\n# columns: level ndofs ";
  for (std::size_t q = 0; q < lines.size(); ++q)
    ofs << " err_q" << q;
  ofs << " err_avg ";
  for (std::size_t q = 0; q < lines.size(); ++q)
    ofs << " rate_q" << q;
  ofs << " rate_avg\n";

  std::cout << "\n================ MultiLineCov self-convergence ================"
            << std::endl;

  // Pre-compute err_q for every consecutive pair.
  std::vector<std::vector<double>> err(all_results.size() - 1,
                                       std::vector<double>(lines.size(), 0.0));
  std::vector<double> err_avg(all_results.size() - 1, 0.0);
  for (std::size_t i = 1; i < all_results.size(); ++i)
    {
      double sum = 0.0;
      for (std::size_t q = 0; q < lines.size(); ++q)
        {
          err[i - 1][q] =
            frob(all_results[i].per_line[q].C, all_results[i - 1].per_line[q].C);
          sum += err[i - 1][q];
        }
      err_avg[i - 1] = sum / lines.size();
    }

  for (std::size_t i = 1; i < all_results.size(); ++i)
    {
      const auto &cur  = all_results[i];
      const auto &prev = all_results[i - 1];
      const double denom_n =
        0.5 * std::log(static_cast<double>(cur.ndofs) /
                       static_cast<double>(prev.ndofs));

      std::vector<double> rate(lines.size(), std::nan(""));
      double              rate_avg = std::nan("");
      if (i >= 2)
        {
          for (std::size_t q = 0; q < lines.size(); ++q)
            rate[q] = -std::log(err[i - 1][q] / err[i - 2][q]) / denom_n;
          rate_avg =
            -std::log(err_avg[i - 1] / err_avg[i - 2]) / denom_n;
        }

      std::cout << "\npair (" << prev.level << "," << cur.level
                << "): ndofs=" << cur.ndofs << std::endl;
      for (std::size_t q = 0; q < lines.size(); ++q)
        std::cout << "  [" << lines[q].label << "]  err=" << std::scientific
                  << std::setprecision(4) << err[i - 1][q]
                  << "  rate=" << std::fixed << std::setprecision(4)
                  << rate[q] << std::endl;
      std::cout << "  ----- average  err=" << std::scientific
                << std::setprecision(4) << err_avg[i - 1]
                << "  rate=" << std::fixed << std::setprecision(4)
                << rate_avg << std::endl;

      ofs << cur.level << " " << cur.ndofs;
      for (std::size_t q = 0; q < lines.size(); ++q)
        ofs << " " << std::scientific << std::setprecision(8) << err[i - 1][q];
      ofs << " " << err_avg[i - 1];
      for (std::size_t q = 0; q < lines.size(); ++q)
        ofs << " " << std::fixed << std::setprecision(6) << rate[q];
      ofs << " " << rate_avg << "\n";
    }
  ofs.close();
  std::cout << "\nMultiLineCov done. dat written to " << dat_path << std::endl;
}
