// Scalable TLR likelihood (Section 4, Algorithm 1).  See tlr_likelihood.h.

#include "FractionalVO/tlr_likelihood.h"

#include <deal.II/base/mpi.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/grid/grid_tools_cache.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <h2opus/core/h2opus_handle.h>
#include <h2opus/core/tlr/tlr_construct.h>
#include <h2opus/core/tlr/tlr_potrf.h>
#include <h2opus/core/tlr/tlr_struct.h>
#include <h2opus/distributed/distributed_h2opus_handle.h>
#include <h2opus/distributed/distributed_hgemv.h>
#include <h2opus/util/kdtree.h>

#include <gsl/gsl_sf_gamma.h>

#include "FractionalVO/variable_kernel.h"

#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mkl_service.h>
#include <omp.h>
#include <sched.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>

using namespace dealii;

namespace
{
  using Clock = std::chrono::steady_clock;
  using TLRMat = TTLR_Matrix<double, H2OPUS_HWTYPE_CPU>;

  double
  seconds_since(const Clock::time_point t0)
  {
    return std::chrono::duration<double>(Clock::now() - t0).count();
  }

  bool
  file_exists(const std::string &f)
  {
    struct stat st;
    return stat(f.c_str(), &st) == 0;
  }

  // Gaussian sketch columns [c0, c1) of tile `tile`: column c depends only on
  // (seed, tile, c), so adaptive augmentation keeps the earlier columns and
  // the assembled Q, hence the likelihood, is a deterministic function of the
  // parameters (fixed sketch seeds, Section 4).
  void
  fill_gaussian(double  *out,
                const int rows,
                const int c0,
                const int c1,
                const int tile,
                const unsigned long long seed)
  {
    for (int c = c0; c < c1; ++c)
      {
        std::mt19937_64 g(seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(tile + 1)) ^
                          (0xC2B2AE3D27D4EB4FULL * (unsigned long long)(c + 1)));
        std::normal_distribution<double> nd(0.0, 1.0);
        double *col = out + (size_t)rows * (c - c0);
        for (int r = 0; r < rows; ++r)
          col[r] = nd(g);
      }
  }

  // T = W Z^T with W (b x r, orthonormal columns) and Z (b x r).  Returns the
  // truncated SVD factors U = W Us S, V = Qz Vs (singular values <= eps are
  // dropped) and the resulting rank.
  int
  recompress_WZ(const int     b,
                const int     r,
                const double *W,
                const double *Z,
                const double  eps,
                std::vector<double> &U,
                std::vector<double> &V)
  {
    std::vector<double> Qz(Z, Z + (size_t)b * r), tau(r);
    LAPACKE_dgeqrf(LAPACK_COL_MAJOR, b, r, Qz.data(), b, tau.data());
    std::vector<double> M((size_t)r * r, 0.0); // M = Rz^T
    for (int j = 0; j < r; ++j)
      for (int i = 0; i <= j; ++i)
        M[j + (size_t)r * i] = Qz[i + (size_t)b * j];
    LAPACKE_dorgqr(LAPACK_COL_MAJOR, b, r, r, Qz.data(), b, tau.data());
    std::vector<double> S(r), Us((size_t)r * r), Vt((size_t)r * r);
    LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', r, r, M.data(), r, S.data(), Us.data(), r, Vt.data(), r);
    int k = 0;
    while (k < r && S[k] > eps)
      ++k;
    U.assign((size_t)b * k, 0.0);
    V.assign((size_t)b * k, 0.0);
    if (k == 0)
      return 0;
    std::vector<double> UsS((size_t)r * k), Vs((size_t)r * k);
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < r; ++i)
        {
          UsS[i + (size_t)r * j] = Us[i + (size_t)r * j] * S[j];
          Vs[i + (size_t)r * j]  = Vt[j + (size_t)r * i];
        }
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, k, r, 1.0, W, b, UsS.data(), r, 0.0, U.data(), b);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, k, r, 1.0, Qz.data(), b, Vs.data(), r, 0.0, V.data(), b);
    return k;
  }

  // Truncated SVD of a dense b x b tile (column-major): T ~ U V^T.
  int
  compress_dense(const int b, const double *T, const double eps, std::vector<double> &U, std::vector<double> &V)
  {
    std::vector<double> M(T, T + (size_t)b * b), S(b), Us((size_t)b * b), Vt((size_t)b * b);
    LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', b, b, M.data(), b, S.data(), Us.data(), b, Vt.data(), b);
    int k = 0;
    while (k < b && S[k] > eps)
      ++k;
    U.assign((size_t)b * k, 0.0);
    V.assign((size_t)b * k, 0.0);
    for (int j = 0; j < k; ++j)
      for (int i = 0; i < b; ++i)
        {
          U[i + (size_t)b * j] = Us[i + (size_t)b * j] * S[j];
          V[i + (size_t)b * j] = Vt[j + (size_t)b * i];
        }
    return k;
  }

  // Truncated SVD of a dense b x b tile (absolute truncation eps, as
  // compress_dense) by an adaptive randomized range finder: Gaussian test
  // matrix of k columns (fixed seed per tile), Q = orth(T Omega), SVD of Q^T T;
  // k is doubled while the rank found exceeds k - 8, dense SVD once 2k >= b.
  int
  compress_dense_rand(const int                b,
                      const double            *T,
                      const double             eps,
                      int                      k,
                      const int                tile,
                      const unsigned long long seed,
                      std::vector<double>     &U,
                      std::vector<double>     &V)
  {
    k = std::max(16, k);
    while (2 * k < b)
      {
        std::vector<double> Om((size_t)b * k), Y((size_t)b * k), tau(k);
        fill_gaussian(Om.data(), b, 0, k, tile, seed);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, k, b, 1.0, T, b, Om.data(), b, 0.0, Y.data(), b);
        LAPACKE_dgeqrf(LAPACK_COL_MAJOR, b, k, Y.data(), b, tau.data());
        LAPACKE_dorgqr(LAPACK_COL_MAJOR, b, k, k, Y.data(), b, tau.data());
        std::vector<double> B((size_t)k * b), S(k), Ub((size_t)k * k), Vt((size_t)k * b);
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, k, b, b, 1.0, Y.data(), b, T, b, 0.0, B.data(), k);
        LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', k, b, B.data(), k, S.data(), Ub.data(), k, Vt.data(), k);
        int r = 0;
        while (r < k && S[r] > eps)
          ++r;
        if (r > k - 8)
          {
            k *= 2;
            continue;
          }
        U.assign((size_t)b * r, 0.0);
        V.assign((size_t)b * r, 0.0);
        if (r == 0)
          return 0;
        std::vector<double> UbS((size_t)k * r);
        for (int c = 0; c < r; ++c)
          for (int a = 0; a < k; ++a)
            UbS[a + (size_t)k * c] = Ub[a + (size_t)k * c] * S[c];
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, r, k, 1.0, Y.data(), b, UbS.data(), k, 0.0,
                    U.data(), b);
        for (int c = 0; c < r; ++c)
          for (int a = 0; a < b; ++a)
            V[a + (size_t)b * c] = Vt[c + (size_t)k * a];
        return r;
      }
    return compress_dense(b, T, eps, U, V);
  }

  struct PointSet : public H2OpusDataSet<double>
  {
    const double *c  = nullptr;
    int           np = 0;
    int           getDimension() const override { return 2; }
    size_t        getDataSetSize() const override { return (size_t)np; }
    double        getDataPoint(size_t i, int d) const override { return c[2 * i + d]; }
  };

  // Out = S In for the symmetric dense S (n x n, column-major) and a few
  // right-hand sides: output rows [r0, r1) = S(:, r0:r1)^T In, one contiguous
  // column block of S per thread (S is streamed once; a multithreaded GEMM
  // with only ncol ~ 50 columns may partition the columns and re-read S).
  void
  sym_dense_product(const double *S, const int n, const double *In, const int ncol, double *Out)
  {
#pragma omp parallel
    {
      mkl_set_num_threads_local(1);
      const int nt = omp_get_num_threads(), t = omp_get_thread_num();
      const int r0 = (int)((long)n * t / nt), r1 = (int)((long)n * (t + 1) / nt);
      if (r1 > r0)
        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r1 - r0, ncol, n, 1.0, S + (size_t)n * r0, n, In, n,
                    0.0, Out + r0, n);
      mkl_set_num_threads_local(0);
    }
  }

  std::map<std::string, std::string>
  read_keyvalue(const std::string &f)
  {
    std::map<std::string, std::string> kv;
    std::ifstream                      in(f);
    std::string                        line;
    while (std::getline(in, line))
      {
        std::istringstream ss(line);
        std::string        k, v;
        if (ss >> k >> v)
          kv[k] = v;
      }
    return kv;
  }
} // namespace


template <int dim>
TLRLikelihood<dim>::TLRLikelihood(const std::shared_ptr<TestParameters<dim>> prm,
                                  const TLRLikelihoodSettings               &s)
  : MPIVariableOrder<dim>(prm)
  , settings(s)
  , comm(MPI_COMM_WORLD)
{
  rank    = Utilities::MPI::this_mpi_process(comm);
  n_ranks = Utilities::MPI::n_mpi_processes(comm);
  // no H2 norm estimates (power iterations) in the H2 routes
  this->compute_hmatrix_norms = false;
  AssertThrow(settings.assembly == "direct" || settings.assembly == "h2" || settings.assembly == "h2dense",
              ExcMessage("--assembly must be direct, h2 or h2dense"));
  tlr_route = (settings.assembly == "h2");
  AssertThrow(!tlr_route || settings.potrf_engine == "own",
              ExcMessage("--assembly=h2 (TLR(A) by tiles) needs --engine=own"));
}


template <int dim>
TLRLikelihood<dim>::~TLRLikelihood()
{
  if (h2opus_tlr_handle)
    h2opusDestroyHandle(static_cast<h2opusHandle_t>(h2opus_tlr_handle));
}


template <int dim>
void
TLRLikelihood<dim>::set_threads_mpi_phase()
{
  omp_set_num_threads(1);
  mkl_set_num_threads(1);
  mkl_domain_set_num_threads(1, MKL_DOMAIN_BLAS);
}


template <int dim>
void
TLRLikelihood<dim>::set_threads_tlr_phase()
{
  // Threads of the TLR phases: --threads, else the CPUs of the Slurm
  // allocation on this node, else the CPUs in the affinity mask.  (On some
  // clusters omp_get_num_procs() can report the whole node, which oversubscribes MKL.)
  static int T = 0;
  if (T == 0)
    {
      if (settings.tlr_threads > 0)
        T = settings.tlr_threads;
      else if (const char *e = std::getenv("SLURM_CPUS_ON_NODE"))
        T = std::max(1, std::atoi(e));
      else
        {
          cpu_set_t cs;
          T = (sched_getaffinity(0, sizeof(cs), &cs) == 0) ? CPU_COUNT(&cs) : 1;
        }
      if (rank == 0)
        {
          std::cout << "[tlr] threads for the TLR phases: " << T << " (omp_get_num_procs = " << omp_get_num_procs()
                    << ")" << std::endl;
          // BLAS sanity check: a reference CBLAS (e.g. GSL's libgslcblas linked
          // through deal.II) shadowing MKL's cblas_* makes everything ~100x slower.
          omp_set_num_threads(T);
          mkl_set_num_threads(T);
          mkl_domain_set_num_threads(T, MKL_DOMAIN_BLAS);
          const int           n = 2000;
          std::vector<double> X((size_t)n * n, 1.0), Y((size_t)n * n, 0.5), Z((size_t)n * n, 0.0);
          const auto          tb = Clock::now();
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, X.data(), n, Y.data(), n, 0.0,
                      Z.data(), n);
          const double gf = 2.0 * n * n * (double)n / seconds_since(tb) / 1e9;
          std::cout << "[tlr] cblas_dgemm check: " << gf << " GFLOP/s"
                    << (gf < 50 ? "  WARNING: slow BLAS -- is MKL preloaded (LD_PRELOAD)?" : "") << std::endl;
        }
    }
  omp_set_num_threads(T);
  mkl_set_num_threads(T);
  // H2OPUS's batched BLAS (H2OPUS_BEGIN/END_BATCH_BLAS, used by the
  // distributed H2 products of the --assembly=h2 route) restores the BLAS
  // domain to the thread count of the MPI phase (1) as an explicit domain
  // setting, which overrides mkl_set_num_threads: set the domain as well.
  mkl_domain_set_num_threads(T, MKL_DOMAIN_BLAS);
  if (h2opus_tlr_handle)
    static_cast<h2opusHandle_t>(h2opus_tlr_handle)->getMainStream()->setMaxOmpThreads(T);
}


template <int dim>
void
TLRLikelihood<dim>::polite_bcast(double *buf, const int count)
{
  // Non-root ranks sleep while rank 0 does the (multithreaded) TLR work, so
  // that the cores are free for its threads.
  MPI_Request req;
  MPI_Ibcast(buf, count, MPI_DOUBLE, 0, comm, &req);
  int flag = 0;
  while (true)
    {
      MPI_Test(&req, &flag, MPI_STATUS_IGNORE);
      if (flag)
        break;
      usleep(2000);
    }
}


// ----------------------------------------------------------------------------
// Setup: grid, DoFs, free set, tile ordering, lumped mass, observations.
// ----------------------------------------------------------------------------
template <int dim>
void
TLRLikelihood<dim>::initialize()
{
  const auto t0 = Clock::now();
  set_threads_mpi_phase();
  this->make_grid();
  this->setup_system();
  N = this->dof_handler.n_dofs();

  // Free DoFs.  The constraint status is authoritative on the owner only.
  {
    std::vector<types::global_dof_index> local_con;
    for (const auto i : this->locally_owned_dofs)
      if (this->far_field_constraints.is_constrained(i))
        local_con.push_back(i);
    const auto        all_con = Utilities::MPI::all_gather(comm, local_con);
    std::vector<char> is_con(N, 0);
    for (const auto &chunk : all_con)
      for (const auto i : chunk)
        is_con[i] = 1;
    free_index_of_dof.assign(N, -1);
    free_dofs.clear();
    for (unsigned int i = 0; i < N; ++i)
      if (!is_con[i])
        {
          free_index_of_dof[i] = (int)free_dofs.size();
          free_dofs.push_back(i);
        }
    Nf = free_dofs.size();
  }

  // Lumped interior mass (row sums of the P1 mass on the interior cells).
  {
    std::vector<double> m_local(N, 0.0);
    FEValues<dim>       fev(this->mapping, this->fe, this->quadrature_formula, update_values | update_JxW_values);
    std::vector<types::global_dof_index> idx(this->fe.dofs_per_cell);
    for (const auto &cell : this->dof_handler.active_cell_iterators())
      if (cell->is_locally_owned() && cell->material_id() != 1)
        {
          fev.reinit(cell);
          cell->get_dof_indices(idx);
          for (unsigned int q = 0; q < this->quadrature_formula.size(); ++q)
            for (unsigned int i = 0; i < this->fe.dofs_per_cell; ++i)
              m_local[idx[i]] += fev.shape_value(i, q) * fev.JxW(q);
        }
    m_lumped.assign(N, 0.0);
    Utilities::MPI::sum(m_local, comm, m_lumped);
  }

  // Coordinates of all DoFs (owners contribute).
  std::vector<double> xy(2 * (size_t)N, 0.0);
  {
    std::map<types::global_dof_index, Point<dim>> sp;
    DoFTools::map_dofs_to_support_points(this->mapping, this->dof_handler, sp);
    std::vector<double> loc(2 * (size_t)N, 0.0);
    for (const auto i : this->locally_owned_dofs)
      {
        const auto it = sp.find(i);
        if (it != sp.end())
          {
            loc[2 * i]     = it->second[0];
            loc[2 * i + 1] = it->second[1];
          }
      }
    Utilities::MPI::sum(loc, comm, xy);
  }

  // Tile ordering: KD-tree of the free DoFs (the same clustering idea as the
  // H2 matrix), padded with decoupled dummy points to a multiple of b.  Every
  // rank builds the same tree.
  b  = std::min<int>(settings.tile_size, std::max<int>(16, (int)Nf));
  nb = ((int)Nf + b - 1) / b;
  Np = nb * b;
  {
    std::vector<double> pc(2 * (size_t)Np);
    for (unsigned int f = 0; f < Nf; ++f)
      {
        pc[2 * f]     = xy[2 * free_dofs[f]];
        pc[2 * f + 1] = xy[2 * free_dofs[f] + 1];
      }
    for (int c = Nf; c < Np; ++c)
      {
        pc[2 * c]     = 1.0e6 + 1.0e3 * c;
        pc[2 * c + 1] = 1.0e6 + 1.0e3 * c;
      }
    PointSet ps;
    ps.c  = pc.data();
    ps.np = Np;
    TH2OpusKDTree<double, H2OPUS_HWTYPE_CPU> kd(&ps, b);
    kd.buildKDtreeMedianUniformSplit();
    const int *imap = kd.getIndexMap();
    free_of_pos.assign(Np, -1);
    pos_of_free.assign(Nf, -1);
    for (int p = 0; p < Np; ++p)
      if (imap[p] < (int)Nf)
        {
          free_of_pos[p]       = imap[p];
          pos_of_free[imap[p]] = p;
        }
    for (unsigned int f = 0; f < Nf; ++f)
      AssertThrow(pos_of_free[f] >= 0, ExcMessage("KD tile ordering lost a DoF"));
  }

  // Lumped mass in tile order (dummies: 1).
  minv.assign(Np, 1.0);
  sum_log_m = 0;
  for (int p = 0; p < Np; ++p)
    if (free_of_pos[p] >= 0)
      {
        const double m = m_lumped[free_dofs[free_of_pos[p]]];
        AssertThrow(m > 0, ExcMessage("free DoF with zero lumped mass"));
        minv[p] = 1.0 / m;
        sum_log_m += std::log(m);
      }

  locate_observations();
  build_cell_cache();

  if (rank == 0)
    {
      h2opusHandle_t h;
      h2opusCreateHandle(&h);
      h2opus_tlr_handle = h;
      std::cout << "[tlr] N = " << N << "  free N_f = " << Nf << "  tile b = " << b << "  tiles = " << nb
                << "  padded = " << Np << "  n_o = " << n_o << "  regions:";
      for (size_t r = 0; r < n_reg.size(); ++r)
        std::cout << " " << n_reg[r];
      std::cout << "  n_r = " << n_r << "  setup " << seconds_since(t0) << " s" << std::endl;
    }
}


// Observation operator H (P1 basis at the observation coordinates), the land /
// water region of each observation, the data, and the sufficient statistics
// P_r = H_r^T H_r (sparse), G_r = H_r^T y_k per region r and ||y_k||^2, all in
// tile order on rank 0.
template <int dim>
void
TLRLikelihood<dim>::locate_observations()
{
  std::string cfile = settings.obs_coords_file;
  std::string rfile = settings.obs_replicates_file;
  auto        prm   = this->get_parameters();
  if (cfile.empty())
    cfile = prm->covariance_parameters.observation_coords_file;
  if (rfile.empty())
    rfile = prm->covariance_parameters.observation_replicates_file;
  AssertThrow(!cfile.empty() && !rfile.empty(),
              ExcMessage("observation coordinates and replicates files are required"));

  std::vector<double> flat_xy;
  if (rank == 0)
    {
      std::ifstream in(cfile);
      AssertThrow(in, ExcMessage("cannot open " + cfile));
      std::string line;
      while (std::getline(in, line))
        {
          if (line.empty() || line[0] == '#')
            continue;
          std::istringstream ss(line);
          double             x, y;
          if (ss >> x >> y)
            {
              flat_xy.push_back(x);
              flat_xy.push_back(y);
            }
        }
    }
  flat_xy                = Utilities::MPI::broadcast(comm, flat_xy, 0);
  const unsigned int n_raw = flat_xy.size() / 2;

  // Each point is owned by the lowest rank whose locally owned, interior cell
  // contains it.
  GridTools::Cache<dim> cache(this->triangulation, this->mapping);
  const int             big = std::numeric_limits<int>::max();
  std::vector<int>      owner(n_raw, big);
  std::vector<std::vector<std::pair<types::global_dof_index, double>>> rows(n_raw);
  std::vector<unsigned int>            ui(n_raw, 0);
  std::vector<types::global_dof_index> cell_dofs(this->fe.dofs_per_cell);
  typename Triangulation<dim>::active_cell_iterator hint = this->triangulation.begin_active();
  for (unsigned int r = 0; r < n_raw; ++r)
    {
      Point<dim> x(flat_xy[2 * r], flat_xy[2 * r + 1]);
      try
        {
          const auto res = GridTools::find_active_cell_around_point(cache, x, hint);
          const auto cell = res.first;
          if (cell == this->triangulation.end() || !cell->is_locally_owned() || cell->material_id() == 1)
            continue;
          hint = cell;
          typename DoFHandler<dim>::active_cell_iterator dcell(&this->triangulation,
                                                              cell->level(),
                                                              cell->index(),
                                                              &this->dof_handler);
          dcell->get_dof_indices(cell_dofs);
          for (unsigned int i = 0; i < this->fe.dofs_per_cell; ++i)
            {
              const double w = this->fe.shape_value(i, res.second);
              if (std::abs(w) > 1e-14 && free_index_of_dof[cell_dofs[i]] >= 0)
                rows[r].emplace_back(cell_dofs[i], w);
            }
          if (!rows[r].empty())
            {
              owner[r] = (int)rank;
              ui[r]    = cell->user_index();
            }
        }
      catch (...)
        {
        }
    }
  Utilities::MPI::min(owner, comm, owner);

  std::vector<double> send;
  for (unsigned int r = 0; r < n_raw; ++r)
    if (owner[r] == (int)rank)
      {
        send.push_back(r);
        send.push_back(ui[r]);
        send.push_back(rows[r].size());
        for (const auto &e : rows[r])
          {
            send.push_back(e.first);
            send.push_back(e.second);
          }
      }
  const auto gathered = Utilities::MPI::gather(comm, send, 0);

  n_o = 0;
  if (rank == 0)
    {
      std::vector<std::vector<std::pair<int, double>>> Hrow(n_raw); // tile positions
      std::vector<int>                                 region(n_raw, -1); // region index
      std::vector<char>                                kept(n_raw, 0);
      for (const auto &chunk : gathered)
        {
          size_t p = 0;
          while (p < chunk.size())
            {
              const unsigned int r   = (unsigned int)(chunk[p++] + 0.5);
              const unsigned int u   = (unsigned int)(chunk[p++] + 0.5);
              const unsigned int cnt = (unsigned int)(chunk[p++] + 0.5);
              for (unsigned int c = 0; c < cnt; ++c)
                {
                  const auto g = (types::global_dof_index)(chunk[p++] + 0.5);
                  const double w = chunk[p++];
                  Hrow[r].emplace_back(pos_of_free[free_index_of_dof[g]], w);
                }
              kept[r] = 1;
              for (size_t g = 0; g < settings.regions.size(); ++g)
                if (std::find(settings.regions[g].begin(), settings.regions[g].end(), u) !=
                    settings.regions[g].end())
                  region[r] = (int)g;
              AssertThrow(region[r] >= 0,
                          ExcMessage("observation in a cell of unknown region " + std::to_string(u)));
            }
        }

      // Replicates: one row per raw coordinate line.
      std::vector<std::vector<double>> raw;
      {
        std::ifstream in(rfile);
        AssertThrow(in, ExcMessage("cannot open " + rfile));
        std::string line;
        while (std::getline(in, line))
          {
            if (line.empty() || line[0] == '#')
              continue;
            std::istringstream  ss(line);
            std::vector<double> row;
            double              v;
            while (ss >> v)
              row.push_back(v);
            if (!row.empty())
              raw.push_back(std::move(row));
          }
      }
      AssertThrow(raw.size() == n_raw,
                  ExcMessage("replicate rows (" + std::to_string(raw.size()) + ") != coordinates (" +
                             std::to_string(n_raw) + ")"));
      n_r = raw[0].size();

      const size_t R = settings.regions.size();
      G.assign(R, std::vector<double>((size_t)Np * n_r, 0.0));
      yy.assign(n_r, 0.0);
      n_reg.assign(R, 0);
      std::vector<std::pair<long long, double>> trip; // key = p*Np + q
      std::vector<int>                          trip_reg;
      obs_H.clear();
      obs_reg.clear();
      obs_raw.clear();
      yy_reg.assign(R, std::vector<double>(n_r, 0.0));
      for (unsigned int r = 0; r < n_raw; ++r)
        if (kept[r])
          {
            ++n_o;
            const int g = region[r];
            n_reg[g]++;
            obs_H.push_back(Hrow[r]);
            obs_reg.push_back(g);
            obs_raw.push_back((int)r);
            for (unsigned int k = 0; k < n_r; ++k)
              {
                const double y = raw[r][k];
                yy[k] += y * y;
                yy_reg[g][k] += y * y;
                for (const auto &e : Hrow[r])
                  G[g][(size_t)e.first + (size_t)Np * k] += e.second * y;
              }
            for (const auto &e1 : Hrow[r])
              for (const auto &e2 : Hrow[r])
                {
                  trip.emplace_back((long long)e1.first * Np + e2.first, e1.second * e2.second);
                  trip_reg.push_back(g);
                }
          }

      // CSR with the union pattern of the P_r.
      std::map<long long, std::vector<double>> P;
      for (size_t t = 0; t < trip.size(); ++t)
        {
          auto &v = P[trip[t].first];
          if (v.empty())
            v.assign(R, 0.0);
          v[trip_reg[t]] += trip[t].second;
        }
      P_rowptr.assign(Np + 1, 0);
      P_col.clear();
      P_val.assign(R, std::vector<double>());
      for (const auto &e : P)
        P_rowptr[e.first / Np + 1]++;
      for (int p = 0; p < Np; ++p)
        P_rowptr[p + 1] += P_rowptr[p];
      for (const auto &e : P) // map is sorted by (row, col)
        {
          P_col.push_back((int)(e.first % Np));
          for (size_t g = 0; g < R; ++g)
            P_val[g].push_back(e.second[g]);
        }
      // located data (column-major n_o x n_r) and the CSR entries of P per observation
      obs_y.assign((size_t)n_o * n_r, 0.0);
      for (size_t i = 0; i < obs_raw.size(); ++i)
        for (unsigned int k = 0; k < n_r; ++k)
          obs_y[i + (size_t)n_o * k] = raw[obs_raw[i]][k];
      obs_pk.assign(n_o, {});
      for (size_t i = 0; i < obs_H.size(); ++i)
        for (const auto &e1 : obs_H[i])
          for (const auto &e2 : obs_H[i])
            {
              const int  p   = e1.first;
              const auto beg = P_col.begin() + P_rowptr[p], end = P_col.begin() + P_rowptr[p + 1];
              const auto it  = std::lower_bound(beg, end, e2.first);
              AssertThrow(it != end && *it == e2.first, ExcMessage("P pattern lookup failed"));
              obs_pk[i].emplace_back((int)(it - P_col.begin()), e1.second * e2.second);
            }
      obs_sd.assign(n_o, 1.0);
      std::cout << "[tlr] observations: " << n_o << " of " << n_raw << " located in the interior domain; "
                << "P has " << P_col.size() << " nonzeros" << std::endl;
    }
  n_o     = Utilities::MPI::broadcast(comm, n_o, 0);
  n_r     = Utilities::MPI::broadcast(comm, n_r, 0);
  n_reg   = Utilities::MPI::broadcast(comm, n_reg, 0);
}


// Map the local rows of the distributed H2 matrix to tile positions.  The
// basis-tree index map depends only on the vertex KD-tree, not on theta.
template <int dim>
void
TLRLikelihood<dim>::build_h2_maps()
{
  const auto &imap = this->hmatrix.basis_tree.basis_branch.index_map;
  const int   nl   = imap.size();
  h2_row_pos.assign(nl, -1);
  local_row_of_pos.assign(Np, -1);
  std::vector<int> my_pos;
  for (int i = 0; i < nl; ++i)
    {
      // H2 point -> vertex -> DoF; the region-aware coupling has one point per
      // piece (vertex, region), so a position may have several rows (summed)
      const auto dof = this->v_to_d_map.at(this->hmatrix_point_vertex[imap[i]]);
      const int  f   = free_index_of_dof[dof];
      if (f >= 0)
        {
          const int p      = pos_of_free[f];
          h2_row_pos[i]    = p;
          local_row_of_pos[p] = i;
          my_pos.push_back(p);
        }
    }
  rank_row_pos = Utilities::MPI::gather(comm, my_pos, 0);
  if (rank == 0)
    {
      std::vector<int> seen(Np, 0);
      for (const auto &v : rank_row_pos)
        for (const int p : v)
          seen[p]++;
      int bad = 0, split = 0;
      for (int p = 0; p < Np; ++p)
        {
          if (free_of_pos[p] >= 0 && seen[p] < 1)
            ++bad;
          split += (seen[p] > 1);
        }
      AssertThrow(bad == 0, ExcMessage("H2 rows do not cover the free DoFs (" + std::to_string(bad) + " missing)"));
      std::cout << "[tlr] H2 coupling rows: " << nl << " local on rank 0, " << split
                << " free DoFs with several region pieces" << std::endl;
    }
  h2_maps_ready = true;
}


// Dense A_ff (tile order) on rank 0: the sparse near/far-field parts plus
// -2 x (H2 coupling) applied to the identity in batches of columns with the
// multi-vector distributed H2 product.
template <int dim>
void
TLRLikelihood<dim>::extract_dense_A()
{
  const size_t NP = Np;

  // Sparse part (near field, far-field mass, complement) as tile-order triplets.
  std::vector<double> trip;
  auto add_matrix = [&](const TrilinosWrappers::SparseMatrix &M) {
    if (M.m() == 0)
      return;
    for (const auto i : this->locally_owned_dofs)
      {
        const int fi = free_index_of_dof[i];
        if (fi < 0)
          continue;
        for (auto it = M.begin(i); it != M.end(i); ++it)
          {
            const int fj = free_index_of_dof[it->column()];
            if (fj < 0)
              continue;
            trip.push_back(pos_of_free[fi]);
            trip.push_back(pos_of_free[fj]);
            trip.push_back(it->value());
          }
      }
  };
  add_matrix(this->near_field_matrix);
  add_matrix(this->far_field_matrix);
  if (this->get_parameters()->triangulation_parameters.nonlocal_boundary_condition == false)
    add_matrix(this->complement_matrix);
  const auto trips = Utilities::MPI::gather(comm, trip, 0);

  if (rank == 0)
    A_t.assign(NP * NP, 0.0);

  const int        nl = h2_row_pos.size();
  std::vector<int> my_rows;
  for (int i = 0; i < nl; ++i)
    if (h2_row_pos[i] >= 0)
      my_rows.push_back(i);
  const int        nmine = my_rows.size();
  std::vector<int> counts(n_ranks, 0), displs(n_ranks, 0);
  if (rank == 0 && settings.assembly == "h2dense")
    for (unsigned int r = 0; r < n_ranks; ++r)
      counts[r] = rank_row_pos[r].size();

  if (settings.assembly == "h2dense")
  {
  distributedH2OpusHandle_t handle;
  h2opusCreateDistributedHandle(&handle);
  const int           nvmax = std::max(1, settings.batch_columns);
  std::vector<double> X, Y, sendbuf, recvbuf;
  for (int c0 = 0; c0 < Np; c0 += nvmax)
    {
      const int nv = std::min(nvmax, Np - c0);
      X.assign((size_t)nl * nv, 0.0);
      Y.assign((size_t)nl * nv, 0.0);
      // unit vector of position c0 + c on all local rows of that position
      for (int i = 0; i < nl; ++i)
        {
          const int p = h2_row_pos[i];
          if (p >= c0 && p < c0 + nv)
            X[i + (size_t)nl * (p - c0)] = 1.0;
        }
      distributed_hgemv(1.0, this->hmatrix, X.data(), nl, 0.0, Y.data(), nl, nv, handle);

      sendbuf.resize((size_t)nmine * nv);
      for (int c = 0; c < nv; ++c)
        for (int q = 0; q < nmine; ++q)
          sendbuf[q + (size_t)nmine * c] = Y[my_rows[q] + (size_t)nl * c];
      std::vector<int> rc(n_ranks, 0), rd(n_ranks, 0);
      if (rank == 0)
        {
          int off = 0;
          for (unsigned int r = 0; r < n_ranks; ++r)
            {
              rc[r] = counts[r] * nv;
              rd[r] = off;
              off += rc[r];
            }
          recvbuf.resize(off);
        }
      MPI_Gatherv(sendbuf.data(), nmine * nv, MPI_DOUBLE, recvbuf.data(), rc.data(), rd.data(), MPI_DOUBLE, 0,
                  comm);
      if (rank == 0)
        {
#pragma omp parallel for schedule(static) num_threads(16)
          for (int c = 0; c < nv; ++c)
            {
              double *col = &A_t[NP * (size_t)(c0 + c)];
              for (unsigned int r = 0; r < n_ranks; ++r)
                {
                  const auto   &rp  = rank_row_pos[r];
                  const double *src = &recvbuf[rd[r] + (size_t)c * rp.size()];
                  for (size_t q = 0; q < rp.size(); ++q)
                    col[rp[q]] += -2.0 * src[q];
                }
            }
        }
    }
  h2opusDestroyDistributedHandle(handle);
  }

  if (rank == 0)
    {
      if (settings.assembly == "direct")
        {
          set_threads_tlr_phase();
          direct_far_field_K();
        }
      for (const auto &t : trips)
        for (size_t k = 0; k + 2 < t.size(); k += 3)
          A_t[(size_t)(t[k] + 0.5) + NP * (size_t)(t[k + 1] + 0.5)] += t[k + 2];
      for (int p = 0; p < Np; ++p)
        if (free_of_pos[p] < 0)
          A_t[p + NP * p] = 1.0;

      // Symmetrize (the H2 product is symmetric up to round-off) blockwise.
      double     asym = 0, amax = 0;
      const int  B    = 64;
      const int  nbb  = (Np + B - 1) / B;
#pragma omp parallel for schedule(dynamic) reduction(max : asym, amax)
      for (int jb = 0; jb < nbb; ++jb)
        for (int ib = jb; ib < nbb; ++ib)
          for (int j = jb * B; j < std::min(Np, (jb + 1) * B); ++j)
            for (int i = std::max(ib * B, j); i < std::min(Np, (ib + 1) * B); ++i)
              {
                double &lij = A_t[i + NP * j];
                double &uji = A_t[j + NP * i];
                asym        = std::max(asym, std::abs(lij - uji));
                amax        = std::max(amax, std::abs(lij));
                const double v = 0.5 * (lij + uji);
                lij            = v;
                uji            = v;
              }
      std::cout << "[tlr] dense A_ff extracted: max|A-A^T| = " << asym << "  max|A| = " << amax << std::endl;
    }
}


// TLR(A~), A~ = diag(sA) A diag(sA) with sA = diag(A)^{-1/2}, compressed from
// the exact tiles, factored with the TLR Cholesky:  log det A.
template <int dim>
void
TLRLikelihood<dim>::factor_tlr_A()
{
  const auto   t0 = Clock::now();
  const size_t NP = Np;
  std::vector<double> sA(Np);
  double              sum_log_diag = 0;
  if (tlr_route)
    {
      // TLR(A~) of build_tlr_A(): the same Jacobi scaling, from its diagonal
      for (int p = 0; p < Np; ++p)
        sA[p] = 1.0 / dA[p];
      sum_log_diag = sum_log_diagA;
    }
  else
  for (int p = 0; p < Np; ++p)
    {
      const double d = A_t[p + NP * p];
      AssertThrow(d > 0, ExcMessage("non-positive diagonal entry of A"));
      sA[p] = 1.0 / std::sqrt(d);
      if (free_of_pos[p] >= 0)
        sum_log_diag += std::log(d);
    }
  AssertThrow(!tlr_route || settings.potrf_engine == "own", ExcMessage("--assembly=h2 needs --engine=own"));
  if (settings.potrf_engine == "own")
    {
      // Own TLR Cholesky directly from the exact (dense) tiles of A~, or from
      // the tiles of TLR(A~) (h2 route).
      TLRChol::FillColumn fillA;
      if (tlr_route)
        fillA = [&](const int j, double *T, const int ldT, double *D) {
          std::copy(At.D[j].begin(), At.D[j].end(), D);
#pragma omp parallel
          {
            mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
            for (int i = j + 1; i < nb; ++i)
              {
                const size_t id = (size_t)i + (size_t)nb * j;
                double      *Ti = T + (size_t)(i - j - 1) * b;
                const int    r  = At.R[id];
                if (r > 0)
                  cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, r, 1.0, At.U[id].data(), b,
                              At.V[id].data(), b, 0.0, Ti, ldT);
                else
                  for (int c = 0; c < b; ++c)
                    std::fill(Ti + (size_t)ldT * c, Ti + (size_t)ldT * c + b, 0.0);
              }
            mkl_set_num_threads_local(0);
          }
        };
      else
      fillA = [&](const int j, double *T, const int ldT, double *D) {
#pragma omp parallel for schedule(static)
        for (int c = 0; c < b; ++c)
          {
            const size_t  col = (size_t)j * b + c;
            const double  sc  = sA[col];
            const double *src = &A_t[NP * col];
            for (int r = 0; r < b; ++r)
              D[r + (size_t)b * c] = sA[(size_t)j * b + r] * src[(size_t)j * b + r] * sc;
            double *dst = T + (size_t)ldT * c;
            for (int r = (j + 1) * b; r < Np; ++r)
              dst[r - (j + 1) * b] = sA[r] * src[r] * sc;
          }
      };
      info.sec_tlrA = seconds_since(t0);
      const bool use_guess = (a_ranks.size() == (size_t)nb * nb);
      const auto guessA    = [&](const int i, const int j) { return use_guess ? a_ranks[(size_t)i + (size_t)nb * j] : -1; };
      auto F = TLRChol::factorize(nb, b, fillA, settings.eps_potrf, guessA);
      // A~ can be ill conditioned (fine meshes, small kappa, s near 1), and the
      // compression of the Schur complements at eps_potrf can then make a
      // diagonal block indefinite: refactor with a tighter tolerance.
      for (double eps = 1e-2 * settings.eps_potrf; !F.ok && eps >= 1e-14; eps *= 1e-2)
        {
          std::cout << "[tlr] TLR Cholesky of A failed (block " << F.failed_block << "), retrying with eps " << eps
                    << std::endl;
          F = TLRChol::factorize(nb, b, fillA, eps);
        }
      a_ranks = F.R;
      AssertThrow(F.ok, ExcMessage("TLR Cholesky of A failed (block " + std::to_string(F.failed_block) + ")"));
      logdetA          = F.logdet + sum_log_diag;
      info.logdetA     = logdetA;
      info.sec_potrfA  = F.sec_total;
      info.rank_mean_A = F.rank_mean;
      info.rank_max_A  = F.rank_max;
      info.mem_tlrA_gb = F.mem_gb;
      std::cout << "[tlr] own TLR Cholesky of A (eps " << settings.eps_potrf << "): " << F.sec_total
                << " s (fill " << F.sec_fill << ", update " << F.sec_update << ", compress " << F.sec_compress
                << "), factor rank mean " << F.rank_mean << " max " << F.rank_max << ", " << F.mem_gb << " GB"
                << std::endl;
      for (const auto &st : settings.potrf_sweep)
        {
          const auto F2 = TLRChol::factorize(nb, b, fillA, st.first);
          std::cout << "[tlr] potrf sweep A (own): eps " << st.first << "  time " << F2.sec_total << " s  rank mean "
                    << F2.rank_mean << " max " << F2.rank_max << "  log det A " << std::setprecision(14)
                    << (F2.ok ? F2.logdet + sum_log_diag : std::numeric_limits<double>::quiet_NaN())
                    << "  diff " << (F2.logdet + sum_log_diag) - logdetA << std::endl;
        }
    }
  else
    {
    auto  h      = static_cast<h2opusHandle_t>(h2opus_tlr_handle);
    auto  stream = h->getMainStream();
    std::vector<int> ident(Np);
    std::iota(ident.begin(), ident.end(), 0);
    TLRMat T(Np, H2OpusTLR_Symmetric, b, ident.data(), H2OpusTLRTile, stream);
    T.max_rank = b;
    struct Gen
    {
      const double *A;
      const double *s;
      size_t        NP;
      double        operator()(int i, int j) const { return s[i] * A[(size_t)i + NP * (size_t)j] * s[j]; }
    } gen{A_t.data(), sA.data(), NP};
    construct_tlr_matrix<double, Gen, H2OPUS_HWTYPE_CPU>(T, gen, settings.eps_A, stream);
    info.sec_tlrA = seconds_since(t0);
    {
      double s = 0, mx = 0, mem = (double)nb * b * b;
      long   cnt = 0;
      for (int j = 0; j < nb; ++j)
        for (int i = j + 1; i < nb; ++i)
          {
            const int r = T.block_ranks[i + nb * j];
            s += r;
            mx = std::max<double>(mx, r);
            mem += 2.0 * b * r;
            ++cnt;
          }
      info.rank_mean_A = cnt ? s / cnt : 0;
      info.rank_max_A  = mx;
      info.mem_tlrA_gb = mem * 8 / 1e9;
    }
    for (const auto &st : settings.potrf_sweep)
      {
        const auto ts = Clock::now();
        TLRMat     T2(Np, H2OpusTLR_Symmetric, b, ident.data(), H2OpusTLRTile, stream);
        T2.max_rank = b;
        construct_tlr_matrix<double, Gen, H2OPUS_HWTYPE_CPU>(T2, gen, std::max(settings.eps_A, 0.1 * st.first), stream);
        const double tc = seconds_since(ts);
        TLR_Potrf_Config<double, H2OPUS_HWTYPE_CPU> c2(T2);
        c2.tolerance(st.first);
        c2.schur_tolerance(0);
        c2.samplingBlockSize(st.second);
        c2.densePBuffers(20);
        tlr_potrf<double, H2OPUS_HWTYPE_CPU>(T2, c2, h);
        double l2 = 0;
        for (int j = 0; j < nb; ++j)
          for (int i = 0; i < b; ++i)
            l2 += std::log(T2.diagonal_block_ptrs[j][i + (size_t)b * i]);
        std::cout << "[tlr] potrf sweep A: eps " << st.first << " sbs " << st.second << "  construct " << tc
                  << " s, total " << seconds_since(ts) << " s  log det A " << std::setprecision(14)
                  << 2.0 * l2 + sum_log_diag << std::endl;
      }
    const auto t1 = Clock::now();
    TLR_Potrf_Config<double, H2OPUS_HWTYPE_CPU> cfg(T);
    cfg.tolerance(settings.eps_potrf);
    cfg.schur_tolerance(0);
    cfg.samplingBlockSize(settings.potrf_sample_bs);
    cfg.densePBuffers(20);
    tlr_potrf<double, H2OPUS_HWTYPE_CPU>(T, cfg, h);
    double ld = 0;
    for (int j = 0; j < nb; ++j)
      {
        const double *L = T.diagonal_block_ptrs[j];
        for (int i = 0; i < b; ++i)
          ld += std::log(L[i + (size_t)b * i]);
      }
    logdetA          = 2.0 * ld + sum_log_diag;
    info.logdetA     = logdetA;
    info.sec_potrfA  = seconds_since(t1);
    }
  if (settings.dense_check)
    {
      std::vector<double> Ac;
      if (tlr_route)
        expand_dense_A(Ac); // checks the TLR Cholesky; the tiles are checked in build_tlr_A()
      else
        Ac = A_t;
      const auto          td     = Clock::now();
      const int           info_p = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', Np, Ac.data(), Np);
      const double        sec_d  = seconds_since(td);
      double              ldd    = 0;
      for (int p = 0; p < Np; ++p)
        ldd += std::log(Ac[p + NP * p]);
      info.logdetA_dense = (info_p == 0) ? 2.0 * ldd : std::numeric_limits<double>::quiet_NaN();
      std::cout << "[tlr] log det A: TLR " << std::setprecision(14) << logdetA << "  dense " << info.logdetA_dense
                << "  diff " << logdetA - info.logdetA_dense << "  (dense potrf " << std::setprecision(4) << sec_d
                << " s)" << std::endl;
    }
}


// Exact diagonal tiles of Q = A M^{-1} A and the Jacobi scaling tq.
namespace
{
  void
  q_diagonal_tiles(const std::vector<double> &A_t,
                   const std::vector<double> &minv,
                   const int                  Np,
                   const int                  nb,
                   const int                  b,
                   std::vector<std::vector<double>> &D,
                   std::vector<double>              &tq)
  {
    const size_t        NP = Np;
    std::vector<double> sm(Np);
    for (int p = 0; p < Np; ++p)
      sm[p] = std::sqrt(minv[p]);
    std::vector<double> W(NP * b);
    D.assign(nb, std::vector<double>());
    tq.assign(Np, 1.0);
    for (int j = 0; j < nb; ++j)
      {
        const double *Aj = &A_t[NP * (size_t)j * b];
#pragma omp parallel for schedule(static)
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < Np; ++r)
            W[r + NP * c] = sm[r] * Aj[r + NP * c];
        std::vector<double> C((size_t)b * b);
        cblas_dsyrk(CblasColMajor, CblasLower, CblasTrans, b, Np, 1.0, W.data(), Np, 0.0, C.data(), b);
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < c; ++r)
            C[r + (size_t)b * c] = C[c + (size_t)b * r];
        for (int a = 0; a < b; ++a)
          tq[j * b + a] = 1.0 / std::sqrt(C[a + (size_t)b * a]);
        D[j] = std::move(C);
      }
    for (int j = 0; j < nb; ++j)
      for (int c = 0; c < b; ++c)
        for (int r = 0; r < b; ++r)
          D[j][r + (size_t)b * c] *= tq[j * b + r] * tq[j * b + c];
  }
} // namespace


// Algorithm 1: TLR assembly of Q~ = diag(tq) Q diag(tq), Q = A M^{-1} A, from
// exact products.  Each block column j is sketched with a fixed-seed Gaussian
// Omega_j; row block i of the sketch is Q~_ij Omega_j.  The diagonal tiles are
// exact; the tile (i,j), i > j, is recovered by the one-pass two-sided
// reconstruction W = orth(Y^(j)_i), Z = Y^(i)_j (W^T Omega_i)^+, Q~_ij ~ W Z^T,
// and recompressed to eps_Q.  Block columns whose tiles have numerical rank
// within p_os of the sketch width are re-sketched with twice the width.
template <int dim>
void
TLRLikelihood<dim>::assemble_tlr_Q_alg1()
{
  const auto                t0   = Clock::now();
  const size_t              NP   = Np;
  const int                 k0   = std::min(b, std::max(4, settings.sketch_k0));
  const int                 os   = std::max(2, settings.sketch_os);
  const double              eps  = settings.eps_Q;
  const unsigned long long  seed = 20261122ULL;

  Qt.nb = nb;
  Qt.b  = b;
  Qt.U.assign((size_t)nb * nb, std::vector<double>());
  Qt.V.assign((size_t)nb * nb, std::vector<double>());
  Qt.R.assign((size_t)nb * nb, 0);
  if (tlr_route)
    q_diagonal_tiles_tlr(Qt.D, tq);
  else
  q_diagonal_tiles(A_t, minv, Np, nb, b, Qt.D, tq);
  sum_log_tq = 0;
  for (int p = 0; p < Np; ++p)
    if (free_of_pos[p] >= 0)
      sum_log_tq += std::log(tq[p]);

  std::vector<int>                 kc(nb, 0);
  std::vector<std::vector<double>> Om(nb), Ys(nb);
  // Extend the sketches of block columns cols[t] to widths knew[t].
  auto sketch = [&](const std::vector<int> &cols, const std::vector<int> &knew) {
    std::vector<size_t> off(cols.size() + 1, 0);
    for (size_t t = 0; t < cols.size(); ++t)
      off[t + 1] = off[t] + (knew[t] - kc[cols[t]]);
    const size_t K = off.back();
    if (K == 0)
      return;
    std::vector<double> X(NP * K);
    for (size_t t = 0; t < cols.size(); ++t)
      {
        const int           j = cols[t], kold = kc[j], kn = knew[t] - kold;
        std::vector<double> Omn((size_t)b * kn);
        fill_gaussian(Omn.data(), b, kold, knew[t], j, seed);
        std::vector<double> Oms(Omn);
        for (int c = 0; c < kn; ++c)
          for (int a = 0; a < b; ++a)
            Oms[a + (size_t)b * c] *= tq[j * b + a];
        if (tlr_route)
          {
            // A(:, j) Oms = Da A~(:, j) (Da_j Oms); the row scaling Da is
            // applied below together with M^{-1}
            for (int c = 0; c < kn; ++c)
              for (int a = 0; a < b; ++a)
                Oms[a + (size_t)b * c] *= dA[j * b + a];
            tlr_apply_block_column(j, kn, Oms.data(), b, &X[NP * off[t]], Np);
          }
        else
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Np, kn, b, 1.0, &A_t[NP * (size_t)j * b], Np,
                    Oms.data(), b, 0.0, &X[NP * off[t]], Np);
        Om[j].insert(Om[j].end(), Omn.begin(), Omn.end());
      }
    std::vector<double> Yn(NP * K);
    if (tlr_route)
      {
        // Y = A M^{-1} A Omega = Da A~ (Da M^{-1} Da X~), X~ = A~(:, j) Da_j Oms
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < K; ++c)
          for (int r = 0; r < Np; ++r)
            X[r + NP * c] *= dA[r] * dA[r] * minv[r];
        tlr_apply((int)K, X.data(), Np, Yn.data(), Np);
#pragma omp parallel for schedule(static)
        for (size_t c = 0; c < K; ++c)
          for (int r = 0; r < Np; ++r)
            Yn[r + NP * c] *= dA[r] * tq[r];
      }
    else
      {
#pragma omp parallel for schedule(static)
    for (size_t c = 0; c < K; ++c)
      for (int r = 0; r < Np; ++r)
        X[r + NP * c] *= minv[r];
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, Np, (int)K, Np, 1.0, A_t.data(), Np, X.data(), Np,
                0.0, Yn.data(), Np);
#pragma omp parallel for schedule(static)
    for (size_t c = 0; c < K; ++c)
      for (int r = 0; r < Np; ++r)
        Yn[r + NP * c] *= tq[r];
      }
    for (size_t t = 0; t < cols.size(); ++t)
      {
        const int j = cols[t];
        Ys[j].insert(Ys[j].end(), Yn.begin() + NP * off[t], Yn.begin() + NP * off[t + 1]);
        kc[j] = knew[t];
      }
  };

  auto build_tile = [&](const int i, const int j, int &need_i, int &need_j) {
    const int           ki = kc[i], kj = kc[j];
    const size_t        id = (size_t)i + (size_t)nb * j;
    std::vector<double> Yij((size_t)b * kj), Yji((size_t)b * ki);
    for (int c = 0; c < kj; ++c)
      std::copy(&Ys[j][(size_t)i * b + NP * c], &Ys[j][(size_t)i * b + NP * c] + b, &Yij[(size_t)b * c]);
    for (int c = 0; c < ki; ++c)
      std::copy(&Ys[i][(size_t)j * b + NP * c], &Ys[i][(size_t)j * b + NP * c] + b, &Yji[(size_t)b * c]);
    std::vector<int>    jp(kj, 0);
    std::vector<double> tau(std::min(b, kj));
    LAPACKE_dgeqp3(LAPACK_COL_MAJOR, b, kj, Yij.data(), b, jp.data(), tau.data());
    const double tw = 0.1 * eps * std::sqrt((double)kj);
    int          rw = 0;
    while (rw < std::min(b, kj) && std::abs(Yij[rw + (size_t)b * rw]) > tw)
      ++rw;
    if (rw == 0)
      {
        Qt.R[id] = 0;
        Qt.U[id].clear();
        Qt.V[id].clear();
        return;
      }
    if (rw > kj - os && kj < b)
      need_j = 1;
    if (rw > ki - os && ki < b)
      need_i = 1;
    LAPACKE_dorgqr(LAPACK_COL_MAJOR, b, rw, rw, Yij.data(), b, tau.data());
    std::vector<double> Gt((size_t)ki * rw); // G^T = Omega_i^T W
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, ki, rw, b, 1.0, Om[i].data(), b, Yij.data(), b, 0.0,
                Gt.data(), ki);
    const int           ldr = std::max(ki, rw);
    std::vector<double> RHS((size_t)ldr * b, 0.0); // Yji^T
    for (int a = 0; a < b; ++a)
      for (int c = 0; c < ki; ++c)
        RHS[c + (size_t)ldr * a] = Yji[a + (size_t)b * c];
    std::vector<double> Gl((size_t)ldr * rw, 0.0);
    for (int c = 0; c < rw; ++c)
      for (int a = 0; a < ki; ++a)
        Gl[a + (size_t)ldr * c] = Gt[a + (size_t)ki * c];
    LAPACKE_dgels(LAPACK_COL_MAJOR, 'N', ki, rw, b, Gl.data(), ldr, RHS.data(), ldr);
    std::vector<double> Z((size_t)b * rw);
    for (int a = 0; a < b; ++a)
      for (int c = 0; c < rw; ++c)
        Z[a + (size_t)b * c] = RHS[c + (size_t)ldr * a];
    Qt.R[id] = recompress_WZ(b, rw, Yij.data(), Z.data(), eps, Qt.U[id], Qt.V[id]);
  };

  double t_sketch = 0, t_tiles = 0;
  const double t_diag = seconds_since(t0);
  {
    const auto       ts = Clock::now();
    std::vector<int> all(nb), kn(nb, k0);
    std::iota(all.begin(), all.end(), 0);
    sketch(all, kn);
    t_sketch += seconds_since(ts);
  }
  std::vector<std::pair<int, int>> todo;
  for (int j = 0; j < nb; ++j)
    for (int i = j + 1; i < nb; ++i)
      todo.emplace_back(i, j);
  int                              round = 0;
  std::vector<std::pair<int, int>> exact_tiles; // h2 route: tiles beyond the sketch width
  double                           t_exact = 0;
  while (!todo.empty())
    {
      std::vector<int>  need(nb, 0);
      std::vector<char> tneed(todo.size(), 0);
      const auto        tt = Clock::now();
#pragma omp parallel
      {
        mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 2)
        for (size_t t = 0; t < todo.size(); ++t)
          {
            int ni = 0, nj = 0;
            build_tile(todo[t].first, todo[t].second, ni, nj);
            tneed[t] = (ni || nj);
            if (ni)
              {
#pragma omp atomic write
                need[todo[t].first] = 1;
              }
            if (nj)
              {
#pragma omp atomic write
                need[todo[t].second] = 1;
              }
          }
        mkl_set_num_threads_local(0);
      }
      t_tiles += seconds_since(tt);
      if (tlr_route)
        {
          // h2 route: no re-sketching of whole block columns; the few tiles
          // whose rank reaches the sketch width are computed exactly from
          // TLR(A~) (q_tile_exact_tlr) and compressed to eps_Q
          for (size_t t = 0; t < todo.size(); ++t)
            if (tneed[t])
              exact_tiles.push_back(todo[t]);
          const auto          te = Clock::now();
          std::vector<double> Wd(Np);
          for (int pos = 0; pos < Np; ++pos)
            Wd[pos] = dA[pos] * dA[pos] * minv[pos];
#pragma omp parallel
          {
            mkl_set_num_threads_local(1);
            std::vector<double> C((size_t)b * b), Y;
#pragma omp for schedule(dynamic, 1)
            for (size_t t = 0; t < exact_tiles.size(); ++t)
              {
                const int    i = exact_tiles[t].first, j = exact_tiles[t].second;
                const size_t id = (size_t)i + (size_t)nb * j;
                q_tile_exact_tlr(i, j, Wd, C.data(), Y);
                Qt.R[id] = compress_dense_rand(b, C.data(), eps, 2 * kc[j], (int)id, seed, Qt.U[id], Qt.V[id]);
              }
            mkl_set_num_threads_local(0);
          }
          t_exact = seconds_since(te);
          break;
        }
      std::vector<int> cols, knew;
      for (int j = 0; j < nb; ++j)
        if (need[j] && kc[j] < b)
          {
            cols.push_back(j);
            knew.push_back(std::min(b, 2 * kc[j]));
          }
      if (cols.empty() || round >= settings.max_adapt)
        break;
      const auto ts = Clock::now();
      sketch(cols, knew);
      t_sketch += seconds_since(ts);
      ++round;
      std::vector<char> changed(nb, 0);
      for (const int j : cols)
        changed[j] = 1;
      todo.clear();
      for (int j = 0; j < nb; ++j)
        for (int i = j + 1; i < nb; ++i)
          if (changed[i] || changed[j])
            todo.emplace_back(i, j);
    }
  info.alg1_rounds = round;
  {
    double s = 0, mx = 0, mem = (double)nb * b * b, ksum = 0;
    long   cnt = 0;
    for (int j = 0; j < nb; ++j)
      {
        ksum += kc[j];
        for (int i = j + 1; i < nb; ++i)
          {
            const int r = Qt.R[i + (size_t)nb * j];
            s += r;
            mx = std::max<double>(mx, r);
            mem += 2.0 * b * r;
            ++cnt;
          }
      }
    info.rank_mean_Q = cnt ? s / cnt : 0;
    info.rank_max_Q  = mx;
    info.mem_tlrQ_gb = mem * 8 / 1e9;
    std::cout << "[tlr] Algorithm 1: " << round << " adaptive rounds, mean sketch width " << ksum / nb
              << ", tile rank mean " << info.rank_mean_Q << " max " << mx << ", " << info.mem_tlrQ_gb
              << " GB (diagonal tiles " << t_diag << " s, sketches " << t_sketch << " s, tile reconstruction "
              << t_tiles << " s";
    if (tlr_route)
      std::cout << ", " << exact_tiles.size() << " tiles beyond the sketch width computed exactly " << t_exact
                << " s";
    std::cout << ")" << std::endl;
  }
  info.sec_alg1 = seconds_since(t0);
}


// Validation: TLR(Q~) from the exact dense Q (dense SYRK + tile SVD).
template <int dim>
void
TLRLikelihood<dim>::assemble_tlr_Q_exact()
{
  const auto   t0 = Clock::now();
  const size_t NP = Np;
  Qt.nb           = nb;
  Qt.b            = b;
  Qt.U.assign((size_t)nb * nb, std::vector<double>());
  Qt.V.assign((size_t)nb * nb, std::vector<double>());
  Qt.R.assign((size_t)nb * nb, 0);
  if (tlr_route)
    expand_dense_A(A_t); // validation only
  {
    std::vector<double> W(A_t);
#pragma omp parallel for schedule(static)
    for (int c = 0; c < Np; ++c)
      for (int r = 0; r < Np; ++r)
        W[r + NP * c] *= std::sqrt(minv[r]);
    Q_dense.assign(NP * NP, 0.0);
    cblas_dsyrk(CblasColMajor, CblasLower, CblasTrans, Np, Np, 1.0, W.data(), Np, 0.0, Q_dense.data(), Np);
  }
  tq.assign(Np, 1.0);
  for (int p = 0; p < Np; ++p)
    tq[p] = 1.0 / std::sqrt(Q_dense[p + NP * p]);
  sum_log_tq = 0;
  for (int p = 0; p < Np; ++p)
    if (free_of_pos[p] >= 0)
      sum_log_tq += std::log(tq[p]);
#pragma omp parallel for schedule(static)
  for (int c = 0; c < Np; ++c)
    for (int r = c; r < Np; ++r)
      {
        const double v      = Q_dense[r + NP * c] * tq[r] * tq[c];
        Q_dense[r + NP * c] = v;
        Q_dense[c + NP * r] = v;
      }
  Qt.D.assign(nb, std::vector<double>((size_t)b * b));
  for (int j = 0; j < nb; ++j)
    for (int c = 0; c < b; ++c)
      for (int r = 0; r < b; ++r)
        Qt.D[j][r + (size_t)b * c] = Q_dense[(size_t)(j * b + r) + NP * (j * b + c)];
  std::vector<std::pair<int, int>> todo;
  for (int j = 0; j < nb; ++j)
    for (int i = j + 1; i < nb; ++i)
      todo.emplace_back(i, j);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> T((size_t)b * b);
#pragma omp for schedule(dynamic, 2)
    for (size_t t = 0; t < todo.size(); ++t)
      {
        const int    i = todo[t].first, j = todo[t].second;
        const size_t id = (size_t)i + (size_t)nb * j;
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < b; ++r)
            T[r + (size_t)b * c] = Q_dense[(size_t)(i * b + r) + NP * (j * b + c)];
        Qt.R[id] = compress_dense(b, T.data(), settings.eps_Q, Qt.U[id], Qt.V[id]);
      }
    mkl_set_num_threads_local(0);
  }
  info.sec_alg1 = seconds_since(t0);
  std::cout << "[tlr] exact Q assembled and compressed in " << info.sec_alg1 << " s" << std::endl;
}


template <int dim>
void
TLRLikelihood<dim>::outer(const std::vector<double> &th)
{
  const auto t0 = Clock::now();
  info          = OuterInfo();
  info.theta_s  = th;
  outer_ready   = false;
  // (the tile ranks of the previous factors are kept as initial widths of the
  // randomized compression; they change little between nearby theta_s)
  set_threads_mpi_phase();
  auto prm = this->get_parameters();
  const size_t R = settings.regions.size();
  AssertThrow(th.size() == 2 * R, ExcMessage("theta_s must have 2 x (number of regions) entries"));
  for (size_t g = 0; g < R; ++g)
    for (const auto u : settings.regions[g])
      {
        prm->set_order_override(u, th[g]);
        prm->set_kappa_override(u, th[R + g]);
      }
  if (R == 1)
    {
      // single region: also set the global fallback (index 0), used by the
      // admissible H2 blocks, so that both assembly paths define one operator
      prm->set_order_override(0, th[0]);
      prm->set_kappa_override(0, th[1]);
    }
  if (settings.assembly == "direct")
    {
      // Region-aware density and far-field coupling by direct quadrature; the
      // near field (Duffy) and the weighted mass matrix as in assemble_system().
      build_kernel_tables();
      const auto td = Clock::now();
      const auto qv = direct_density();
      sec_density   = seconds_since(td);
      this->assemble_far_field_mass(qv);
      const auto tn = Clock::now();
      if (settings.near_field_kernel == "table")
        {
          prm->fast_kernel = [this](const double r, const unsigned int a, const unsigned int bb) {
            return ktab[a * 16 + bb]->value(r);
          };
          prm->fast_desingularized_kernel = [this](const double r, const unsigned int a, const unsigned int bb) {
            return ktab[a * 16 + bb]->value_desing(r);
          };
        }
      try
        {
          this->assemble_near_field();
        }
      catch (...)
        {
          prm->fast_kernel                = nullptr;
          prm->fast_desingularized_kernel = nullptr;
          throw;
        }
      prm->fast_kernel                = nullptr;
      prm->fast_desingularized_kernel = nullptr;
      sec_near = seconds_since(tn);
    }
  else
    {
      // H2 routes: the distributed region-aware H2 matrix of the density
      // (and, for h2dense, of the far-field coupling; the h2 route builds the
      // tiles of TLR(A) in build_tlr_A() instead).  With --near=table every
      // kernel evaluation of the assembly (near field, dense blocks, coupling
      // matrices) uses the kernel tables of the direct route, and the H2
      // construction loops use the CPUs of the rank.
      const bool tables = (settings.near_field_kernel == "table");
      if (tables)
        {
          build_kernel_tables();
          prm->fast_kernel = [this](const double r, const unsigned int a, const unsigned int bb) {
            return ktab[a * 16 + bb]->value(r);
          };
          prm->fast_desingularized_kernel = [this](const double r, const unsigned int a, const unsigned int bb) {
            return ktab[a * 16 + bb]->value_desing(r);
          };
          // batched SIMD evaluation for the H2 coupling matrices and dense blocks
          std::vector<TLRKernels::TableView> views(256);
          for (int ab = 0; ab < 256; ++ab)
            if (ktab[ab])
              views[ab] = table_view(*ktab[ab]);
          prm->fast_kernel_r2 = [views](const double *r2, double *out, const std::size_t n, const unsigned int a,
                                        const unsigned int bb) {
            AssertThrow(views[a * 16 + bb].g != nullptr, ExcMessage("no kernel table for this user-index pair"));
            TLRKernels::values_r2(views[a * 16 + bb], r2, out, n);
          };
        }
      int nthr = 1;
      if (const char *e = std::getenv("SLURM_CPUS_PER_TASK"))
        nthr = std::max(1, std::atoi(e));
      omp_set_num_threads(nthr);
      this->hmatrix = DistributedHMatrix(0);
      try
        {
          if (tlr_route)
            {
              const auto td = Clock::now();
              const auto qv = this->mpi_compute_density_values();
              this->assemble_far_field_mass(qv);
              sec_density   = seconds_since(td);
              const auto tn = Clock::now();
              this->assemble_near_field();
              sec_near = seconds_since(tn);
            }
          else
          this->assemble_system();
        }
      catch (...)
        {
          prm->fast_kernel                = nullptr;
          prm->fast_desingularized_kernel = nullptr;
          prm->fast_kernel_r2             = nullptr;
          omp_set_num_threads(1);
          throw;
        }
      prm->fast_kernel                = nullptr;
      prm->fast_desingularized_kernel = nullptr;
      prm->fast_kernel_r2             = nullptr;
      omp_set_num_threads(1);
      if (!tlr_route && !h2_maps_ready)
        build_h2_maps();
    }
  info.sec_assemble = seconds_since(t0);
  const auto t1 = Clock::now();
  if (tlr_route)
    build_tlr_A();
  else
  extract_dense_A();
  info.sec_extract = seconds_since(t1);
  if (rank == 0 && !settings.dump_A_file.empty())
    {
      const auto    td = Clock::now();
      std::vector<double> Ad;
      if (tlr_route)
        expand_dense_A(Ad);
      const std::vector<double> &Aw = tlr_route ? Ad : A_t;
      std::ofstream out(settings.dump_A_file, std::ios::binary);
      out.write(reinterpret_cast<const char *>(Aw.data()), (std::streamsize)(Aw.size() * sizeof(double)));
      AssertThrow(out.good(), ExcMessage("cannot write " + settings.dump_A_file));
      std::cout << "[tlr] dense A (" << Np << " x " << Np << ", " << settings.assembly << ") written to "
                << settings.dump_A_file << " in " << seconds_since(td) << " s" << std::endl;
    }
  if (rank != 0)
    return;

  set_threads_tlr_phase();
  factor_tlr_A();
  if (settings.exact_q)
    assemble_tlr_Q_exact();
  else
    assemble_tlr_Q_alg1();
  logdetQ      = 2.0 * logdetA - sum_log_m;
  info.logdetQ = logdetQ;
  if (settings.normalize)
    normalize_observations();
  outer_ready  = true;
  info.sec_total = seconds_since(t0);
  std::cout << std::setprecision(10) << "[tlr] outer theta_s =";
  for (const double v : th)
    std::cout << " " << v;
  std::cout << ": log det A = " << logdetA << ", log det Q = " << logdetQ << " | assemble "
            << info.sec_assemble << " s, " << (tlr_route ? "TLR(A) tiles " : "extract ") << info.sec_extract
            << " s, TLR(A) " << info.sec_tlrA
            << " s, potrf(A) " << info.sec_potrfA << " s, Q " << info.sec_alg1 << " s"
            << (settings.normalize ? ", normalization " + std::to_string(info.sec_normalize) + " s" : std::string())
            << ", total " << info.sec_total << " s" << std::endl;
}


// Model standard deviations sd_i = (h_i^T Q^{-1} h_i)^{1/2} of the latent field
// at the observations: Q^{-1} = diag(tq) Q~^{-1} diag(tq), so sd_i is the norm
// of L~^{-1} (tq o h_i) with the TLR Cholesky factor L~ of Q~.  The sparse
// right-hand sides are sorted by their first tile and solved in column chunks,
// one chunk per thread (sequential BLAS), starting at the chunk's first tile.
template <int dim>
void
TLRLikelihood<dim>::normalize_observations()
{
  const auto   t0 = Clock::now();
  const size_t NP = Np;
  const auto fillQ0 = [&](const int j, double *T, const int ldT, double *Dout) {
    std::copy(Qt.D[j].begin(), Qt.D[j].end(), Dout);
#pragma omp parallel
    {
      mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
      for (int i = j + 1; i < nb; ++i)
        {
          const size_t id = (size_t)i + (size_t)nb * j;
          double      *Ti = T + (size_t)(i - j - 1) * b;
          const int    r  = Qt.R[id];
          if (r > 0)
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, r, 1.0, Qt.U[id].data(), b, Qt.V[id].data(),
                        b, 0.0, Ti, ldT);
          else
            for (int c = 0; c < b; ++c)
              std::fill(Ti + (size_t)ldT * c, Ti + (size_t)ldT * c + b, 0.0);
        }
      mkl_set_num_threads_local(0);
    }
  };
  const auto F = TLRChol::factorize(nb, b, fillQ0, settings.eps_potrf);
  AssertThrow(F.ok, ExcMessage("TLR Cholesky of Q failed in the normalization"));
  const double t_fac = seconds_since(t0);
  const int    n     = obs_H.size();
  std::vector<int> first(n), order(n);
  for (int i = 0; i < n; ++i)
    {
      int f = nb;
      for (const auto &e : obs_H[i])
        f = std::min(f, e.first / b);
      first[i] = f;
    }
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](const int x, const int y) { return first[x] < first[y]; });
  const int chunk = 48;
  obs_sd.assign(n, 1.0);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> X(NP * chunk), W;
#pragma omp for schedule(dynamic, 1)
    for (int c0 = 0; c0 < n; c0 += chunk)
      {
        const int    nc = std::min(chunk, n - c0);
        const int    j0 = first[order[c0]];
        const size_t r0 = (size_t)j0 * b;
        for (int c = 0; c < nc; ++c)
          {
            std::fill(X.begin() + r0 + NP * c, X.begin() + NP * (c + 1), 0.0);
            for (const auto &e : obs_H[order[c0 + c]])
              X[(size_t)e.first + NP * c] += e.second * tq[e.first];
          }
        for (int j = j0; j < nb; ++j)
          {
            double *Xj = X.data() + (size_t)j * b;
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, b, nc, 1.0,
                        F.Ld[j].data(), b, Xj, Np);
            for (int i = j + 1; i < nb; ++i)
              {
                const size_t id = (size_t)i + (size_t)nb * j;
                const int    r  = F.R[id];
                if (r == 0)
                  continue;
                W.resize((size_t)r * nc);
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r, nc, b, 1.0, F.V[id].data(), b, Xj, Np, 0.0,
                            W.data(), r);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, nc, r, -1.0, F.U[id].data(), b, W.data(), r,
                            1.0, X.data() + (size_t)i * b, Np);
              }
          }
        for (int c = 0; c < nc; ++c)
          {
            double v = 0;
            for (size_t p = r0; p < NP; ++p)
              v += X[p + NP * c] * X[p + NP * c];
            obs_sd[order[c0 + c]] = std::sqrt(v);
          }
      }
    mkl_set_num_threads_local(0);
  }
  rebuild_data_terms();
  std::vector<double> sd(obs_sd);
  std::sort(sd.begin(), sd.end());
  info.sd_min        = sd.front();
  info.sd_median     = sd[sd.size() / 2];
  info.sd_max        = sd.back();
  info.sec_normalize = seconds_since(t0);
  std::cout << "[tlr] normalization: sd of the latent field at the observations min " << info.sd_min << " median "
            << info.sd_median << " max " << info.sd_max << " | TLR Cholesky of Q " << t_fac << " s (rank mean "
            << F.rank_mean << "), forward solves " << seconds_since(t0) - t_fac << " s" << std::endl;
  if (settings.dense_check)
    {
      // exact sd_i for a few observations from a dense Cholesky factor of A:
      // h^T Q^{-1} h = || M^{1/2} A^{-1} h ||^2
      std::vector<double> L;
      if (tlr_route)
        expand_dense_A(L);
      else
        L = A_t;
      const int           ierr = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', Np, L.data(), Np);
      AssertThrow(ierr == 0, ExcMessage("dense Cholesky of A failed in the normalization check"));
      const int           nchk = std::min(n, 64);
      std::vector<double> Bc(NP * nchk, 0.0);
      for (int c = 0; c < nchk; ++c)
        for (const auto &e : obs_H[(size_t)c * (n / nchk)])
          Bc[(size_t)e.first + NP * c] += e.second;
      LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'L', Np, nchk, L.data(), Np, Bc.data(), Np);
      double err = 0;
      for (int c = 0; c < nchk; ++c)
        {
          double v = 0;
          for (int p = 0; p < Np; ++p)
            if (free_of_pos[p] >= 0)
              v += Bc[p + NP * c] * Bc[p + NP * c] / minv[p];
          err = std::max(err, std::abs(std::sqrt(v) - obs_sd[(size_t)c * (n / nchk)]) / std::sqrt(v));
        }
      std::cout << "[tlr] normalization check against dense: max rel. error of sd over " << nchk
                << " observations " << err << std::endl;
    }
}


// Data terms of the inner evaluations with the current normalization:
//   P_r = sum_{i in r} h_i h_i^T / sd_i^2,  G_r = sum_{i in r} h_i y_i^T / sd_i.
template <int dim>
void
TLRLikelihood<dim>::rebuild_data_terms()
{
  const size_t NP = Np;
  for (auto &v : P_val)
    std::fill(v.begin(), v.end(), 0.0);
  for (auto &v : G)
    std::fill(v.begin(), v.end(), 0.0);
  for (size_t i = 0; i < obs_H.size(); ++i)
    {
      const int    g = obs_reg[i];
      const double w = 1.0 / obs_sd[i];
      for (const auto &e : obs_pk[i])
        P_val[g][e.first] += w * w * e.second;
      for (const auto &e : obs_H[i])
        for (unsigned int c = 0; c < n_r; ++c)
          G[g][(size_t)e.first + NP * c] += e.second * w * obs_y[i + (size_t)n_o * c];
    }
}


// Inner evaluation: Q~_post = Q~ + sigma~^{-2} diag(tq) P_r diag(tq),
// P_r = P_water + rho^{-2} P_land, sigma~^2 = eta * mean(r^2) (unit scale).
template <int dim>
TLRInnerResult
TLRLikelihood<dim>::inner(const std::vector<double> &rho_in,
                          const std::vector<double> &eta,
                          const bool                 profile,
                          const double               a_fixed)
{
  AssertThrow(rank == 0 && outer_ready, ExcMessage("inner() requires a completed outer() on rank 0"));
  TLRInnerResult res;
  const auto     t0 = Clock::now();
  set_threads_tlr_phase();
  const size_t NP     = Np;
  const size_t        NR = settings.regions.size();
  AssertThrow(rho_in.size() == NR, ExcMessage("inner(): one rho per region required"));
  std::vector<double> rho(rho_in), rr(NR), wr(NR); // rr = 1/rho (data weight), wr = rr^2
  rho[settings.ref_region] = 1.0;
  double mean_r2           = 0;
  for (size_t g = 0; g < NR; ++g)
    {
      rr[g] = 1.0 / rho[g];
      wr[g] = rr[g] * rr[g];
      mean_r2 += n_reg[g] * wr[g];
    }
  mean_r2 /= double(n_o);
  // nugget per region (unit scale): sigma~_r^2 = eta_r * mean(rho^-2); the
  // data term of Q~_post is sum_r rho_r^-2 / sigma~_r^2 P_r
  AssertThrow(eta.size() == 1 || eta.size() == NR, ExcMessage("inner(): one eta or one per region"));
  std::vector<double> s2g(NR), pw(NR), bw(NR);
  for (size_t g = 0; g < NR; ++g)
    {
      s2g[g] = (eta.size() == NR ? eta[g] : eta[0]) * mean_r2;
      pw[g]  = wr[g] / s2g[g];
      bw[g]  = rr[g] / s2g[g];
    }
  auto pval = [&](const int k) {
    double v = 0;
    for (size_t g = 0; g < NR; ++g)
      v += pw[g] * P_val[g][k];
    return v;
  };
  const double s2     = s2g[0];
  const double cP     = 1.0; // the nugget weights are in pval

  // Sparse data term of the tiles: diagonal tiles dense, lower tiles sparse lists.
  std::vector<std::vector<double>>                     D(nb);
  std::map<size_t, std::vector<std::array<double, 3>>> upd; // tile id -> (r, c, value)
  for (int j = 0; j < nb; ++j)
    D[j] = Qt.D[j];
  for (int p = 0; p < Np; ++p)
    for (int k = P_rowptr[p]; k < P_rowptr[p + 1]; ++k)
      {
        const int    q = P_col[k];
        const double v = cP * tq[p] * tq[q] * pval(k);
        const int    I = p / b, J = q / b;
        if (I == J)
          D[I][(p % b) + (size_t)b * (q % b)] += v;
        else if (I > J)
          upd[(size_t)I + (size_t)nb * J].push_back({{(double)(p % b), (double)(q % b), v}});
      }
  const bool          own = (settings.potrf_engine == "own");
  std::vector<size_t> upd_ids;
  if (!own)
    for (const auto &e : upd)
      upd_ids.push_back(e.first);
  std::vector<std::vector<double>> Unew(upd_ids.size()), Vnew(upd_ids.size());
  std::vector<int>                 Rnew(upd_ids.size(), 0);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> T((size_t)b * b);
#pragma omp for schedule(dynamic, 1)
    for (size_t t = 0; t < upd_ids.size(); ++t)
      {
        const size_t id = upd_ids[t];
        std::fill(T.begin(), T.end(), 0.0);
        const int r = Qt.R[id];
        if (r > 0)
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, r, 1.0, Qt.U[id].data(), b,
                      Qt.V[id].data(), b, 0.0, T.data(), b);
        for (const auto &e : upd.at(id))
          T[(size_t)e[0] + (size_t)b * (size_t)e[1]] += e[2];
        Rnew[t] = compress_dense(b, T.data(), settings.eps_Q, Unew[t], Vnew[t]);
      }
    mkl_set_num_threads_local(0);
  }
  std::map<size_t, size_t> upd_index;
  for (size_t t = 0; t < upd_ids.size(); ++t)
    upd_index[upd_ids[t]] = t;
  res.sec_update = seconds_since(t0);

  // Dense reference (validation only).
  double ld_dense = std::numeric_limits<double>::quiet_NaN();
  if (settings.dense_check && !Q_dense.empty())
    {
      std::vector<double> Qp(Q_dense);
      for (int p = 0; p < Np; ++p)
        for (int k = P_rowptr[p]; k < P_rowptr[p + 1]; ++k)
          Qp[p + NP * P_col[k]] += cP * tq[p] * tq[P_col[k]] * pval(k);
      const int infop = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', Np, Qp.data(), Np);
      double    ldd   = 0;
      for (int p = 0; p < Np; ++p)
        ldd += std::log(Qp[p + NP * p]);
      ld_dense = (infop == 0) ? 2.0 * ldd : std::numeric_limits<double>::quiet_NaN(); // log det Q~_post
    }

  // TLR matrix of Q~_post and its Cholesky factorization with tolerance eps
  // and ARA sampling block size sbs.
  auto       h      = static_cast<h2opusHandle_t>(h2opus_tlr_handle);
  auto       stream = h->getMainStream();
  std::vector<int> ident(Np);
  std::iota(ident.begin(), ident.end(), 0);
  auto factor_with = [&](const double eps, const int sbs, double &ld_out) {
    auto Tp = std::make_unique<TLRMat>(Np, H2OpusTLR_Symmetric, b, ident.data(), H2OpusTLRTile, stream);
    TLRMat &T = *Tp;
    T.max_rank = b;
    for (int j = 0; j < nb; ++j)
      {
        std::copy(D[j].begin(), D[j].end(), T.diagonal_block_ptrs[j]);
        if (j == nb - 1)
          continue;
        std::vector<int> rk(nb - j - 1);
        for (int i = j + 1; i < nb; ++i)
          {
            const size_t id = (size_t)i + (size_t)nb * j;
            const auto   it = upd_index.find(id);
            rk[i - j - 1]   = (it == upd_index.end()) ? Qt.R[id] : Rnew[it->second];
          }
        T.allocateBlockColumn(j, rk.data(), stream);
        for (int i = j + 1; i < nb; ++i)
          {
            const size_t id = (size_t)i + (size_t)nb * j;
            const int    r  = rk[i - j - 1];
            if (r == 0)
              continue;
            const auto    it = upd_index.find(id);
            const double *U  = (it == upd_index.end()) ? Qt.U[id].data() : Unew[it->second].data();
            const double *V  = (it == upd_index.end()) ? Qt.V[id].data() : Vnew[it->second].data();
            std::copy(U, U + (size_t)b * r, T.block_U_ptrs[id]);
            std::copy(V, V + (size_t)b * r, T.block_V_ptrs[id]);
          }
      }
    TLR_Potrf_Config<double, H2OPUS_HWTYPE_CPU> cfg(T);
    cfg.tolerance(eps);
    cfg.schur_tolerance(0);
    cfg.samplingBlockSize(sbs);
    cfg.densePBuffers(20);
    tlr_potrf<double, H2OPUS_HWTYPE_CPU>(T, cfg, h);
    double ld = 0;
    for (int j = 0; j < nb; ++j)
      {
        const double *L = T.diagonal_block_ptrs[j];
        for (int i = 0; i < b; ++i)
          ld += std::log(L[i + (size_t)b * i]);
      }
    ld_out = 2.0 * ld;
    return Tp;
  };
  // Own engine: block column j of Q~_post = TLR(Q~) tiles + sparse data term.
  const auto fillQ = [&](const int j, double *T, const int ldT, double *Dout) {
    std::copy(D[j].begin(), D[j].end(), Dout);
#pragma omp parallel
    {
      mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
      for (int i = j + 1; i < nb; ++i)
        {
          const size_t id = (size_t)i + (size_t)nb * j;
          double      *Ti = T + (size_t)(i - j - 1) * b;
          const int    r  = Qt.R[id];
          if (r > 0)
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, r, 1.0, Qt.U[id].data(), b, Qt.V[id].data(),
                        b, 0.0, Ti, ldT);
          else
            for (int c = 0; c < b; ++c)
              std::fill(Ti + (size_t)ldT * c, Ti + (size_t)ldT * c + b, 0.0);
          const auto it = upd.find(id);
          if (it != upd.end())
            for (const auto &e : it->second)
              Ti[(size_t)e[0] + (size_t)ldT * (size_t)e[1]] += e[2];
        }
      mkl_set_num_threads_local(0);
    }
  };
  const bool use_guess = (qpost_ranks.size() == (size_t)nb * nb);
  const auto guessQ    = [&](const int i, const int j) { return use_guess ? qpost_ranks[(size_t)i + (size_t)nb * j] : -1; };
  for (const auto &st : settings.potrf_sweep)
    {
      double     ld = std::numeric_limits<double>::quiet_NaN();
      const auto ts = Clock::now();
      if (own)
        {
          const auto F2 = TLRChol::factorize(nb, b, fillQ, st.first, guessQ);
          if (F2.ok)
            ld = F2.logdet;
          std::cout << "[tlr] potrf sweep Q_post (own): eps " << st.first << "  time " << seconds_since(ts)
                    << " s  rank mean " << F2.rank_mean << " max " << F2.rank_max << "  log det "
                    << std::setprecision(14) << ld << "  diff to dense " << ld - ld_dense << std::endl;
        }
      else
        {
          factor_with(st.first, st.second, ld);
          std::cout << "[tlr] potrf sweep Q_post: eps " << st.first << " sbs " << st.second << "  time "
                    << seconds_since(ts) << " s  log det " << std::setprecision(14) << ld << "  diff to dense "
                    << ld - ld_dense << std::endl;
        }
    }
  const auto              t1        = Clock::now();
  double                  logdetQpt = 0; // log det Q~_post
  std::unique_ptr<TLRMat> Tp;
  TLRChol::Factor         Fq;
  if (own)
    {
      Fq = TLRChol::factorize(nb, b, fillQ, settings.eps_potrf, guessQ);
      if (!Fq.ok)
        {
          std::cout << "[tlr] TLR Cholesky of Q_post failed at block " << Fq.failed_block << std::endl;
          res.seconds = seconds_since(t0);
          return res; // NaN likelihood
        }
      logdetQpt   = Fq.logdet;
      qpost_ranks = Fq.R;
      std::cout << "[tlr] own TLR Cholesky of Q_post (eps " << settings.eps_potrf << "): " << Fq.sec_total
                << " s (fill " << Fq.sec_fill << ", update " << Fq.sec_update << ", compress " << Fq.sec_compress
                << "), factor rank mean " << Fq.rank_mean << " max " << Fq.rank_max << ", " << Fq.mem_gb << " GB"
                << std::endl;
    }
  else
    Tp = factor_with(settings.eps_potrf, settings.potrf_sample_bs, logdetQpt);
  res.sec_potrf = seconds_since(t1);
  res.logdetQpost      = logdetQpt - 2.0 * sum_log_tq; // log det Q_post
  res.logdetQ          = logdetQ;
  double logdet_noise = 0;
  for (size_t g = 0; g < NR; ++g)
    logdet_noise += n_reg[g] * std::log(s2g[g]);
  res.logdetC_unit     = logdet_noise + res.logdetQpost - logdetQ;
  res.sigma2_unit      = s2;
  if (std::isfinite(ld_dense))
    {
      res.logdetQpost_dense = ld_dense - 2.0 * sum_log_tq;
      std::cout << "[tlr] log det Q_post: TLR " << std::setprecision(14) << res.logdetQpost << "  dense "
                << res.logdetQpost_dense << "  diff " << res.logdetQpost - res.logdetQpost_dense << std::endl;
    }

  // Solves Q_post X = B, B = H_r^T y = sum_r rho_r^{-1} G_r, by the TLR
  // factor with iterative refinement against the exact product
  // Q_post X = A M^{-1} A X + sigma~^{-2} P_r X.
  const auto          t2 = Clock::now();
  const int           nr = n_r;
  std::vector<double> B(NP * nr), X(NP * nr, 0.0), R(NP * nr), Wk(NP * nr), Wk2(NP * nr);
  for (size_t k = 0; k < NP * nr; ++k)
    {
      double v = 0;
      for (size_t g = 0; g < NR; ++g)
        v += bw[g] * G[g][k];
      B[k] = v;
    }
  std::vector<double> Wk3(tlr_route ? NP * nr : 0);
  auto apply_qpost = [&](const std::vector<double> &In, std::vector<double> &Out) {
    if (tlr_route)
      {
        // A M^{-1} A In = Da A~ (Da M^{-1} Da) A~ Da In with TLR(A~)
#pragma omp parallel for schedule(static)
        for (int c = 0; c < nr; ++c)
          for (int r = 0; r < Np; ++r)
            Wk3[r + NP * c] = dA[r] * In[r + NP * c];
        tlr_apply(nr, Wk3.data(), Np, Wk2.data(), Np);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < nr; ++c)
          for (int r = 0; r < Np; ++r)
            Wk2[r + NP * c] *= dA[r] * dA[r] * minv[r];
        tlr_apply(nr, Wk2.data(), Np, Out.data(), Np);
#pragma omp parallel for schedule(static)
        for (int c = 0; c < nr; ++c)
          for (int r = 0; r < Np; ++r)
            Out[r + NP * c] *= dA[r];
      }
    else
      {
    sym_dense_product(A_t.data(), Np, In.data(), nr, Wk2.data());
#pragma omp parallel for schedule(static)
    for (int c = 0; c < nr; ++c)
      for (int r = 0; r < Np; ++r)
        Wk2[r + NP * c] *= minv[r];
    sym_dense_product(A_t.data(), Np, Wk2.data(), nr, Out.data());
      }
#pragma omp parallel for schedule(static)
    for (int c = 0; c < nr; ++c)
      for (int p = 0; p < Np; ++p)
        {
          double s = 0;
          for (int k = P_rowptr[p]; k < P_rowptr[p + 1]; ++k)
            s += pval(k) * In[P_col[k] + NP * c];
          Out[p + NP * c] += cP * s;
        }
  };
  auto precond = [&](std::vector<double> &V) { // V <- Q_post^{-1} V via the TLR factor
#pragma omp parallel for schedule(static)
    for (int c = 0; c < nr; ++c)
      for (int r = 0; r < Np; ++r)
        V[r + NP * c] *= tq[r];
    if (own)
      TLRChol::solve(Fq, nr, V.data(), Np);
    else
      tlr_potrs<double, H2OPUS_HWTYPE_CPU>(*Tp, nr, V.data(), Np, h);
#pragma omp parallel for schedule(static)
    for (int c = 0; c < nr; ++c)
      for (int r = 0; r < Np; ++r)
        V[r + NP * c] *= tq[r];
  };
  double bnorm = 0;
  for (const double v : B)
    bnorm += v * v;
  bnorm = std::sqrt(bnorm);
  R     = B;
  double rnorm = bnorm;
  double t_prec = 0, t_apply = 0;
  int    n_it   = 0;
  for (int it = 0; it <= settings.refine_steps; ++it)
    {
      ++n_it;
      Wk           = R;
      const auto ta = Clock::now();
      precond(Wk);
      t_prec += seconds_since(ta);
      for (size_t k = 0; k < NP * nr; ++k)
        X[k] += Wk[k];
      const auto tb = Clock::now();
      apply_qpost(X, R);
      t_apply += seconds_since(tb);
      rnorm = 0;
      for (size_t k = 0; k < NP * nr; ++k)
        {
          R[k] = B[k] - R[k];
          rnorm += R[k] * R[k];
        }
      rnorm = std::sqrt(rnorm);
      if (rnorm <= 1e-13 * bnorm)
        break;
    }
  res.refine_res = rnorm / bnorm;
  std::cout << "[tlr] refined solves: " << n_it << " iterations, TLR solves " << t_prec << " s (trsm "
            << TLRChol::solve_timers[0] + TLRChol::solve_timers[2] << ", updates "
            << TLRChol::solve_timers[1] + TLRChol::solve_timers[3] << " cumulative), exact products " << t_apply
            << " s, total " << seconds_since(t2) << " s, rel. residual " << res.refine_res << std::endl;
  double quad    = 0;
  for (int c = 0; c < nr; ++c)
    {
      double bx = 0;
      for (int p = 0; p < Np; ++p)
        bx += B[p + NP * c] * X[p + NP * c];
      double yw = 0;
      for (size_t g = 0; g < NR; ++g)
        yw += yy_reg[g][c] / s2g[g];
      quad += yw - bx;
    }
  res.quad_unit = quad;
  res.sec_solve = seconds_since(t2);

  const double two_pi = 2.0 * M_PI;
  const double a2     = profile ? quad / (double(n_r) * n_o) : a_fixed * a_fixed;
  res.a               = std::sqrt(a2);
  res.loglik_fixed    = -0.5 * n_r * (n_o * std::log(two_pi) + n_o * std::log(a2) + res.logdetC_unit) -
                     0.5 * quad / a2;
  res.loglik   = res.loglik_fixed;
  res.mu.resize(NR);
  for (size_t g = 0; g < NR; ++g)
    res.mu[g] = rho[g] / res.a;
  res.sigma2_o = a2 * s2;
  res.sigma2_o_reg.resize(NR);
  for (size_t g = 0; g < NR; ++g)
    res.sigma2_o_reg[g] = a2 * s2g[g];
  res.seconds  = seconds_since(t0);
  return res;
}


template <int dim>
void
TLRLikelihood<dim>::serve(const std::string &workdir)
{
  int id = 1;
  while (true)
    {
      double cmd[40] = {-1};
      if (rank == 0)
        {
          const std::string f = workdir + "/cmd_" + std::to_string(id) + ".txt";
          while (!file_exists(f))
            usleep(20000);
          auto              kv   = read_keyvalue(f);
          const std::string type = kv["type"];
          auto get = [&](const std::string &k, const double def) {
            return kv.count(k) ? std::stod(kv[k]) : def;
          };
          if (type == "inner")
            {
              std::vector<double> rho(settings.regions.size(), 1.0);
              for (size_t g = 0; g < rho.size(); ++g)
                rho[g] = get("rho_" + std::to_string(g), 1.0);
              std::vector<double> eta(1, get("eta", 0.01));
              if (kv.count("eta_0"))
                {
                  eta.assign(rho.size(), 0.01);
                  for (size_t g = 0; g < rho.size(); ++g)
                    eta[g] = get("eta_" + std::to_string(g), 0.01);
                }
              const auto r = inner(rho, eta, get("profile", 1) != 0, get("a", 1.0));
              const std::string tmp = workdir + "/res_" + std::to_string(id) + ".tmp";
              {
                std::ofstream o(tmp);
                o << std::setprecision(17) << "status " << (std::isfinite(r.loglik) ? "ok" : "fail") << "\nloglik "
                  << r.loglik << "\nloglik_fixed " << r.loglik_fixed
                  << "\nlogdetC_unit " << r.logdetC_unit << "\nquad_unit " << r.quad_unit << "\nlogdetQpost "
                  << r.logdetQpost << "\nlogdetQ " << r.logdetQ << "\na " << r.a << "\nsigma2_unit "
                  << r.sigma2_unit << "\nsigma2_o "
                  << r.sigma2_o << "\nrefine_res " << r.refine_res << "\nlogdetQpost_dense "
                  << r.logdetQpost_dense << "\nsec " << r.seconds << "\nsec_update " << r.sec_update
                  << "\nsec_potrf " << r.sec_potrf << "\nsec_solve " << r.sec_solve << "\n";
                for (size_t g = 0; g < r.mu.size(); ++g)
                  o << "mu_" << g << " " << r.mu[g] << "\n";
                for (size_t g = 0; g < r.sigma2_o_reg.size(); ++g)
                  o << "sigma2_o_" << g << " " << r.sigma2_o_reg[g] << "\n";
              }
              std::rename(tmp.c_str(), (workdir + "/res_" + std::to_string(id) + ".txt").c_str());
              ++id;
              continue;
            }
          else if (type == "sample")
            {
              const int          ns   = (int)get("n", 10);
              const unsigned long long sd = (unsigned long long)get("seed", 1);
              const auto         U    = sample_at_observations(ns, sd);
              const std::string  bin  = workdir + "/samples_" + std::to_string(id) + ".bin";
              {
                std::ofstream ob(bin, std::ios::binary);
                ob.write(reinterpret_cast<const char *>(U.data()), (std::streamsize)(U.size() * sizeof(double)));
              }
              const std::string rows = workdir + "/samples_" + std::to_string(id) + "_rows.txt";
              {
                std::ofstream orow(rows); // input row and region index of every sample row
                for (size_t i = 0; i < obs_raw.size(); ++i)
                  orow << obs_raw[i] << " " << obs_reg[i] << " " << std::setprecision(17) << obs_sd[i] << "\n";
              }
              const std::string tmp = workdir + "/res_" + std::to_string(id) + ".tmp";
              {
                std::ofstream o(tmp);
                o << std::setprecision(17) << "status ok\nn_o " << n_o << "\nn " << ns << "\nfile " << bin
                  << "\nrows " << rows << "\nlogdetA " << info.logdetA << "\nlogdetA_dense " << info.logdetA_dense
                  << "\n";
              }
              std::rename(tmp.c_str(), (workdir + "/res_" + std::to_string(id) + ".txt").c_str());
              ++id;
              continue;
            }
          else if (type == "outer")
            {
              cmd[0]       = 1;
              const size_t R = settings.regions.size();
              for (size_t g = 0; g < R; ++g)
                {
                  cmd[1 + g]     = get("s_" + std::to_string(g), 0.75);
                  cmd[1 + R + g] = get("kappa_" + std::to_string(g), 0.1);
                }
            }
          else
            {
              cmd[0] = 0; // quit: acknowledge, then release the other ranks
              const std::string tmp = workdir + "/res_" + std::to_string(id) + ".tmp";
              {
                std::ofstream o(tmp);
                o << "status bye\n";
              }
              std::rename(tmp.c_str(), (workdir + "/res_" + std::to_string(id) + ".txt").c_str());
            }
        }
      polite_bcast(cmd, 40);
      if (cmd[0] == 0)
        break;
      outer(std::vector<double>(cmd + 1, cmd + 1 + 2 * settings.regions.size()));
      if (rank == 0)
        {
          const auto       &I   = info;
          const std::string tmp = workdir + "/res_" + std::to_string(id) + ".tmp";
          {
            std::ofstream o(tmp);
            o << std::setprecision(17) << "status ok\nlogdetA " << I.logdetA << "\nlogdetQ " << I.logdetQ
              << "\nlogdetA_dense " << I.logdetA_dense << "\nN " << N << "\nNf " << Nf << "\nn_o " << n_o
              << "\nn_r " << n_r << "\nsec_assemble "
              << I.sec_assemble << "\nsec_extract " << I.sec_extract << "\nsec_tlrA " << I.sec_tlrA
              << "\nsec_potrfA " << I.sec_potrfA << "\nsec_alg1 " << I.sec_alg1 << "\nsec_total " << I.sec_total
              << "\nalg1_rounds " << I.alg1_rounds << "\nrank_mean_A " << I.rank_mean_A << "\nrank_max_A "
              << I.rank_max_A << "\nrank_mean_Q " << I.rank_mean_Q << "\nrank_max_Q " << I.rank_max_Q
              << "\nmem_tlrA_gb " << I.mem_tlrA_gb << "\nmem_tlrQ_gb " << I.mem_tlrQ_gb << "\nsec_density "
              << sec_density << "\nsec_near " << sec_near << "\nsec_K " << sec_K << "\nsec_normalize "
              << I.sec_normalize << "\nsd_min " << I.sd_min << "\nsd_median " << I.sd_median << "\nsd_max "
              << I.sd_max << "\n";
            for (size_t g = 0; g < n_reg.size(); ++g)
              o << "n_region_" << g << " " << n_reg[g] << "\n";
          }
          std::rename(tmp.c_str(), (workdir + "/res_" + std::to_string(id) + ".txt").c_str());
          ++id;
        }
    }
}


// ----------------------------------------------------------------------------
// Direct region-aware assembly of the density and of the far-field coupling.
// ----------------------------------------------------------------------------
template <int dim>
double
TLRLikelihood<dim>::KernelTable::exact(const double r) const
{
  // gamma(x, y) = coe(beta, kappa) K_{d/2+beta}(kappa r) / r^{d/2+beta}
  const double nu = dim / 2. + beta;
  return coe * besselk_modified(nu, kappa * r) / std::pow(r, nu);
}


template <int dim>
double
TLRLikelihood<dim>::KernelTable::value(const double r) const
{
  const double t = std::log(r);
  const double u = (t - t0) / dt;
  if (!(u >= 1.0 && u <= M - 3.0))
    {
      if (u < 1.0)
        return k0 * std::exp(-nu2 * t);
      return exact(r);
    }
  const int    i  = (int)u;
  const double f  = u - i;
  const double gm = g[i - 1], g0 = g[i], g1 = g[i + 1], g2 = g[i + 2];
  // 4-point Lagrange interpolation of log gamma on the uniform log r grid
  const double v = -f * (f - 1) * (f - 2) / 6.0 * gm + (f + 1) * (f - 1) * (f - 2) / 2.0 * g0 -
                   (f + 1) * f * (f - 2) / 2.0 * g1 + (f + 1) * f * (f - 1) / 6.0 * g2;
  return std::exp(v);
}


template <int dim>
double
TLRLikelihood<dim>::KernelTable::value_desing(const double r) const
{
  if (r == 0.0 || kappa * r <= 1e-4)
    return k0;
  const double t = std::log(r);
  const double u = (t - t0) / dt;
  if (!(u >= 1.0 && u <= M - 3.0))
    return exact(r) * std::exp(nu2 * t);
  const int    i  = (int)u;
  const double f  = u - i;
  const double gm = g[i - 1], g0 = g[i], g1 = g[i + 1], g2 = g[i + 2];
  const double v = -f * (f - 1) * (f - 2) / 6.0 * gm + (f + 1) * (f - 1) * (f - 2) / 2.0 * g0 -
                   (f + 1) * f * (f - 2) / 2.0 * g1 + (f + 1) * f * (f - 1) / 6.0 * g2;
  return std::exp(v + nu2 * t);
}


// SIMD view of a kernel table: distances are clamped so that the grid
// coordinate is >= 1 (only zero-weight attached points are affected).
template <int dim>
TLRKernels::TableView
TLRLikelihood<dim>::table_view(const KernelTable &T)
{
  TLRKernels::TableView v;
  v.t0    = T.t0;
  v.idt   = 1.0 / T.dt;
  v.umax  = T.M - 3.0 - 1e-9;
  v.r2min = std::exp(2.0 * (T.t0 + 1.000001 * T.dt));
  v.g     = T.g.data();
  return v;
}


template <int dim>
void
TLRLikelihood<dim>::build_cell_cache()
{
  auto &stria = this->serial_triangulation;
  n_cells     = stria.n_active_cells();
  n_q         = this->quadrature_formula.size();
  cq_x.assign((size_t)n_cells * n_q, 0.0);
  cq_y.assign((size_t)n_cells * n_q, 0.0);
  cq_w.assign((size_t)n_cells * n_q, 0.0);
  c_ui.assign(n_cells, 0);
  c_vtx.assign(3 * (size_t)n_cells, -1);
  c_interior.assign(n_cells, 0);
  FEValues<dim> fev(this->mapping, this->fe, this->quadrature_formula, update_quadrature_points | update_JxW_values);
  double        xmin = 1e300, xmax = -1e300, ymin = 1e300, ymax = -1e300, hmin = 1e300;
  unsigned int  c = 0;
  for (const auto &cell : stria.active_cell_iterators())
    {
      AssertThrow(cell->global_active_cell_index() == c, ExcMessage("unexpected serial cell order"));
      fev.reinit(cell);
      for (unsigned int q = 0; q < n_q; ++q)
        {
          cq_x[(size_t)c * n_q + q] = fev.quadrature_point(q)[0];
          cq_y[(size_t)c * n_q + q] = fev.quadrature_point(q)[1];
          cq_w[(size_t)c * n_q + q] = fev.JxW(q);
        }
      c_ui[c]       = cell->user_index();
      c_interior[c] = (cell->material_id() != 1);
      for (unsigned int v = 0; v < 3; ++v)
        {
          c_vtx[3 * (size_t)c + v] = cell->vertex_index(v);
          const auto &pv           = cell->vertex(v);
          xmin = std::min(xmin, pv[0]);
          xmax = std::max(xmax, pv[0]);
          ymin = std::min(ymin, pv[1]);
          ymax = std::max(ymax, pv[1]);
        }
      hmin = std::min(hmin, cell->minimum_vertex_distance());
      AssertThrow(c_ui[c] < 16, ExcMessage("user index >= 16 not supported by the kernel tables"));
      ++c;
    }
  r_max = 1.01 * std::sqrt((xmax - xmin) * (xmax - xmin) + (ymax - ymin) * (ymax - ymin));
  r_min = 1e-3 * hmin;
  phi_q.assign(3 * (size_t)n_q, 0.0);
  for (unsigned int a = 0; a < 3; ++a)
    for (unsigned int q = 0; q < n_q; ++q)
      phi_q[a * n_q + q] = this->fe.shape_value(a, this->quadrature_formula.point(q));

  // owned (parallel) cell order -> serial cell
  const unsigned int n_owned = this->triangulation.n_locally_owned_active_cells();
  owned_serial.assign(n_owned, numbers::invalid_unsigned_int);
  for (unsigned int sc = 0; sc < n_cells; ++sc)
    {
      const unsigned int lc = this->serial_parallel_cell_index_map[sc];
      if (lc != numbers::invalid_unsigned_int && this->serial_cell_subdomain_ids[sc] == rank)
        owned_serial[lc] = sc;
    }
  for (const auto sc : owned_serial)
    AssertThrow(sc != numbers::invalid_unsigned_int, ExcMessage("owned cell without serial counterpart"));

  // tile positions of the cell vertices: vertex -> DoF (owners) -> free -> tile
  std::vector<int> pairs;
  for (const auto &kv : this->v_to_d_map)
    if (this->locally_owned_dofs.is_element(kv.second))
      {
        pairs.push_back((int)kv.first);
        pairs.push_back((int)kv.second);
      }
  const auto       all = Utilities::MPI::all_gather(comm, pairs);
  std::vector<int> pos_of_vertex(stria.n_vertices(), -1);
  for (const auto &chunk : all)
    for (size_t k = 0; k + 1 < chunk.size(); k += 2)
      {
        const int f                = free_index_of_dof[chunk[k + 1]];
        pos_of_vertex[chunk[k]]    = (f >= 0) ? pos_of_free[f] : -1;
      }
  c_vpos.assign(3 * (size_t)n_cells, -1);
  for (size_t k = 0; k < c_vpos.size(); ++k)
    c_vpos[k] = pos_of_vertex[c_vtx[k]];
}


template <int dim>
void
TLRLikelihood<dim>::build_kernel_tables()
{
  auto                   prm = this->get_parameters();
  std::set<unsigned int> uis(c_ui.begin(), c_ui.end());
  const int              M = std::max(64, settings.kernel_table_size);
  // distinct (beta, kappa) = averaged (s, kappa) of the user-index pairs
  std::vector<std::pair<double, double>> keys;
  std::vector<int>                       key_of(256, -1);
  for (const auto a : uis)
    for (const auto bb : uis)
      {
        const double beta =
          0.5 * (prm->fractional_power_value(a, Point<dim>()) + prm->fractional_power_value(bb, Point<dim>()));
        const double kap = 0.5 * (prm->kappa_value(a, Point<dim>()) + prm->kappa_value(bb, Point<dim>()));
        int          k   = -1;
        for (size_t m = 0; m < keys.size(); ++m)
          if (keys[m].first == beta && keys[m].second == kap)
            k = m;
        if (k < 0)
          {
            k = keys.size();
            keys.emplace_back(beta, kap);
          }
        key_of[a * 16 + bb] = k;
      }
  const int nk = keys.size();
  ktab_store.assign(nk, KernelTable());
  std::vector<double> G((size_t)nk * M, 0.0);
  for (int k = 0; k < nk; ++k)
    {
      KernelTable &T  = ktab_store[k];
      T.beta          = keys[k].first;
      T.kappa         = keys[k].second;
      const double nu = dim / 2. + T.beta;
      T.coe = 0.5 * std::pow(2.0, 1. - dim / 2. + T.beta) * std::pow(T.kappa, nu) / std::pow(numbers::PI, dim / 2.) /
              std::fabs(gsl_sf_gamma(-T.beta));
      T.nu2 = 2.0 * nu;
      T.k0  = T.coe * std::pow(2.0, nu - 1.0) * gsl_sf_gamma(nu) * std::pow(T.kappa, -nu);
      T.M   = M;
      // the table starts where the small-r asymptote is accurate to 1e-10
      T.t0 = std::log(std::min(r_min, 1e-5 / T.kappa));
      T.dt = (std::log(r_max) - T.t0) / (M - 1);
      // node values distributed over the ranks
      for (int m = rank; m < M; m += n_ranks)
        G[(size_t)k * M + m] = std::log(std::max(T.exact(std::exp(T.t0 + m * T.dt)), 1e-300));
    }
  MPI_Allreduce(MPI_IN_PLACE, G.data(), (int)G.size(), MPI_DOUBLE, MPI_SUM, comm);
  for (int k = 0; k < nk; ++k)
    ktab_store[k].g.assign(G.begin() + (size_t)k * M, G.begin() + (size_t)(k + 1) * M);
  ktab.assign(16 * 16, nullptr);
  for (int ab = 0; ab < 256; ++ab)
    if (key_of[ab] >= 0)
      ktab[ab] = &ktab_store[key_of[ab]];
  if (rank == 0)
    {
      std::mt19937_64 gen(7);
      double          err = 0, err_s = 0;
      for (int k = 0; k < nk; ++k)
        {
          const auto                            &T = ktab_store[k];
          std::uniform_real_distribution<double> U(T.t0 + 0.01, std::log(r_max) - 0.01);
          for (int m = 0; m < 2000; ++m)
            {
              const double r = std::exp(U(gen));
              const double e = T.exact(r);
              if (e > 1e-250)
                err = std::max(err, std::abs(T.value(r) - e) / e);
            }
          // below the table: small-r asymptote against the exact kernel
          for (double r = std::exp(T.t0) * 0.999; r > std::exp(T.t0) * 1e-3; r *= 0.5)
            {
              const double e = T.exact(r);
              err_s          = std::max(err_s, std::abs(T.value(r) - e) / e);
            }
        }
      std::cout << "[tlr] kernel tables: " << nk << " distinct (s, kappa) pairs for " << uis.size() * uis.size()
                << " user-index pairs, r in [" << r_min << ", " << r_max << "], " << M
                << " nodes, max rel. interpolation error " << err << ", small-r asymptote error " << err_s
                << std::endl;
    }
}


// Density rho(x_q) = sum over quadrature points y of non-attached cells of
// gamma(x_q, y) w_y (all cells of G, interior and exterior), for the locally
// owned interior cells, in the layout expected by assemble_far_field_mass().
template <int dim>
std::vector<double>
TLRLikelihood<dim>::direct_density()
{
  const unsigned int  n_owned = owned_serial.size();
  std::vector<double> qv((size_t)n_owned * n_q, 0.0);
  std::vector<std::vector<unsigned int>> v2c(this->serial_triangulation.n_vertices());
  for (unsigned int c = 0; c < n_cells; ++c)
    for (unsigned int v = 0; v < 3; ++v)
      v2c[c_vtx[3 * (size_t)c + v]].push_back(c);
  // Quadrature points grouped by the user index of their cell, so that one
  // kernel table is used for a whole contiguous sweep (cache locality and
  // SIMD, TLRKernels::group_sum).  gstart[c] = first index of cell c in its
  // group; the attached cells of a target cell get zero weight in a
  // thread-local copy of the weights.
  std::vector<std::vector<double>> gx(16), gy(16), gw(16);
  std::vector<size_t>              gstart(n_cells, 0);
  for (unsigned int c = 0; c < n_cells; ++c)
    {
      gstart[c] = gx[c_ui[c]].size();
      for (unsigned int q = 0; q < n_q; ++q)
        {
          const size_t j = (size_t)c * n_q + q;
          gx[c_ui[c]].push_back(cq_x[j]);
          gy[c_ui[c]].push_back(cq_y[j]);
          gw[c_ui[c]].push_back(cq_w[j]);
        }
    }
  // table views (row a = user index of the target cell, column u = source)
  std::vector<TLRKernels::TableView> view(256);
  for (int ab = 0; ab < 256; ++ab)
    if (ktab[ab])
      view[ab] = table_view(*ktab[ab]);
  // threads: the CPUs per MPI rank of the allocation
  int nthr = 1;
  if (const char *e = std::getenv("SLURM_CPUS_PER_TASK"))
    nthr = std::max(1, std::atoi(e));
#pragma omp parallel num_threads(nthr)
  {
    std::vector<char>                mark(n_cells, 0);
    std::vector<std::vector<double>> wl(gw);
#pragma omp for schedule(dynamic, 16)
    for (unsigned int lc = 0; lc < n_owned; ++lc)
      {
        const unsigned int c = owned_serial[lc];
        if (!c_interior[c])
          continue;
        std::vector<unsigned int> att;
        for (unsigned int v = 0; v < 3; ++v)
          for (const auto c2 : v2c[c_vtx[3 * (size_t)c + v]])
            if (!mark[c2])
              {
                mark[c2] = 1;
                att.push_back(c2);
              }
        for (const auto c2 : att)
          std::fill(wl[c_ui[c2]].begin() + gstart[c2], wl[c_ui[c2]].begin() + gstart[c2] + n_q, 0.0);
        const TLRKernels::TableView *row = &view[c_ui[c] * 16];
        for (unsigned int q = 0; q < n_q; ++q)
          {
            const double x = cq_x[(size_t)c * n_q + q], y = cq_y[(size_t)c * n_q + q];
            double       s = 0;
            for (unsigned int u = 0; u < 16; ++u)
              if (!gx[u].empty())
                s += TLRKernels::group_sum(row[u], x, y, gx[u].data(), gy[u].data(), wl[u].data(), gx[u].size());
            qv[(size_t)lc * n_q + q] = s;
          }
        for (const auto c2 : att)
          {
            mark[c2] = 0;
            std::copy(gw[c_ui[c2]].begin() + gstart[c2], gw[c_ui[c2]].begin() + gstart[c2] + n_q,
                      wl[c_ui[c2]].begin() + gstart[c2]);
          }
      }
  }
  return qv;
}


// A_t -= 2 K, K_ij = sum over non-attached pairs of interior cells T ~ i,
// T' ~ j of int_T int_T' phi_i(x) phi_j(y) gamma(x, y) (tile order, rank 0,
// threads over tile pairs; each cell-pair integral is computed once per tile
// pair and scattered to all its vertex pairs).
template <int dim>
void
TLRLikelihood<dim>::direct_far_field_K()
{
  const auto   t0 = Clock::now();
  const size_t NP = Np;
  std::vector<std::vector<unsigned int>> tile_cells(nb);
  double                                 hmax = 0;
  for (unsigned int c = 0; c < n_cells; ++c)
    if (c_interior[c])
      {
        int last = -1;
        int tiles[3];
        int nt = 0;
        for (unsigned int v = 0; v < 3; ++v)
          {
            const int p = c_vpos[3 * (size_t)c + v];
            if (p < 0)
              continue;
            const int I = p / b;
            bool      seen = false;
            for (int k = 0; k < nt; ++k)
              seen |= (tiles[k] == I);
            if (!seen)
              tiles[nt++] = I;
            last = I;
          }
        (void)last;
        for (int k = 0; k < nt; ++k)
          tile_cells[tiles[k]].push_back(c);
        for (unsigned int v = 0; v < 3; ++v)
          {
            const unsigned int vv = (v + 1) % 3;
            const auto         a  = this->serial_triangulation.get_vertices()[c_vtx[3 * (size_t)c + v]];
            const auto         bq = this->serial_triangulation.get_vertices()[c_vtx[3 * (size_t)c + vv]];
            hmax                  = std::max(hmax, a.distance(bq));
          }
      }
  (void)hmax;
  // Per tile: the quadrature points of its cells, sorted by the user index of
  // the cell (segments for the kernel tables), with weights, the local rows
  // (tile position - tile offset, -1 outside the tile) and shape values of the
  // three vertices, and the local cell index of each point.
  struct TilePoints
  {
    std::vector<double>       x, y, w, phi;
    std::vector<int>          row;  // 3 per point
    std::vector<unsigned int> cell; // serial cell of each point
    std::vector<unsigned int> ui;   // user index of each point
    std::vector<size_t>       seg;  // segment starts (size n_seg + 1)
    std::vector<unsigned int> seg_ui;
  };
  std::vector<TilePoints> tpts(nb);
#pragma omp parallel for schedule(dynamic, 1)
  for (int I = 0; I < nb; ++I)
    {
      TilePoints &P   = tpts[I];
      auto        cel = tile_cells[I];
      std::stable_sort(cel.begin(), cel.end(), [&](const unsigned int x1, const unsigned int x2) {
        return c_ui[x1] < c_ui[x2];
      });
      for (const auto c : cel)
        for (unsigned int q = 0; q < n_q; ++q)
          {
            const size_t j = (size_t)c * n_q + q;
            P.x.push_back(cq_x[j]);
            P.y.push_back(cq_y[j]);
            P.w.push_back(cq_w[j]);
            P.cell.push_back(c);
            P.ui.push_back(c_ui[c]);
            for (int v = 0; v < 3; ++v)
              {
                const int pv = c_vpos[3 * (size_t)c + v];
                P.row.push_back((pv >= 0 && pv / b == I) ? pv - I * b : -1);
                P.phi.push_back(phi_q[v * n_q + q]);
              }
          }
      for (size_t k = 0; k < P.ui.size(); ++k)
        if (k == 0 || P.ui[k] != P.ui[k - 1])
          {
            P.seg.push_back(k);
            P.seg_ui.push_back(P.ui[k]);
          }
      P.seg.push_back(P.ui.size());
    }
  std::vector<TLRKernels::TableView> view(256);
  for (int ab = 0; ab < 256; ++ab)
    if (ktab[ab])
      view[ab] = table_view(*ktab[ab]);
  std::vector<std::vector<unsigned int>> v2c(this->serial_triangulation.n_vertices());
  for (unsigned int c = 0; c < n_cells; ++c)
    for (unsigned int v = 0; v < 3; ++v)
      v2c[c_vtx[3 * (size_t)c + v]].push_back(c);
  std::vector<std::pair<int, int>> tp;
  for (int I = 0; I < nb; ++I)
    for (int J = 0; J <= I; ++J)
      tp.emplace_back(I, J);
#pragma omp parallel
  {
    std::vector<double> Kr((size_t)b * b); // row-major b x b block of K
    std::vector<double> r2, gv, h(b);
    std::vector<int>    first_pt(n_cells, -1); // serial cell -> first point in tile J (-1: not in J)
#pragma omp for schedule(dynamic, 1)
    for (size_t t = 0; t < tp.size(); ++t)
      {
        const int         I = tp[t].first, J = tp[t].second;
        const TilePoints &PI = tpts[I], &PJ = tpts[J];
        const size_t      nI = PI.x.size(), nJ = PJ.x.size();
        std::fill(Kr.begin(), Kr.end(), 0.0);
        r2.resize(nJ);
        gv.resize(nJ);
        for (size_t k = 0; k < nJ; k += n_q)
          first_pt[PJ.cell[k]] = (int)k;
        for (size_t p1 = 0; p1 < nI; ++p1)
          {
            const int *rw = &PI.row[3 * p1];
            if (rw[0] < 0 && rw[1] < 0 && rw[2] < 0)
              continue;
            const double x = PI.x[p1], y = PI.y[p1];
            for (size_t k = 0; k < nJ; ++k)
              {
                const double dx = x - PJ.x[k], dy = y - PJ.y[k];
                r2[k]           = dx * dx + dy * dy;
              }
            const unsigned int u1 = PI.ui[p1];
            for (size_t sg = 0; sg + 1 < PJ.seg.size(); ++sg)
              TLRKernels::values_r2(view[u1 * 16 + PJ.seg_ui[sg]], &r2[PJ.seg[sg]], &gv[PJ.seg[sg]],
                                    PJ.seg[sg + 1] - PJ.seg[sg]);
            for (size_t k = 0; k < nJ; ++k)
              gv[k] *= PJ.w[k];
            // attached cells (sharing a vertex with the cell of p1) are excluded
            const unsigned int c1 = PI.cell[p1];
            for (int v = 0; v < 3; ++v)
              for (const auto c2 : v2c[c_vtx[3 * (size_t)c1 + v]])
                if (first_pt[c2] >= 0)
                  for (unsigned int q = 0; q < n_q; ++q)
                    gv[first_pt[c2] + q] = 0.0;
            std::fill(h.begin(), h.end(), 0.0);
            for (size_t k = 0; k < nJ; ++k)
              {
                const int *cr = &PJ.row[3 * k];
                const double *ph = &PJ.phi[3 * k];
                const double  g  = gv[k];
                if (cr[0] >= 0)
                  h[cr[0]] += g * ph[0];
                if (cr[1] >= 0)
                  h[cr[1]] += g * ph[1];
                if (cr[2] >= 0)
                  h[cr[2]] += g * ph[2];
              }
            for (int a = 0; a < 3; ++a)
              if (rw[a] >= 0)
                {
                  const double f  = PI.phi[3 * p1 + a] * PI.w[p1];
                  double      *kr = &Kr[(size_t)rw[a] * b];
#pragma omp simd
                  for (int c = 0; c < b; ++c)
                    kr[c] += f * h[c];
                }
          }
        for (size_t k = 0; k < nJ; k += n_q)
          first_pt[PJ.cell[k]] = -1;
        const int I0 = I * b, J0 = J * b;
        for (int rr = 0; rr < b; ++rr)
          for (int cc = 0; cc < b; ++cc)
            {
              const double v = -2.0 * Kr[(size_t)rr * b + cc];
              A_t[(size_t)(I0 + rr) + NP * (size_t)(J0 + cc)] += v;
              if (I != J)
                A_t[(size_t)(J0 + cc) + NP * (size_t)(I0 + rr)] += v;
            }
      }
  }
  sec_K = seconds_since(t0);
  size_t ncells_tiles = 0;
  for (const auto &tc : tile_cells)
    ncells_tiles += tc.size();
  std::cout << "[tlr] direct far-field coupling: " << tp.size() << " tile pairs, " << ncells_tiles
            << " tile-cell entries, " << sec_K << " s (density " << sec_density << " s, near field " << sec_near << " s)" << std::endl;
}


template <int dim>
std::vector<double>
TLRLikelihood<dim>::sample_at_observations(const int n, const unsigned long long seed)
{
  AssertThrow(rank == 0 && outer_ready, ExcMessage("sampling requires a completed outer() on rank 0"));
  set_threads_tlr_phase();
  const auto   t0 = Clock::now();
  const size_t NP = Np;
  std::vector<double> L;
  if (tlr_route)
    expand_dense_A(L); // dense A from TLR(A~) (eps_tiles)
  else
    L = A_t;
  const int ierr = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', Np, L.data(), Np);
  AssertThrow(ierr == 0, ExcMessage("dense Cholesky of A failed in sampling"));
  {
    // free validation of the TLR log det A at full size (dummies have A = 1)
    double ldd = 0;
    for (int p = 0; p < Np; ++p)
      ldd += std::log(L[p + NP * p]);
    info.logdetA_dense = 2.0 * ldd;
    std::cout << "[tlr] log det A: TLR " << std::setprecision(14) << info.logdetA << "  dense " << info.logdetA_dense
              << "  diff " << info.logdetA - info.logdetA_dense << "  (dense potrf " << std::setprecision(4)
              << seconds_since(t0) << " s)" << std::endl;
  }
  std::vector<double> B(NP * n, 0.0);
  std::mt19937_64                  g(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int c = 0; c < n; ++c)
    for (int p = 0; p < Np; ++p)
      {
        const double z = nd(g); // drawn for every position: independent of the padding
        if (free_of_pos[p] >= 0)
          B[p + NP * c] = z / std::sqrt(minv[p]); // M^{1/2} z, lumped mass m = 1/minv
      }
  LAPACKE_dpotrs(LAPACK_COL_MAJOR, 'L', Np, n, L.data(), Np, B.data(), Np);
  // observation values (u at the observation points, located order = obs_raw)
  std::vector<double> out((size_t)n_o * n, 0.0);
  for (int c = 0; c < n; ++c)
    for (size_t i = 0; i < obs_H.size(); ++i)
      {
        double v = 0;
        for (const auto &e : obs_H[i])
          v += e.second * B[(size_t)e.first + NP * c];
        out[i + (size_t)n_o * c] = v;
      }
  std::cout << "[tlr] " << n << " samples of u at the " << n_o << " observation points in " << seconds_since(t0)
            << " s" << std::endl;
  return out;
}


// ----------------------------------------------------------------------------
// "h2" route: TLR(A~) tile by tile (rank 0).  A = (sparse near field, mass,
// complement) - 2 K.  The tiles of K of admissible tile pairs come from the
// tensor Chebyshev interpolation of the kernel of every pair of user indices
// on the quadrature-point boxes of the two tiles (the low-rank form of the
// admissible blocks of the region-aware H2 matrix), those of the other tile
// pairs from the quadrature of direct_far_field_K.  No dense A is formed.
// ----------------------------------------------------------------------------
namespace
{
  // Chebyshev points of the first kind on [lo, hi] (as H2OPUS's BoxEntryGen)
  void
  cheb_nodes(const double lo, const double hi, const int p, std::vector<double> &x)
  {
    x.resize(p);
    for (int i = 0; i < p; ++i)
      x[i] = 0.5 * (lo + hi) + 0.5 * (hi - lo) * std::cos((2.0 * i + 1.0) / (2.0 * p) * M_PI);
  }

  // Lagrange basis polynomials of the nodes x at t
  void
  lagrange_values(const std::vector<double> &x, const double t, double *l)
  {
    const int p = x.size();
    for (int i = 0; i < p; ++i)
      {
        double v = 1.0;
        for (int k = 0; k < p; ++k)
          if (k != i)
            v *= (t - x[k]) / (x[i] - x[k]);
        l[i] = v;
      }
  }
} // namespace


template <int dim>
void
TLRLikelihood<dim>::prepare_tile_geometry()
{
  const auto   t0  = Clock::now();
  auto         prm = this->get_parameters();
  cheb_p           = settings.tile_cheb > 0 ? settings.tile_cheb : (int)prm->hmatrix_parameters.n_slices;
  const double eta = settings.tile_eta > 0 ? settings.tile_eta : prm->hmatrix_parameters.eta;
  const int    p = cheb_p, p2 = p * p;
  AssertThrow(p >= 2, ExcMessage("at least 2 Chebyshev points per dimension"));

  // interior cells touching each tile (as in direct_far_field_K), longest edge
  std::vector<std::vector<unsigned int>> tile_cells(nb);
  double                                 hmax  = 0;
  const auto                            &verts = this->serial_triangulation.get_vertices();
  for (unsigned int c = 0; c < n_cells; ++c)
    if (c_interior[c])
      {
        int tiles[3], nt = 0;
        for (unsigned int v = 0; v < 3; ++v)
          {
            const int pv = c_vpos[3 * (size_t)c + v];
            if (pv < 0)
              continue;
            const int I    = pv / b;
            bool      seen = false;
            for (int k = 0; k < nt; ++k)
              seen |= (tiles[k] == I);
            if (!seen)
              tiles[nt++] = I;
          }
        for (int k = 0; k < nt; ++k)
          tile_cells[tiles[k]].push_back(c);
        for (unsigned int v = 0; v < 3; ++v)
          hmax = std::max(hmax,
                          verts[c_vtx[3 * (size_t)c + v]].distance(verts[c_vtx[3 * (size_t)c + (v + 1) % 3]]));
      }
  v2c_all.assign(this->serial_triangulation.n_vertices(), std::vector<unsigned int>());
  for (unsigned int c = 0; c < n_cells; ++c)
    for (unsigned int v = 0; v < 3; ++v)
      v2c_all[c_vtx[3 * (size_t)c + v]].push_back(c);

  tqp.assign(nb, TileQP());
#pragma omp parallel for schedule(dynamic, 1)
  for (int I = 0; I < nb; ++I)
    {
      TileQP &P   = tqp[I];
      auto    cel = tile_cells[I];
      std::stable_sort(cel.begin(), cel.end(), [&](const unsigned int x1, const unsigned int x2) {
        return c_ui[x1] < c_ui[x2];
      });
      for (const auto c : cel)
        for (unsigned int q = 0; q < n_q; ++q)
          {
            const size_t j = (size_t)c * n_q + q;
            P.x.push_back(cq_x[j]);
            P.y.push_back(cq_y[j]);
            P.w.push_back(cq_w[j]);
            P.cell.push_back(c);
            P.ui.push_back(c_ui[c]);
            for (int v = 0; v < 3; ++v)
              {
                const int pv = c_vpos[3 * (size_t)c + v];
                P.row.push_back((pv >= 0 && pv / b == I) ? pv - I * b : -1);
                P.phi.push_back(phi_q[v * n_q + q]);
              }
          }
      for (size_t k = 0; k < P.ui.size(); ++k)
        if (k == 0 || P.ui[k] != P.ui[k - 1])
          {
            P.seg.push_back(k);
            P.seg_ui.push_back(P.ui[k]);
          }
      P.seg.push_back(P.ui.size());
      if (P.x.empty())
        continue;
      // bounding box of the quadrature points and its Chebyshev grid
      P.box[0] = P.box[2] = 1e300;
      P.box[1] = P.box[3] = -1e300;
      for (size_t k = 0; k < P.x.size(); ++k)
        {
          P.box[0] = std::min(P.box[0], P.x[k]);
          P.box[1] = std::max(P.box[1], P.x[k]);
          P.box[2] = std::min(P.box[2], P.y[k]);
          P.box[3] = std::max(P.box[3], P.y[k]);
        }
      const double wmin = 1e-6 * std::max({P.box[1] - P.box[0], P.box[3] - P.box[2], hmax});
      for (int d = 0; d < 2; ++d)
        if (P.box[2 * d + 1] - P.box[2 * d] < wmin)
          {
            P.box[2 * d] -= 0.5 * wmin;
            P.box[2 * d + 1] += 0.5 * wmin;
          }
      cheb_nodes(P.box[0], P.box[1], p, P.cx);
      cheb_nodes(P.box[2], P.box[3], p, P.cy);
      // Galerkin basis: Phi(row, s p^2 + ix + p iy) = sum over the points of
      // the user-index segment s of phi_row w L_ix(x) L_iy(y)
      P.Phi.assign((size_t)b * p2 * P.seg_ui.size(), 0.0);
      std::vector<double> lx(p), ly(p);
      for (size_t sg = 0; sg + 1 < P.seg.size(); ++sg)
        for (size_t k = P.seg[sg]; k < P.seg[sg + 1]; ++k)
          {
            lagrange_values(P.cx, P.x[k], lx.data());
            lagrange_values(P.cy, P.y[k], ly.data());
            for (int a = 0; a < 3; ++a)
              {
                const int r = P.row[3 * k + a];
                if (r < 0)
                  continue;
                const double f   = P.phi[3 * k + a] * P.w[k];
                double      *col = &P.Phi[r + (size_t)b * (sg * p2)];
                for (int iy = 0; iy < p; ++iy)
                  {
                    const double fy = f * ly[iy];
                    for (int ix = 0; ix < p; ++ix)
                      col[(size_t)b * (ix + p * iy)] += fy * lx[ix];
                  }
              }
          }
    }

  // tile pairs (I >= J): admissible (far) if the quadrature-point boxes are
  // separated by more than 2.5 h_max (no attached cells) and max(diam) <= eta
  // dist; tiles without cells (padding) give zero far tiles
  near_pairs.clear();
  far_pairs.clear();
  for (int I = 0; I < nb; ++I)
    for (int J = 0; J <= I; ++J)
      {
        if (I == J)
          {
            near_pairs.emplace_back(I, J);
            continue;
          }
        const TileQP &A = tqp[I], &B = tqp[J];
        if (A.x.empty() || B.x.empty())
          {
            far_pairs.emplace_back(I, J);
            continue;
          }
        const double dx   = std::max({0.0, A.box[0] - B.box[1], B.box[0] - A.box[1]});
        const double dy   = std::max({0.0, A.box[2] - B.box[3], B.box[2] - A.box[3]});
        const double dist = std::sqrt(dx * dx + dy * dy);
        const double dI   = std::hypot(A.box[1] - A.box[0], A.box[3] - A.box[2]);
        const double dJ   = std::hypot(B.box[1] - B.box[0], B.box[3] - B.box[2]);
        if (dist > 2.5 * hmax && std::max(dI, dJ) <= eta * dist)
          far_pairs.emplace_back(I, J);
        else
          near_pairs.emplace_back(I, J);
      }
  tile_geometry_ready = true;
  size_t npts = 0, nseg = 0;
  for (const auto &P : tqp)
    {
      npts += P.x.size();
      nseg += P.seg_ui.size();
    }
  std::cout << "[tlr] h2 tiles: " << nb << " tiles, " << npts << " tile quadrature points, " << (double)nseg / nb
            << " user indices per tile; " << far_pairs.size() << " admissible tile pairs (Chebyshev " << p << " x "
            << p << ", eta " << eta << "), " << near_pairs.size() << " near tile pairs incl. the diagonal ("
            << seconds_since(t0) << " s)" << std::endl;
}


template <int dim>
void
TLRLikelihood<dim>::near_tile_K(const int                    I,
                                const int                    J,
                                const TLRKernels::TableView *view,
                                double                      *Kr,
                                std::vector<double>         &r2,
                                std::vector<double>         &gv,
                                std::vector<double>         &h,
                                std::vector<int>            &first_pt) const
{
  // the per-tile-pair loop of direct_far_field_K (same operations)
  const TileQP &PI = tqp[I], &PJ = tqp[J];
  const size_t  nI = PI.x.size(), nJ = PJ.x.size();
  std::fill(Kr, Kr + (size_t)b * b, 0.0);
  r2.resize(nJ);
  gv.resize(nJ);
  h.resize(b);
  for (size_t k = 0; k < nJ; k += n_q)
    first_pt[PJ.cell[k]] = (int)k;
  for (size_t p1 = 0; p1 < nI; ++p1)
    {
      const int *rw = &PI.row[3 * p1];
      if (rw[0] < 0 && rw[1] < 0 && rw[2] < 0)
        continue;
      const double x = PI.x[p1], y = PI.y[p1];
      for (size_t k = 0; k < nJ; ++k)
        {
          const double dx = x - PJ.x[k], dy = y - PJ.y[k];
          r2[k]           = dx * dx + dy * dy;
        }
      const unsigned int u1 = PI.ui[p1];
      for (size_t sg = 0; sg + 1 < PJ.seg.size(); ++sg)
        TLRKernels::values_r2(view[u1 * 16 + PJ.seg_ui[sg]], &r2[PJ.seg[sg]], &gv[PJ.seg[sg]],
                              PJ.seg[sg + 1] - PJ.seg[sg]);
      for (size_t k = 0; k < nJ; ++k)
        gv[k] *= PJ.w[k];
      // attached cells (sharing a vertex with the cell of p1) are excluded
      const unsigned int c1 = PI.cell[p1];
      for (int v = 0; v < 3; ++v)
        for (const auto c2 : v2c_all[c_vtx[3 * (size_t)c1 + v]])
          if (first_pt[c2] >= 0)
            for (unsigned int q = 0; q < n_q; ++q)
              gv[first_pt[c2] + q] = 0.0;
      std::fill(h.begin(), h.end(), 0.0);
      for (size_t k = 0; k < nJ; ++k)
        {
          const int    *cr = &PJ.row[3 * k];
          const double *ph = &PJ.phi[3 * k];
          const double  g  = gv[k];
          if (cr[0] >= 0)
            h[cr[0]] += g * ph[0];
          if (cr[1] >= 0)
            h[cr[1]] += g * ph[1];
          if (cr[2] >= 0)
            h[cr[2]] += g * ph[2];
        }
      for (int a = 0; a < 3; ++a)
        if (rw[a] >= 0)
          {
            const double f  = PI.phi[3 * p1 + a] * PI.w[p1];
            double      *kr = &Kr[(size_t)rw[a] * b];
#pragma omp simd
            for (int c = 0; c < b; ++c)
              kr[c] += f * h[c];
          }
    }
  for (size_t k = 0; k < nJ; k += n_q)
    first_pt[PJ.cell[k]] = -1;
}


// TLR(A~) of the h2 route (collective: the sparse part is gathered; the tiles
// are built on rank 0 with the threads of the TLR phase).
template <int dim>
void
TLRLikelihood<dim>::build_tlr_A()
{
  // Sparse part (near field, far-field mass, complement) as tile-order
  // triplets on rank 0, as in extract_dense_A().
  std::vector<double> trip;
  auto add_matrix = [&](const TrilinosWrappers::SparseMatrix &M) {
    if (M.m() == 0)
      return;
    for (const auto i : this->locally_owned_dofs)
      {
        const int fi = free_index_of_dof[i];
        if (fi < 0)
          continue;
        for (auto it = M.begin(i); it != M.end(i); ++it)
          {
            const int fj = free_index_of_dof[it->column()];
            if (fj < 0)
              continue;
            trip.push_back(pos_of_free[fi]);
            trip.push_back(pos_of_free[fj]);
            trip.push_back(it->value());
          }
      }
  };
  add_matrix(this->near_field_matrix);
  add_matrix(this->far_field_matrix);
  if (this->get_parameters()->triangulation_parameters.nonlocal_boundary_condition == false)
    add_matrix(this->complement_matrix);
  const auto trips = Utilities::MPI::gather(comm, trip, 0);
  if (rank != 0)
    return;

  set_threads_tlr_phase();
  const auto t0 = Clock::now();
  if (!tile_geometry_ready)
    prepare_tile_geometry();
  const double sec_geom = seconds_since(t0);
  const size_t bb       = (size_t)b * b;
  const int    p = cheb_p, p2 = p * p;
  std::vector<TLRKernels::TableView> view(256);
  for (int ab = 0; ab < 256; ++ab)
    if (ktab[ab])
      view[ab] = table_view(*ktab[ab]);

  // 1. near tiles of A (incl. the diagonal), column-major: -2 K by quadrature
  const auto                       tn     = Clock::now();
  const size_t                     n_near = near_pairs.size();
  std::vector<std::vector<double>> NT(n_near);
  std::vector<int>                 near_of((size_t)nb * nb, -1);
  for (size_t t = 0; t < n_near; ++t)
    near_of[near_pairs[t].first + (size_t)nb * near_pairs[t].second] = (int)t;
#pragma omp parallel
  {
    std::vector<double> Kr(bb), r2, gv, h;
    std::vector<int>    first_pt(n_cells, -1);
#pragma omp for schedule(dynamic, 1)
    for (size_t t = 0; t < n_near; ++t)
      {
        const int I = near_pairs[t].first, J = near_pairs[t].second;
        near_tile_K(I, J, view.data(), Kr.data(), r2, gv, h, first_pt);
        NT[t].resize(bb);
        double *T = NT[t].data();
        for (int rr = 0; rr < b; ++rr)
          for (int cc = 0; cc < b; ++cc)
            T[rr + (size_t)b * cc] = -2.0 * Kr[(size_t)rr * b + cc];
      }
  }
  sec_tiles_near = seconds_since(tn);

  // 2. sparse part, symmetrized as in extract_dense_A(); padding decoupled
  for (const auto &tr : trips)
    for (size_t k = 0; k + 2 < tr.size(); k += 3)
      {
        const int    pp = (int)(tr[k] + 0.5), q = (int)(tr[k + 1] + 0.5);
        const double v  = tr[k + 2];
        const int    I = pp / b, J = q / b;
        const int    t = near_of[std::max(I, J) + (size_t)nb * std::min(I, J)];
        AssertThrow(t >= 0, ExcMessage("sparse entry of A in an admissible tile pair"));
        if (I == J)
          NT[t][(pp % b) + (size_t)b * (q % b)] += v;
        else if (I > J)
          NT[t][(pp % b) + (size_t)b * (q % b)] += 0.5 * v;
        else
          NT[t][(q % b) + (size_t)b * (pp % b)] += 0.5 * v;
      }
  dA.assign(Np, 1.0);
  sum_log_diagA = 0;
  At.nb         = nb;
  At.b          = b;
  At.D.assign(nb, std::vector<double>());
  At.U.assign((size_t)nb * nb, std::vector<double>());
  At.V.assign((size_t)nb * nb, std::vector<double>());
  At.R.assign((size_t)nb * nb, 0);
  for (int I = 0; I < nb; ++I)
    {
      double *D = NT[near_of[I + (size_t)nb * I]].data();
      for (int c = 0; c < b; ++c)
        for (int r = 0; r < c; ++r)
          {
            const double v       = 0.5 * (D[r + (size_t)b * c] + D[c + (size_t)b * r]);
            D[r + (size_t)b * c] = v;
            D[c + (size_t)b * r] = v;
          }
      for (int a = 0; a < b; ++a)
        {
          const int pos = I * b + a;
          if (free_of_pos[pos] < 0)
            D[a + (size_t)b * a] = 1.0;
          const double d = D[a + (size_t)b * a];
          AssertThrow(d > 0, ExcMessage("non-positive diagonal entry of A"));
          dA[pos] = std::sqrt(d);
          if (free_of_pos[pos] >= 0)
            sum_log_diagA += std::log(d);
        }
    }

  // 3. TLR(A~): exact diagonal tiles; near off-diagonal tiles by SVD
  for (int I = 0; I < nb; ++I)
    {
      std::vector<double> &D = NT[near_of[I + (size_t)nb * I]];
      for (int c = 0; c < b; ++c)
        for (int r = 0; r < b; ++r)
          D[r + (size_t)b * c] /= dA[I * b + r] * dA[I * b + c];
      At.D[I] = std::move(D);
    }
  const auto          ts = Clock::now();
  std::vector<size_t> offd;
  for (size_t t = 0; t < n_near; ++t)
    if (near_pairs[t].first != near_pairs[t].second)
      offd.push_back(t);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
    for (size_t k = 0; k < offd.size(); ++k)
      {
        const size_t t = offd[k];
        const int    I = near_pairs[t].first, J = near_pairs[t].second;
        double      *T = NT[t].data();
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < b; ++r)
            T[r + (size_t)b * c] /= dA[I * b + r] * dA[J * b + c];
        const size_t id    = (size_t)I + (size_t)nb * J;
        const int    guess = near_rank_guess.empty() ? 48 : near_rank_guess[id] + 16;
        At.R[id] = compress_dense_rand(b, T, settings.eps_tiles, guess, (int)id, 20261124ULL, At.U[id], At.V[id]);
        std::vector<double>().swap(NT[t]);
      }
    mkl_set_num_threads_local(0);
  }
  sec_tiles_svd = seconds_since(ts);
  NT.clear();
  // ranks of the near tiles: initial widths of the next outer step
  near_rank_guess.assign((size_t)nb * nb, 0);
  for (const size_t t : offd)
    {
      const size_t id     = (size_t)near_pairs[t].first + (size_t)nb * near_pairs[t].second;
      near_rank_guess[id] = At.R[id];
    }

  // 4. admissible tiles: A~_IJ = -2 (Da_I^{-1} Phi_I) G (Da_J^{-1} Phi_J)^T
  //    with G the kernels of the user-index pairs at the Chebyshev node
  //    pairs; Da^{-1} Phi = Q R once per tile, the core -2 R_I G R_J^T
  //    recompressed by SVD to eps_tiles.
  const auto                       tf = Clock::now();
  std::vector<std::vector<double>> Qb(nb), Rb(nb);
  std::vector<int>                 mq(nb, 0), nq(nb, 0);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
    for (int I = 0; I < nb; ++I)
      {
        const TileQP &P = tqp[I];
        const int     n = p2 * (int)P.seg_ui.size();
        nq[I]           = n;
        if (n == 0)
          continue;
        std::vector<double> Psi(P.Phi);
        for (int c = 0; c < n; ++c)
          for (int r = 0; r < b; ++r)
            Psi[r + (size_t)b * c] /= dA[I * b + r];
        const int           m = std::min(b, n);
        std::vector<double> tau(m);
        LAPACKE_dgeqrf(LAPACK_COL_MAJOR, b, n, Psi.data(), b, tau.data());
        Rb[I].assign((size_t)m * n, 0.0);
        for (int c = 0; c < n; ++c)
          for (int r = 0; r <= std::min(c, m - 1); ++r)
            Rb[I][r + (size_t)m * c] = Psi[r + (size_t)b * c];
        LAPACKE_dorgqr(LAPACK_COL_MAJOR, b, m, m, Psi.data(), b, tau.data());
        Psi.resize((size_t)b * m);
        Qb[I] = std::move(Psi);
        mq[I] = m;
      }
    mkl_set_num_threads_local(0);
  }
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> r2v((size_t)p2 * p2), gtmp((size_t)p2 * p2), G, tmp, C, S, W, Zt, WS;
#pragma omp for schedule(dynamic, 4)
    for (size_t t = 0; t < far_pairs.size(); ++t)
      {
        const int    I = far_pairs[t].first, J = far_pairs[t].second;
        const size_t id = (size_t)I + (size_t)nb * J;
        At.R[id]        = 0;
        if (nq[I] == 0 || nq[J] == 0)
          continue;
        const TileQP &PI = tqp[I], &PJ = tqp[J];
        for (int n2 = 0; n2 < p2; ++n2)
          {
            const double yx = PJ.cx[n2 % p], yy = PJ.cy[n2 / p];
            for (int m2 = 0; m2 < p2; ++m2)
              {
                const double dx = PI.cx[m2 % p] - yx, dy = PI.cy[m2 / p] - yy;
                r2v[m2 + (size_t)p2 * n2] = dx * dx + dy * dy;
              }
          }
        const int NI = nq[I], NJ = nq[J], nI = PI.seg_ui.size(), nJ = PJ.seg_ui.size();
        G.resize((size_t)NI * NJ);
        for (int a = 0; a < nI; ++a)
          for (int c = 0; c < nJ; ++c)
            {
              TLRKernels::values_r2(view[PI.seg_ui[a] * 16 + PJ.seg_ui[c]], r2v.data(), gtmp.data(),
                                    (size_t)p2 * p2);
              for (int n2 = 0; n2 < p2; ++n2)
                std::copy(&gtmp[(size_t)p2 * n2], &gtmp[(size_t)p2 * n2] + p2,
                          &G[(size_t)a * p2 + (size_t)NI * ((size_t)c * p2 + n2)]);
            }
        const int mI = mq[I], mJ = mq[J];
        tmp.resize((size_t)NI * mJ);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, NI, mJ, NJ, 1.0, G.data(), NI, Rb[J].data(), mJ, 0.0,
                    tmp.data(), NI);
        C.resize((size_t)mI * mJ);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, mI, mJ, NI, -2.0, Rb[I].data(), mI, tmp.data(), NI,
                    0.0, C.data(), mI);
        const int k = std::min(mI, mJ);
        S.resize(k);
        W.resize((size_t)mI * k);
        Zt.resize((size_t)k * mJ);
        LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', mI, mJ, C.data(), mI, S.data(), W.data(), mI, Zt.data(), k);
        int r = 0;
        while (r < k && S[r] > settings.eps_tiles)
          ++r;
        if (r == 0)
          continue;
        WS.resize((size_t)mI * r);
        for (int c = 0; c < r; ++c)
          for (int i = 0; i < mI; ++i)
            WS[i + (size_t)mI * c] = W[i + (size_t)mI * c] * S[c];
        At.U[id].assign((size_t)b * r, 0.0);
        At.V[id].assign((size_t)b * r, 0.0);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, r, mI, 1.0, Qb[I].data(), b, WS.data(), mI, 0.0,
                    At.U[id].data(), b);
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, r, mJ, 1.0, Qb[J].data(), b, Zt.data(), k, 0.0,
                    At.V[id].data(), b);
        At.R[id] = r;
      }
    mkl_set_num_threads_local(0);
  }
  sec_tiles_far = seconds_since(tf);

  // 5. validation: sampled admissible tiles against the quadrature
  if (settings.dense_check && !far_pairs.empty())
    {
      const int nchk = std::min<int>(32, far_pairs.size());
      double    emax = 0, erel = 0;
#pragma omp parallel
      {
        mkl_set_num_threads_local(1);
        std::vector<double> Kr(bb), T(bb), r2, gv, h;
        std::vector<int>    first_pt(n_cells, -1);
#pragma omp for schedule(dynamic, 1) reduction(max : emax, erel)
        for (int c = 0; c < nchk; ++c)
          {
            const size_t t = (size_t)c * far_pairs.size() / nchk;
            const int    I = far_pairs[t].first, J = far_pairs[t].second;
            near_tile_K(I, J, view.data(), Kr.data(), r2, gv, h, first_pt);
            const size_t id = (size_t)I + (size_t)nb * J;
            std::fill(T.begin(), T.end(), 0.0);
            if (At.R[id] > 0)
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, At.R[id], 1.0, At.U[id].data(), b,
                          At.V[id].data(), b, 0.0, T.data(), b);
            double tmax = 0, dmax = 0;
            for (int rr = 0; rr < b; ++rr)
              for (int cc = 0; cc < b; ++cc)
                {
                  const double ex = -2.0 * Kr[(size_t)rr * b + cc] / (dA[I * b + rr] * dA[J * b + cc]);
                  tmax            = std::max(tmax, std::abs(ex));
                  dmax            = std::max(dmax, std::abs(ex - T[rr + (size_t)b * cc]));
                }
            emax = std::max(emax, dmax);
            erel = std::max(erel, tmax > 0 ? dmax / tmax : 0.0);
          }
        mkl_set_num_threads_local(0);
      }
      std::cout << "[tlr] admissible tiles against the quadrature (" << nchk << " sampled pairs): max |dA~| = " << emax
                << " (unit diagonal), max relative to the tile " << erel << std::endl;
    }

  build_product_layout();
  double rs_far = 0, rs_near = 0, mem = (double)nb * bb;
  int    rm_far = 0, rm_near = 0;
  for (const auto &pr : far_pairs)
    {
      const int r = At.R[(size_t)pr.first + (size_t)nb * pr.second];
      rs_far += r;
      rm_far = std::max(rm_far, r);
      mem += 2.0 * b * r;
    }
  for (const size_t t : offd)
    {
      const int r = At.R[(size_t)near_pairs[t].first + (size_t)nb * near_pairs[t].second];
      rs_near += r;
      rm_near = std::max(rm_near, r);
      mem += 2.0 * b * r;
    }
  std::cout << "[tlr] TLR(A) tiles (eps " << settings.eps_tiles << "): " << far_pairs.size()
            << " admissible by interpolation (rank mean " << (far_pairs.empty() ? 0.0 : rs_far / far_pairs.size())
            << " max " << rm_far << ", " << sec_tiles_far << " s), " << offd.size()
            << " near off-diagonal by quadrature (rank mean " << (offd.empty() ? 0.0 : rs_near / offd.size())
            << " max " << rm_near << "; quadrature incl. the " << nb << " diagonal tiles " << sec_tiles_near
            << " s, randomized compression " << sec_tiles_svd << " s), " << mem * 8 / 1e9 << " GB, total " << seconds_since(t0)
            << " s (geometry " << sec_geom << " s)" << std::endl;
}


// For every tile s: the factors on the side of s of all off-diagonal tiles
// touching s, side by side (tile (s, k), k < s: U; tile (i, s), i > s: V).
template <int dim>
void
TLRLikelihood<dim>::build_product_layout()
{
  std::vector<int> offU((size_t)nb * nb, -1), offV((size_t)nb * nb, -1);
  F_rho.assign(nb, 0);
  for (int s = 0; s < nb; ++s)
    {
      int off = 0;
      for (int k = 0; k < s; ++k)
        {
          const size_t id = (size_t)s + (size_t)nb * k;
          if (At.R[id] > 0)
            {
              offU[id] = off;
              off += At.R[id];
            }
        }
      for (int i = s + 1; i < nb; ++i)
        {
          const size_t id = (size_t)i + (size_t)nb * s;
          if (At.R[id] > 0)
            {
              offV[id] = off;
              off += At.R[id];
            }
        }
      F_rho[s] = off;
    }
  F_cat.assign(nb, std::vector<double>());
  F_seg.assign(nb, std::vector<ProductSegment>());
#pragma omp parallel for schedule(dynamic, 1)
  for (int s = 0; s < nb; ++s)
    {
      F_cat[s].resize((size_t)b * F_rho[s]);
      for (int k = 0; k < s; ++k)
        {
          const size_t id = (size_t)s + (size_t)nb * k;
          const int    r  = At.R[id];
          if (r == 0)
            continue;
          std::copy(At.U[id].begin(), At.U[id].end(), F_cat[s].begin() + (size_t)b * offU[id]);
          F_seg[s].push_back({k, offU[id], offV[id], r});
        }
      for (int i = s + 1; i < nb; ++i)
        {
          const size_t id = (size_t)i + (size_t)nb * s;
          const int    r  = At.R[id];
          if (r == 0)
            continue;
          std::copy(At.V[id].begin(), At.V[id].end(), F_cat[s].begin() + (size_t)b * offV[id]);
          F_seg[s].push_back({i, offV[id], offU[id], r});
        }
    }
}


// Out = A~ In:  Out_t = D_t In_t + sum over the off-diagonal tiles touching t
// of (t-side factor) (partner-side factor)^T In_partner, as two GEMMs per
// tile: T_s = F_s^T In_s, then Out_t = D_t In_t + F_t G_t with G_t gathered
// from the T of the partners.  Columns in chunks; tasks (tile, 256 columns).
template <int dim>
void
TLRLikelihood<dim>::tlr_apply(const int K, const double *In, const int ldi, double *Out, const int ldo) const
{
  if (K <= 0)
    return;
  // column chunks: the partial products T of one chunk take <= ~8 GB
  size_t rho_sum = 0;
  for (int s = 0; s < nb; ++s)
    rho_sum += F_rho[s];
  const int wb = 256;
  const int cw = std::min<long>(K, std::max<long>(wb, std::min<long>(4096, (long)(1e9 / std::max<size_t>(rho_sum, 1)) / wb * wb)));
  std::vector<std::vector<double>> T(nb);
  for (int c0 = 0; c0 < K; c0 += cw)
    {
      const int w = std::min(cw, K - c0), nsub = (w + wb - 1) / wb;
      for (int s = 0; s < nb; ++s)
        T[s].resize((size_t)F_rho[s] * w);
#pragma omp parallel
      {
        mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < nb * nsub; ++task)
          {
            const int s = task / nsub, k0 = (task % nsub) * wb, kw = std::min(wb, w - k0);
            if (F_rho[s] > 0)
              cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, F_rho[s], kw, b, 1.0, F_cat[s].data(), b,
                          In + (size_t)s * b + (size_t)ldi * (c0 + k0), ldi, 0.0,
                          T[s].data() + (size_t)F_rho[s] * k0, F_rho[s]);
          }
        std::vector<double> Gt;
#pragma omp for schedule(dynamic, 1)
        for (int task = 0; task < nb * nsub; ++task)
          {
            const int t = task / nsub, k0 = (task % nsub) * wb, kw = std::min(wb, w - k0);
            double   *O = Out + (size_t)t * b + (size_t)ldo * (c0 + k0);
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, kw, b, 1.0, At.D[t].data(), b,
                        In + (size_t)t * b + (size_t)ldi * (c0 + k0), ldi, 0.0, O, ldo);
            const int rho = F_rho[t];
            if (rho == 0)
              continue;
            Gt.resize((size_t)rho * kw);
            for (const auto &sg : F_seg[t])
              {
                const int     rp  = F_rho[sg.partner];
                const double *src = T[sg.partner].data() + (size_t)rp * k0 + sg.off_partner;
                for (int c = 0; c < kw; ++c)
                  std::copy(src + (size_t)rp * c, src + (size_t)rp * c + sg.rank,
                            Gt.data() + (size_t)rho * c + sg.off_self);
              }
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, kw, rho, 1.0, F_cat[t].data(), b, Gt.data(),
                        rho, 1.0, O, ldo);
          }
        mkl_set_num_threads_local(0);
      }
    }
}


// Out = A~(:, tile j) In (In: b x K).  Rows of tile j: D_j In; rows of a
// partner tile i of j: (i-side factor) (j-side factor)^T In; other rows: 0.
template <int dim>
void
TLRLikelihood<dim>::tlr_apply_block_column(const int     j,
                                           const int     K,
                                           const double *In,
                                           const int     ldi,
                                           double       *Out,
                                           const int     ldo) const
{
  const int           rho = F_rho[j];
  std::vector<double> T((size_t)std::max(rho, 1) * K);
  if (rho > 0)
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, rho, K, b, 1.0, F_cat[j].data(), b, In, ldi, 0.0,
                T.data(), rho);
  std::vector<int> seg_of(nb, -1);
  for (size_t k = 0; k < F_seg[j].size(); ++k)
    seg_of[F_seg[j][k].partner] = (int)k;
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
#pragma omp for schedule(dynamic, 1)
    for (int i = 0; i < nb; ++i)
      {
        double *O = Out + (size_t)i * b;
        if (i == j)
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, K, b, 1.0, At.D[j].data(), b, In, ldi, 0.0, O,
                      ldo);
        else if (seg_of[i] < 0)
          for (int c = 0; c < K; ++c)
            std::fill(O + (size_t)ldo * c, O + (size_t)ldo * c + b, 0.0);
        else
          {
            const auto &sg = F_seg[j][seg_of[i]];
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, K, sg.rank, 1.0,
                        F_cat[i].data() + (size_t)b * sg.off_partner, b, T.data() + sg.off_self, rho, 0.0, O, ldo);
          }
      }
    mkl_set_num_threads_local(0);
  }
}


// Exact diagonal tiles of Q = A M^{-1} A = Da A~ W A~ Da, W = Da M^{-1} Da,
// from TLR(A~):  Q_jj = Da_j C_j Da_j with C_j = D_j W_j D_j + sum over the
// off-diagonal tiles touching j of (j-side) [(k-side)^T W_k (k-side)]
// (j-side)^T.  Returns the tiles of Q~ = diag(tq) Q diag(tq) and tq.
template <int dim>
void
TLRLikelihood<dim>::q_diagonal_tiles_tlr(std::vector<std::vector<double>> &D, std::vector<double> &tq_out) const
{
  std::vector<double> Wd(Np);
  for (int pos = 0; pos < Np; ++pos)
    Wd[pos] = dA[pos] * dA[pos] * minv[pos];
  D.assign(nb, std::vector<double>());
  tq_out.assign(Np, 1.0);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> WD((size_t)b * b), Y, WF, M;
#pragma omp for schedule(dynamic, 1)
    for (int j = 0; j < nb; ++j)
      {
        std::vector<double> C((size_t)b * b);
        const double       *Dj = At.D[j].data();
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < b; ++r)
            WD[r + (size_t)b * c] = Wd[j * b + r] * Dj[r + (size_t)b * c];
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, b, b, 1.0, Dj, b, WD.data(), b, 0.0, C.data(), b);
        const int rho = F_rho[j];
        if (rho > 0)
          {
            Y.assign((size_t)b * rho, 0.0);
            for (const auto &sg : F_seg[j])
              {
                const int     r = sg.rank, o = sg.partner;
                const double *Fo = F_cat[o].data() + (size_t)b * sg.off_partner;
                WF.resize((size_t)b * r);
                for (int c = 0; c < r; ++c)
                  for (int a = 0; a < b; ++a)
                    WF[a + (size_t)b * c] = Wd[o * b + a] * Fo[a + (size_t)b * c];
                M.resize((size_t)r * r);
                cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r, r, b, 1.0, Fo, b, WF.data(), b, 0.0, M.data(),
                            r);
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, r, r, 1.0,
                            F_cat[j].data() + (size_t)b * sg.off_self, b, M.data(), r, 0.0,
                            Y.data() + (size_t)b * sg.off_self, b);
              }
            cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, rho, 1.0, Y.data(), b, F_cat[j].data(), b, 1.0,
                        C.data(), b);
          }
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < b; ++r)
            C[r + (size_t)b * c] *= dA[j * b + r] * dA[j * b + c];
        for (int c = 0; c < b; ++c)
          for (int r = 0; r < c; ++r)
            {
              const double v       = 0.5 * (C[r + (size_t)b * c] + C[c + (size_t)b * r]);
              C[r + (size_t)b * c] = v;
              C[c + (size_t)b * r] = v;
            }
        for (int a = 0; a < b; ++a)
          tq_out[j * b + a] = 1.0 / std::sqrt(C[a + (size_t)b * a]);
        D[j] = std::move(C);
      }
    mkl_set_num_threads_local(0);
  }
  for (int j = 0; j < nb; ++j)
    for (int c = 0; c < b; ++c)
      for (int r = 0; r < b; ++r)
        D[j][r + (size_t)b * c] *= tq_out[j * b + r] * tq_out[j * b + c];
}


// Exact tile (i, j), i > j, of Q~ = diag(tq) Da C Da diag(tq) with
// C = sum_k A~_ik W_k A~_kj, W = Da M^{-1} Da (Wd = its diagonal), from
// TLR(A~): the terms k = i and k = j use the dense diagonal tiles, every
// other common partner k of i and j gives (i-side) [(k-side)^T W_k (k-side')]
// (j-side)^T, accumulated as one GEMM with F_j^T.
template <int dim>
void
TLRLikelihood<dim>::q_tile_exact_tlr(const int                  i,
                                     const int                  j,
                                     const std::vector<double> &Wd,
                                     double                    *C,
                                     std::vector<double>       &Y) const
{
  const size_t bb = (size_t)b * b;
  std::fill(C, C + bb, 0.0);
  const size_t id  = (size_t)i + (size_t)nb * j;
  const int    rij = At.R[id];
  if (rij > 0)
    {
      // D_i W_i U_ij V_ij^T + U_ij V_ij^T W_j D_j
      std::vector<double> X((size_t)b * rij), Z((size_t)b * rij);
      const double       *Uij = At.U[id].data(), *Vij = At.V[id].data();
      for (int c = 0; c < rij; ++c)
        for (int a = 0; a < b; ++a)
          X[a + (size_t)b * c] = Wd[i * b + a] * Uij[a + (size_t)b * c];
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, rij, b, 1.0, At.D[i].data(), b, X.data(), b, 0.0,
                  Z.data(), b);
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, rij, 1.0, Z.data(), b, Vij, b, 1.0, C, b);
      for (int c = 0; c < rij; ++c)
        for (int a = 0; a < b; ++a)
          X[a + (size_t)b * c] = Wd[j * b + a] * Vij[a + (size_t)b * c];
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, rij, b, 1.0, At.D[j].data(), b, X.data(), b, 0.0,
                  Z.data(), b);
      cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, rij, 1.0, Uij, b, Z.data(), b, 1.0, C, b);
    }
  const int rho_j = F_rho[j];
  if (rho_j > 0)
    {
      std::vector<int> seg_i(nb, -1);
      for (size_t k = 0; k < F_seg[i].size(); ++k)
        seg_i[F_seg[i][k].partner] = (int)k;
      Y.assign((size_t)b * rho_j, 0.0);
      bool                any = false;
      std::vector<double> WF, M;
      for (const auto &sj : F_seg[j])
        {
          const int k = sj.partner;
          if (k == i || seg_i[k] < 0)
            continue;
          const auto   &si  = F_seg[i][seg_i[k]];
          const int     r1  = si.rank, r2 = sj.rank;
          const double *Fk1 = F_cat[k].data() + (size_t)b * si.off_partner; // k-side of tile {i, k}
          const double *Fk2 = F_cat[k].data() + (size_t)b * sj.off_partner; // k-side of tile {k, j}
          WF.resize((size_t)b * r2);
          for (int c = 0; c < r2; ++c)
            for (int a = 0; a < b; ++a)
              WF[a + (size_t)b * c] = Wd[k * b + a] * Fk2[a + (size_t)b * c];
          M.resize((size_t)r1 * r2);
          cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r1, r2, b, 1.0, Fk1, b, WF.data(), b, 0.0, M.data(),
                      r1);
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, r2, r1, 1.0,
                      F_cat[i].data() + (size_t)b * si.off_self, b, M.data(), r1, 0.0,
                      Y.data() + (size_t)b * sj.off_self, b);
          any = true;
        }
      if (any)
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, rho_j, 1.0, Y.data(), b, F_cat[j].data(), b, 1.0,
                    C, b);
    }
  for (int c = 0; c < b; ++c)
    {
      const double sc = dA[j * b + c] * tq[j * b + c];
      for (int a = 0; a < b; ++a)
        C[a + (size_t)b * c] *= dA[i * b + a] * tq[i * b + a] * sc;
    }
}


// Dense A = Da A~ Da (tile order) from TLR(A~): validation and sampling.
template <int dim>
void
TLRLikelihood<dim>::expand_dense_A(std::vector<double> &A) const
{
  const size_t NP = Np;
  A.assign(NP * NP, 0.0);
#pragma omp parallel
  {
    mkl_set_num_threads_local(1);
    std::vector<double> T((size_t)b * b);
#pragma omp for schedule(dynamic, 1)
    for (int J = 0; J < nb; ++J)
      for (int I = J; I < nb; ++I)
        {
          const double *src = nullptr;
          if (I == J)
            src = At.D[I].data();
          else
            {
              const size_t id = (size_t)I + (size_t)nb * J;
              const int    rk = At.R[id];
              if (rk == 0)
                continue;
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, b, b, rk, 1.0, At.U[id].data(), b,
                          At.V[id].data(), b, 0.0, T.data(), b);
              src = T.data();
            }
          for (int c = 0; c < b; ++c)
            for (int r = 0; r < b; ++r)
              {
                const double v = dA[I * b + r] * src[r + (size_t)b * c] * dA[J * b + c];
                A[(size_t)(I * b + r) + NP * (size_t)(J * b + c)] = v;
                if (I != J)
                  A[(size_t)(J * b + c) + NP * (size_t)(I * b + r)] = v;
              }
        }
    mkl_set_num_threads_local(0);
  }
}


template class TLRLikelihood<2>;
