#pragma once

// Scalable (tile low-rank) evaluation of the Gaussian log-likelihood of
// Section 4 for observations whose number n_o is comparable to the number N of
// free finite-element DoFs.  The likelihood is evaluated through the posterior
// precision
//     Q      = A M^{-1} A,          (prior precision, lumped mass M)
//     Q_post = Q + sigma^{-2} P,    P = H^T D^2 H,
//     log det C = n_o log sigma^2 + log det Q_post - log det Q,
//     log det Q = 2 log det A - sum_i log m_i,
//     y^T C^{-1} y = sigma^{-2} y^T (y - D H m_hat),
//     m_hat = sigma^{-2} Q_post^{-1} H^T D y,
// with TLR Cholesky factorizations (H2OPUS TLR module) for the two
// log-determinants and TLR-preconditioned iterative refinement (exact products)
// for the solves.  TLR(Q) is assembled with Algorithm 1 (block-column sketches
// with exact products and exact diagonal tiles) once per shape parameter
// theta_s = (s_land, s_water, kappa_land, kappa_water); the remaining
// parameters (land/water scale ratio rho = mu_land/mu_water, relative nugget
// eta, overall scale) only change the sparse data term, so each inner
// evaluation reuses TLR(Q) and costs one sparse tile update, one TLR Cholesky
// and a few TLR solves.  The overall scale is profiled out in closed form.
//
// The class runs as a persistent "likelihood server": the mesh, the DoF
// handler, the observation operator and the data are set up once, and the
// optimizer (inverse_problem/era5_large/tlr_mle_driver.py) sends requests
// through files in a work directory.

#include <FractionalVO/mpi_variable_order.h>
#include <FractionalVO/tlr_cholesky.h>
#include <FractionalVO/tlr_kernels.h>

#include <array>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

struct TLRLikelihoodSettings
{
  // TLR tile size b (the free DoFs are padded to a multiple of b).
  int tile_size = 512;
  // Absolute tolerances on the Jacobi-scaled matrices (unit diagonal):
  //   eps_A     compression of the tiles of A (TLR(A) for log det A),
  //   eps_Q     tiles of Q and Q_post produced by Algorithm 1,
  //   eps_potrf adaptive randomized updates inside the TLR Cholesky.
  double eps_A     = 1e-10;
  double eps_Q     = 1e-10;
  double eps_potrf = 1e-10;
  // ARA sampling block size of the TLR Cholesky (H2OPUS engine).
  int potrf_sample_bs = 32;
  // TLR Cholesky engine: "own" (left-looking, one large GEMM per block column,
  // randomized tile compression; tlr_cholesky.h) or "h2opus" (H2OPUS TLR
  // module, tlr_potrf/tlr_potrs).
  std::string potrf_engine = "own";
  // Optional timing/accuracy sweep (eps, sampling block size) of the TLR
  // Cholesky factorizations of A and Q_post (diagnostics).
  std::vector<std::pair<double, int>> potrf_sweep;
  // Algorithm 1 sketch: initial width q0 per block column, oversampling p_os,
  // and maximal number of adaptive augmentation rounds.
  int sketch_k0 = 64;
  int sketch_os = 16;
  int max_adapt = 4;
  // Columns per batched distributed H2 product when extracting A.
  int batch_columns = 1024;
  // OpenMP/MKL threads of the rank that owns the TLR matrices (0 = all).
  int tlr_threads = 0;
  // Iterative-refinement steps of the TLR-preconditioned solves.
  int refine_steps = 3;
  // Validation: compare the TLR log-determinants with dense Cholesky
  // factorizations (memory 2 N^2 doubles on rank 0).
  bool dense_check = false;
  // Validation: build TLR(Q) from the exact dense Q instead of Algorithm 1.
  bool exact_q = false;
  // Observation coordinates ("x y" per line) and replicate matrix (one row per
  // coordinate line, one column per replicate).
  std::string obs_coords_file;
  std::string obs_replicates_file;
  // Regions with their own (s, kappa, mu), each given by its user_index set
  // (interior and exterior cells).  Default: land {1,3}, water {2,4}.  The
  // overall scale a = 1/mu is that of region ref_region; the other scales
  // enter through the ratios rho_r = mu_r / mu_ref.
  std::vector<std::vector<unsigned int>> regions = {{1, 3}, {2, 4}};
  int                                    ref_region = 1;
  // Assembly of the far-field coupling K and of the density rho:
  //   "direct":  region-aware quadrature over all non-attached cell pairs
  //              with tabulated kernels (route (i) of Section 4; consistent
  //              with the region-dependent s(x), kappa(x) for every pair of
  //              cells), dense A on rank 0;
  //   "h2":      no dense A.  TLR(A) is built tile by tile: tile pairs whose
  //              quadrature-point boxes are admissible (max diam <= eta dist)
  //              from the tensor Chebyshev interpolation of the kernel of
  //              every pair of user indices (the low-rank form of the
  //              admissible H2 blocks, recompressed to eps_tiles), the other
  //              tile pairs by the quadrature of the direct route; the
  //              density by the region-aware distributed H2 matrix.  All
  //              products with A (Algorithm 1, refined solves) use TLR(A);
  //   "h2dense": the distributed H2 matrices of assemble_system() applied to
  //              the identity (dense A; validation of the H2 coupling).  Their
  //              cluster trees separate the regions and the admissible blocks
  //              use the kernel of their region pair (H2_REGION_TREE=0:
  //              median-split trees with the global s, kappa of the prm file
  //              in all admissible blocks).
  std::string assembly = "direct";
  // "h2" route: absolute tolerance of the tiles of A~ (unit diagonal), the
  // Chebyshev points per dimension of the far tiles (0: prm HMatrix "N
  // interpolation points") and the tile admissibility parameter (0: prm
  // HMatrix "Admissiblility parameter").
  double eps_tiles = 1e-12;
  int    tile_cheb = 0;
  double tile_eta  = 0;
  // Validation: write the dense A (tile order, Np x Np doubles, column major)
  // to this file after every outer step (rank 0).
  std::string dump_A_file;
  // Nodes of the log-spaced kernel tables (per pair of user indices).
  int kernel_table_size = 24576;
  // Kernel evaluations of the near field (Duffy quadrature of attached cell
  // pairs): "table" (the kernel tables, ~1e-9 relative accuracy) or "exact"
  // (GSL Bessel functions, as in assemble_near_field()).
  std::string near_field_kernel = "table";
  // Identical-cell Duffy rule with the cell's own order (exact for any s < 1).
  bool local_duffy = true;
  // Overrides of the prm file (negative / zero: keep): global maximal order
  // of the graded Duffy substitutions (vertex/edge pairs), and the near-field
  // Gauss orders (xi, eta).
  double max_order = -1;
  int    near_xi = 0, near_eta = 0;
  // Normalized observation model: the latent field at observation i is
  // divided by its model standard deviation sd_i = (H Q^{-1} H^T)_{ii}^{1/2},
  // computed after every outer step by forward solves with the TLR Cholesky
  // factor of Q, so that the regional scales set the marginal variances and
  // the variance decay of u towards the boundary of D is removed.
  bool normalize = false;
};

struct TLRInnerResult
{
  static constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  double loglik        = nan; // log-likelihood (profiled or fixed scale)
  double loglik_fixed  = nan; // log-likelihood at the given scale a
  double logdetC_unit  = nan; // log det C~ (unit overall scale)
  double quad_unit     = nan; // sum_k y_k^T C~^{-1} y_k (unit overall scale)
  double logdetQpost   = nan;
  double logdetQ       = nan;
  double a             = nan; // overall scale a = 1/mu_ref (profiled or given)
  double sigma2_unit   = nan; // nugget sigma~^2 at unit scale
  std::vector<double> mu;     // marginal scale per region
  double sigma2_o      = nan; // nugget sigma_o^2 at the scale a (region 0 if per region)
  std::vector<double> sigma2_o_reg; // nugget per region at the scale a
  double refine_res    = nan; // relative residual after iterative refinement
  double seconds       = 0;
  double sec_update    = 0;
  double sec_potrf     = 0;
  double sec_solve     = 0;
  double logdetQpost_dense = nan; // validation (dense_check)
};

template <int dim>
class TLRLikelihood : public MPIVariableOrder<dim>
{
public:
  TLRLikelihood(const std::shared_ptr<TestParameters<dim>> prm,
                const TLRLikelihoodSettings               &settings);
  ~TLRLikelihood();

  // Grid, DoFs, free-DoF tile ordering, lumped mass, observation operator and
  // data.  Collective.
  void
  initialize();

  // Assemble A(theta_s) (dense, or TLR(A) tile by tile in the "h2" route),
  // factor TLR(A) and assemble TLR(Q) by Algorithm 1.  Collective; the TLR
  // work is done on rank 0 after the other ranks have returned.
  // theta_s = (s_0, ..., s_{R-1}, kappa_0, ..., kappa_{R-1}).
  void
  outer(const std::vector<double> &theta_s);

  // Inner evaluation for the current theta_s (rank 0 only).  rho[r] =
  // mu_r / mu_ref (rho[ref_region] is ignored), eta = relative nugget.  If
  // profile, the overall scale a = 1/mu_ref is maximized in closed form;
  // otherwise a = a_fixed.
  // eta: one relative nugget for all regions, or one per region
  // (sigma~_r^2 = eta_r * mean(rho^-2)).
  TLRInnerResult
  inner(const std::vector<double> &rho,
        const std::vector<double> &eta,
        const bool                 profile = true,
        const double               a_fixed = 1.0);

  // Samples of the latent field u ~ N(0, A^{-1} M A^{-1}) at the current
  // theta_s (rank 0, after outer()): dense Cholesky of A, white noise
  // b = M^{1/2} z with the lumped mass, u = A^{-1} b, evaluated at the
  // observation points (n_o x n, column-major, input-row order).
  std::vector<double>
  sample_at_observations(int n, unsigned long long seed);

  // Request loop (collective).  Requests are files cmd_<id>.txt in workdir.
  void
  serve(const std::string &workdir);

  unsigned int
  n_free() const
  {
    return Nf;
  }
  unsigned int
  n_obs() const
  {
    return n_o;
  }

  struct OuterInfo
  {
    double logdetA = std::numeric_limits<double>::quiet_NaN();
    double logdetQ = std::numeric_limits<double>::quiet_NaN();
    double logdetA_dense = std::numeric_limits<double>::quiet_NaN();
    double sec_assemble = 0, sec_extract = 0, sec_tlrA = 0, sec_potrfA = 0,
           sec_alg1 = 0, sec_total = 0;
    int    alg1_rounds = 0;
    double rank_mean_Q = 0, rank_max_Q = 0, rank_mean_A = 0, rank_max_A = 0;
    double mem_tlrQ_gb = 0, mem_tlrA_gb = 0;
    double sec_normalize = 0, sd_min = 0, sd_median = 0, sd_max = 0; // normalization
    std::vector<double> theta_s;
  };
  const OuterInfo &
  last_outer() const
  {
    return info;
  }

private:
  TLRLikelihoodSettings settings;
  MPI_Comm              comm;
  unsigned int          rank = 0, n_ranks = 1;

  // ---------------------------------------------------------------- DoFs
  unsigned int                         N  = 0; // all DoFs
  unsigned int                         Nf = 0; // free DoFs
  std::vector<int>                     free_index_of_dof; // -1 if constrained
  std::vector<dealii::types::global_dof_index> free_dofs;
  std::vector<double>                  m_lumped; // per global DoF

  // ------------------------------------------------------- tile ordering
  int              b  = 0; // tile size
  int              nb = 0; // number of tiles
  int              Np = 0; // padded size nb * b
  std::vector<int> pos_of_free; // free index -> tile position
  std::vector<int> free_of_pos; // tile position -> free index (-1 dummy)

  // H2 local rows of this rank: tile position of each row (-1 constrained),
  // and tile position -> local row (-1 if not on this rank).
  std::vector<int> h2_row_pos;
  std::vector<int> local_row_of_pos;
  bool             h2_maps_ready = false;
  // rank 0: per rank, the tile positions of its free H2 rows (gather layout)
  std::vector<std::vector<int>> rank_row_pos;

  // ------------------------------------------------------ observations
  unsigned int              n_o = 0, n_r = 0;
  std::vector<unsigned int> n_reg; // observations per region
  // rank 0 only: data statistics in tile order, per region r:
  //   G[r] = H_r^T y_k (Np x n_r, column-major), P_val[r] = values of
  //   P_r = H_r^T H_r on the union CSR pattern (both triangles, Np rows)
  std::vector<std::vector<double>> G;
  std::vector<double>              yy; // ||y_k||^2
  std::vector<int>                 P_rowptr, P_col;
  std::vector<std::vector<double>> P_val;
  // rank 0: observation operator rows (tile positions, P1 weights), region
  // and input row of every located observation (sampling output)
  std::vector<std::vector<std::pair<int, double>>> obs_H;
  std::vector<int>                                 obs_reg, obs_raw;
  // rank 0: data of the located observations (n_o x n_r, column-major), the
  // per-region sums of squares, the CSR entries of P touched by every
  // observation (index, h_p h_q), and the normalizing standard deviations
  std::vector<double>                              obs_y;
  std::vector<std::vector<double>>                 yy_reg;
  std::vector<std::vector<std::pair<int, double>>> obs_pk;
  std::vector<double>                              obs_sd;

  // ------------------------------------------------- rank-0 dense / TLR
  std::vector<double> A_t;    // Np x Np, column-major, tile order
  std::vector<double> minv;   // 1/m in tile order (1 for dummies)
  std::vector<double> tq;     // Jacobi scaling of Q: 1/sqrt(diag Q)
  double              logdetA = 0, logdetQ = 0, sum_log_m = 0, sum_log_tq = 0;

  struct TileStore
  {
    int                              nb = 0, b = 0;
    std::vector<std::vector<double>> D;    // nb dense diagonal tiles
    std::vector<std::vector<double>> U, V; // (i + nb*j), i > j
    std::vector<int>                 R;    // ranks (i + nb*j)
  };
  TileStore Qt; // TLR(Q~), Q~ = diag(tq) Q diag(tq)
  // tile ranks of the last TLR factor of Q~_post (rank guesses, i.e. initial
  // sketch widths, of the next factorization)
  std::vector<int> qpost_ranks;
  std::vector<int> a_ranks; // the same for the factor of A~

  std::vector<double> Q_dense; // validation only (exact Q, tile order)

  void *h2opus_tlr_handle = nullptr; // h2opusHandle_t on rank 0
  OuterInfo info;
  bool      outer_ready = false;

  // ------------------------------------------- direct (region-aware) assembly
  // Serial-cell data (every rank): quadrature points/weights, user index,
  // vertices, interior flag; tile positions of the vertices (rank 0).
  unsigned int              n_cells = 0, n_q = 0;
  std::vector<double>       cq_x, cq_y, cq_w; // n_cells * n_q
  std::vector<unsigned int> c_ui;
  std::vector<int>          c_vtx;  // 3 serial vertex indices per cell
  std::vector<int>          c_vpos; // 3 tile positions per cell (-1: constrained)
  std::vector<char>         c_interior;
  std::vector<double>       phi_q;  // P1 shape values at the reference points (3 x n_q)
  std::vector<unsigned int> owned_serial; // local owned cell -> serial cell
  double                    r_min = 0, r_max = 0;
  struct KernelTable
  {
    double              t0 = 0, dt = 1, beta = 0, kappa = 1, coe = 0;
    double              k0  = 0; // desingularized kernel at r = 0
    double              nu2 = 0; // 2 nu = dim + 2 beta
    int                 M   = 0;
    std::vector<double> g; // log kernel at t_k = t0 + k dt (t = log r)
    // gamma(r); below the table (kappa r < ~1e-5) the small-r asymptote
    // k0 r^{-2 nu} (relative error < 1e-10)
    double value(const double r) const;
    // gamma(r) r^{2 nu} with the conventions of DesingularizedVariableKernel
    double value_desing(const double r) const;
    double exact(const double r) const;
  };
  static TLRKernels::TableView
  table_view(const KernelTable &T);
  std::vector<KernelTable>        ktab_store; // distinct (beta, kappa) tables
  std::vector<const KernelTable *> ktab;      // 16 x 16 by user indices (a, b)
  void
  build_cell_cache();
  void
  build_kernel_tables();
  std::vector<double>
  direct_density();
  void
  direct_far_field_K();
  double sec_density = 0, sec_K = 0, sec_near = 0;

  // ------------------------------------------- "h2" route: TLR(A) by tiles
  // (rank 0).  A = Da A~ Da with Da = diag(A)^{1/2}; At holds TLR(A~):
  // dense diagonal tiles and, for i > j, A~_ij ~ U V^T.
  bool                tlr_route = false;
  TileStore           At;
  std::vector<double> dA;            // diag(A)^{1/2} in tile order
  double              sum_log_diagA = 0;
  // Quadrature points of the interior cells touching each tile (sorted by
  // user index), with the local rows and shape values of their vertices in
  // the tile (as in direct_far_field_K), their bounding box, the user
  // indices present and the Galerkin tensor Chebyshev basis per user index
  // (b x p^2 blocks side by side, unscaled).  Independent of theta.
  struct TileQP
  {
    std::vector<double>       x, y, w, phi;
    std::vector<int>          row;  // 3 per point
    std::vector<unsigned int> cell; // serial cell of each point
    std::vector<unsigned int> ui;   // user index of each point
    std::vector<size_t>       seg;  // segment starts (size n_seg + 1)
    std::vector<unsigned int> seg_ui;
    double                    box[4] = {0, 0, 0, 0}; // xmin, xmax, ymin, ymax
    std::vector<double>       cx, cy; // Chebyshev nodes (p per dimension)
    std::vector<double>       Phi;    // b x (p^2 * seg_ui.size())
  };
  std::vector<TileQP>                    tqp;
  std::vector<std::vector<unsigned int>> v2c_all; // serial vertex -> cells
  std::vector<std::pair<int, int>>       near_pairs, far_pairs; // (I, J), I >= J
  int                                    cheb_p              = 0;
  bool                                   tile_geometry_ready = false;
  // Product layout of TLR(A~): for every tile s, its own-side factors of all
  // off-diagonal tiles touching s side by side, F_s (b x rho_s), and per
  // segment (tile id, partner tile, column offset in F_s, partner offset in
  // F_partner, rank).
  struct ProductSegment
  {
    int partner, off_self, off_partner, rank;
  };
  std::vector<std::vector<double>>         F_cat;
  std::vector<std::vector<ProductSegment>> F_seg;
  std::vector<int>                         F_rho;
  std::vector<int>                         near_rank_guess; // near-tile ranks of the last outer step
  double sec_tiles_near = 0, sec_tiles_far = 0, sec_tiles_svd = 0;

  void
  prepare_tile_geometry();
  // K of the tile pair (I, J) by the quadrature of direct_far_field_K
  // (row-major b x b; scratch vectors per thread, first_pt of size n_cells
  // filled with -1)
  void
  near_tile_K(int I, int J, const TLRKernels::TableView *view, double *Kr, std::vector<double> &r2,
              std::vector<double> &gv, std::vector<double> &h, std::vector<int> &first_pt) const;
  void
  build_tlr_A();
  void
  build_product_layout();
  // Out = A~ In (Np x K, column-major, leading dimensions ldi / ldo)
  void
  tlr_apply(int K, const double *In, int ldi, double *Out, int ldo) const;
  // Out = A~(:, tile j) In (Np x K) for In of b rows
  void
  tlr_apply_block_column(int j, int K, const double *In, int ldi, double *Out, int ldo) const;
  // exact diagonal tiles of Q = A M^{-1} A from TLR(A~), and tq
  void
  q_diagonal_tiles_tlr(std::vector<std::vector<double>> &D, std::vector<double> &tq_out) const;
  // exact tile (i, j), i > j, of Q~ = diag(tq) Q diag(tq) from TLR(A~) (b x b,
  // column-major); Wd = diag(A) M^{-1}; Y: scratch
  void
  q_tile_exact_tlr(int i, int j, const std::vector<double> &Wd, double *C, std::vector<double> &Y) const;
  // dense A (tile order, Np x Np) from TLR(A~) (validation, sampling)
  void
  expand_dense_A(std::vector<double> &A) const;

  // helpers
  void
  set_threads_mpi_phase();
  void
  set_threads_tlr_phase();
  void
  build_h2_maps();
  void
  extract_dense_A();
  void
  factor_tlr_A();
  void
  assemble_tlr_Q_alg1();
  void
  assemble_tlr_Q_exact();
  void
  locate_observations();
  void
  normalize_observations();
  void
  rebuild_data_terms();
  double
  tlr_factor_logdet(const TileStore &S, void *tlr_out, double eps);
  void
  polite_bcast(double *buf, int count);
};
