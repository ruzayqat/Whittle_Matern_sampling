#pragma once

// Tile low-rank (TLR) Cholesky factorization on shared memory (OpenMP + MKL).
//
// The SPD matrix S of size nb*b is given block column by block column through
// a callback that writes the exact (or TLR) tiles of column j.  The factor is
// computed left-looking: for block column j the Schur-complement update of all
// tiles (i, j), i >= j, from the factored columns k < j,
//     T_ij = S_ij - sum_k L_ik L_jk^T,   L_ik L_jk^T = (U_ik (V_ik^T V_jk)) U_jk^T,
// is accumulated with ONE large GEMM per block column, T_{:,j} -= X Y_j^T,
// X = [U_ik (V_ik^T V_jk)]_{i,k}, Y_j = [U_jk]_k.  The diagonal tile is factored
// densely and each updated off-diagonal tile is compressed by an adaptive
// randomized range finder with absolute truncation eps (backward error eps per
// tile), T_ij ~ U V^T, followed by L_ij = U (L_jj^{-1} V)^T.  The flop count is
// O(nb^3 b^2 r) for tile ranks r instead of O(nb^3 b^3) for dense Cholesky,
// and the work is done in large BLAS-3 calls.

#include <functional>
#include <vector>

namespace TLRChol
{
  struct Factor
  {
    int nb = 0, b = 0;
    // nb dense diagonal factors L_jj (column-major b x b, lower triangle)
    std::vector<std::vector<double>> Ld;
    // tile (i, j), i > j, stored at i + nb * j:  L_ij ~ U V^T (b x R each)
    std::vector<std::vector<double>> U, V;
    std::vector<int>                 R;
    double logdet = 0;     // log det S = 2 sum log diag L
    bool   ok     = false; // false if a pivot block was not positive definite
    int    failed_block = -1;
    double rank_mean = 0, mem_gb = 0;
    int    rank_max  = 0;
    double sec_fill = 0, sec_update = 0, sec_compress = 0, sec_total = 0;
  };

  // fill(j, T, ldT, D): write the input tiles of block column j: the tiles
  // i = j+1, ..., nb-1 stacked in T (rows (i-j-1)*b ... , b columns, leading
  // dimension ldT = (nb-j-1)*b, every entry must be written) and the diagonal
  // tile in D (b x b, leading dimension b, at least the lower triangle).
  using FillColumn = std::function<void(int j, double *T, int ldT, double *D)>;

  // Optional initial rank guess for tile (i, j) (e.g. the ranks of a previous
  // factorization of a nearby matrix); negative or absent: use the rank of the
  // neighbouring tile of the previous block column.
  using RankGuess = std::function<int(int i, int j)>;

  Factor
  factorize(int                nb,
            int                b,
            const FillColumn  &fill,
            double             eps,
            const RankGuess   &guess = nullptr,
            unsigned long long seed  = 20261122ULL);

  // X <- S^{-1} X with S = L L^T (X is (nb*b) x nrhs, column-major, leading
  // dimension ldx).
  void
  solve(const Factor &F, int nrhs, double *X, int ldx);

  // accumulated seconds: forward trsm, forward updates, backward trsm,
  // backward updates (diagnostics)
  extern double solve_timers[4];

  // X <- L^{-1} X (forward substitution only).
  void
  solve_lower(const Factor &F, int nrhs, double *X, int ldx);
} // namespace TLRChol
