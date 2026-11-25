#include <FractionalVO/tlr_cholesky.h>

#include <mkl_cblas.h>
#include <mkl_lapacke.h>
#include <mkl_service.h>
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <random>

namespace TLRChol
{
  double solve_timers[4] = {0, 0, 0, 0}; // forward trsm, forward update, backward trsm, backward update

  namespace
  {
    using Clock = std::chrono::steady_clock;
    double
    since(const Clock::time_point t0)
    {
      return std::chrono::duration<double>(Clock::now() - t0).count();
    }

    struct Work
    {
      std::vector<double> Y, tau, B, S, Us, Vt, M;
    };

    // T (b x b, leading dimension ld) ~ U V^T, singular values <= eps dropped.
    // Adaptive randomized range finder with the fixed Gaussian matrix Om
    // (b x b; the first l columns are used), started at width l0 + p and
    // doubled until at least p/2 of the computed singular values fall below
    // eps; widths above b/2 switch to a dense truncated SVD.
    int
    compress_tile(const int            b,
                  const double        *T,
                  const int            ld,
                  const double         eps,
                  const int            l0,
                  const double        *Om,
                  std::vector<double> &U,
                  std::vector<double> &V,
                  Work                &w)
    {
      const int p = 16;
      int       l = std::min(b, std::max(24, l0 + p));
      while (true)
        {
          if (2 * l > b)
            {
              w.M.resize((size_t)b * b);
              for (int c = 0; c < b; ++c)
                std::copy(T + (size_t)ld * c, T + (size_t)ld * c + b, w.M.begin() + (size_t)b * c);
              w.S.resize(b);
              w.Us.resize((size_t)b * b);
              w.Vt.resize((size_t)b * b);
              int info = LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', b, b, w.M.data(), b, w.S.data(), w.Us.data(), b,
                                        w.Vt.data(), b);
              if (info != 0)
                {
                  for (int c = 0; c < b; ++c)
                    std::copy(T + (size_t)ld * c, T + (size_t)ld * c + b, w.M.begin() + (size_t)b * c);
                  std::vector<double> sup(b);
                  info = LAPACKE_dgesvd(LAPACK_COL_MAJOR, 'S', 'S', b, b, w.M.data(), b, w.S.data(), w.Us.data(),
                                        b, w.Vt.data(), b, sup.data());
                }
              int k = 0;
              while (k < b && w.S[k] > eps)
                ++k;
              U.resize((size_t)b * k);
              V.resize((size_t)b * k);
              for (int c = 0; c < k; ++c)
                for (int a = 0; a < b; ++a)
                  {
                    U[a + (size_t)b * c] = w.Us[a + (size_t)b * c] * w.S[c];
                    V[a + (size_t)b * c] = w.Vt[c + (size_t)b * a];
                  }
              return k;
            }
          w.Y.resize((size_t)b * l);
          cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, l, b, 1.0, T, ld, Om, b, 0.0, w.Y.data(), b);
          w.tau.resize(l);
          LAPACKE_dgeqrf(LAPACK_COL_MAJOR, b, l, w.Y.data(), b, w.tau.data());
          LAPACKE_dorgqr(LAPACK_COL_MAJOR, b, l, l, w.Y.data(), b, w.tau.data());
          w.B.resize((size_t)l * b);
          cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, l, b, b, 1.0, w.Y.data(), b, T, ld, 0.0, w.B.data(), l);
          w.S.resize(l);
          w.Us.resize((size_t)l * l);
          w.Vt.resize((size_t)l * b);
          LAPACKE_dgesdd(LAPACK_COL_MAJOR, 'S', l, b, w.B.data(), l, w.S.data(), w.Us.data(), l, w.Vt.data(), l);
          int k = 0;
          while (k < l && w.S[k] > eps)
            ++k;
          if (k + p / 2 <= l || l == b)
            {
              for (int c = 0; c < k; ++c)
                for (int a = 0; a < l; ++a)
                  w.Us[a + (size_t)l * c] *= w.S[c];
              U.resize((size_t)b * k);
              V.resize((size_t)b * k);
              if (k > 0)
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, k, l, 1.0, w.Y.data(), b, w.Us.data(), l,
                            0.0, U.data(), b);
              for (int c = 0; c < k; ++c)
                for (int a = 0; a < b; ++a)
                  V[a + (size_t)b * c] = w.Vt[c + (size_t)l * a];
              return k;
            }
          l = std::min(b, 2 * l);
        }
    }
  } // namespace


  Factor
  factorize(const int                nb,
            const int                b,
            const FillColumn        &fill,
            const double             eps,
            const RankGuess         &guess,
            const unsigned long long seed)
  {
    const auto t0 = Clock::now();
    Factor     F;
    F.nb = nb;
    F.b  = b;
    F.Ld.assign(nb, std::vector<double>());
    F.U.assign((size_t)nb * nb, std::vector<double>());
    F.V.assign((size_t)nb * nb, std::vector<double>());
    F.R.assign((size_t)nb * nb, 0);

    std::vector<double> Om((size_t)b * b);
    {
      std::mt19937_64                  g(seed);
      std::normal_distribution<double> nd(0.0, 1.0);
      for (auto &v : Om)
        v = nd(g);
    }
    // T holds block column j: rows [0, b) the diagonal tile, rows [b, b + M)
    // the tiles i > j (leading dimension b + M), so that one GEMM updates both.
    const size_t              Tcap = (size_t)nb * b * b;
    std::unique_ptr<double[]> T(new double[Tcap]);
    std::unique_ptr<double[]> X;
    size_t                    Xcap = 0;
    std::vector<double>       Y, D((size_t)b * b);
    double                    logdet = 0;

    for (int j = 0; j < nb; ++j)
      {
        const int nbelow = nb - j - 1;
        const int M      = nbelow * b;
        const int ldT    = M + b;
        auto      ta     = Clock::now();
        fill(j, T.get() + b, ldT, D.data());
        for (int c = 0; c < b; ++c)
          std::copy(D.begin() + (size_t)b * c, D.begin() + (size_t)b * (c + 1), T.get() + (size_t)ldT * c);
        F.sec_fill += since(ta);

        // Schur-complement update of column j by the factored columns k < j
        ta = Clock::now();
        if (j > 0)
          {
            std::vector<size_t> off(j + 1, 0);
            for (int k = 0; k < j; ++k)
              off[k + 1] = off[k] + F.R[j + (size_t)nb * k];
            const size_t K = off[j];
            if (K > 0)
              {
                const size_t ldX = (size_t)ldT;
                if (ldX * K > Xcap)
                  {
                    Xcap = ldX * K;
                    X.reset(new double[Xcap]);
                  }
                Y.resize((size_t)b * K);
                for (int k = 0; k < j; ++k)
                  {
                    const size_t id = j + (size_t)nb * k;
                    if (F.R[id] > 0)
                      std::copy(F.U[id].begin(), F.U[id].end(), Y.begin() + (size_t)b * off[k]);
                  }
                double *Xp = X.get();
#pragma omp parallel
                {
                  mkl_set_num_threads_local(1);
                  std::vector<double> W;
#pragma omp for collapse(2) schedule(dynamic, 8)
                  for (int t = 0; t <= nbelow; ++t)
                    for (int k = 0; k < j; ++k)
                      {
                        const size_t idj = j + (size_t)nb * k;
                        const int    rjk = F.R[idj];
                        if (rjk == 0)
                          continue;
                        const size_t idi = (size_t)(j + t) + (size_t)nb * k;
                        const int    rik = F.R[idi];
                        double      *dst = Xp + (size_t)t * b + ldX * off[k];
                        if (rik == 0)
                          {
                            for (int c = 0; c < rjk; ++c)
                              std::fill(dst + ldX * c, dst + ldX * c + b, 0.0);
                            continue;
                          }
                        W.resize((size_t)rik * rjk);
                        cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, rik, rjk, b, 1.0, F.V[idi].data(), b,
                                    F.V[idj].data(), b, 0.0, W.data(), rik);
                        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, rjk, rik, 1.0, F.U[idi].data(), b,
                                    W.data(), rik, 0.0, dst, (int)ldX);
                      }
                  mkl_set_num_threads_local(0);
                }
                // diagonal tile and the tiles below in one multithreaded GEMM
                cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, ldT, b, (int)K, -1.0, Xp, (int)ldX, Y.data(), b,
                            1.0, T.get(), ldT);
              }
          }
        F.sec_update += since(ta);

        // diagonal block (sequential MKL: small multithreaded calls are slow)
        for (int c = 0; c < b; ++c)
          std::copy(T.get() + (size_t)ldT * c, T.get() + (size_t)ldT * c + b, D.begin() + (size_t)b * c);
        mkl_set_num_threads_local(1);
        const int info = LAPACKE_dpotrf(LAPACK_COL_MAJOR, 'L', b, D.data(), b);
        mkl_set_num_threads_local(0);
        if (info != 0)
          {
            F.ok           = false;
            F.failed_block = j;
            F.sec_total    = since(t0);
            return F;
          }
        for (int a = 0; a < b; ++a)
          logdet += std::log(D[a + (size_t)b * a]);
        F.Ld[j] = D;
        for (int c = 1; c < b; ++c)
          std::fill(F.Ld[j].begin() + (size_t)b * c, F.Ld[j].begin() + (size_t)b * c + c, 0.0);

        // compress the updated tiles and apply L_jj^{-T}
        ta              = Clock::now();
        const double *Lj = F.Ld[j].data();
#pragma omp parallel
        {
          mkl_set_num_threads_local(1);
          Work w;
#pragma omp for schedule(dynamic, 1)
          for (int t = 1; t <= nbelow; ++t)
            {
              const int    i  = j + t;
              const size_t id = (size_t)i + (size_t)nb * j;
              int          g  = guess ? guess(i, j) : -1;
              if (g < 0)
                g = (j > 0) ? std::max(F.R[(size_t)i + (size_t)nb * (j - 1)], F.R[(size_t)(i - 1) + (size_t)nb * (j - 1)]) :
                              32;
              const int r = compress_tile(b, T.get() + (size_t)t * b, ldT, eps, g, Om.data(), F.U[id], F.V[id], w);
              F.R[id]     = r;
              if (r > 0)
                cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, b, r, 1.0, Lj, b,
                            F.V[id].data(), b);
            }
          mkl_set_num_threads_local(0);
        }
        F.sec_compress += since(ta);
      }
    F.logdet = 2.0 * logdet;
    F.ok     = true;
    double s = 0, mem = (double)nb * b * b;
    long   cnt = 0;
    for (int j = 0; j < nb; ++j)
      for (int i = j + 1; i < nb; ++i)
        {
          const int r = F.R[(size_t)i + (size_t)nb * j];
          s += r;
          F.rank_max = std::max(F.rank_max, r);
          mem += 2.0 * b * r;
          ++cnt;
        }
    F.rank_mean = cnt ? s / cnt : 0;
    F.mem_gb    = mem * 8 / 1e9;
    F.sec_total = since(t0);
    return F;
  }


  // One parallel region per sweep: the diagonal triangular solve of step j is
  // done by one thread (sequential MKL), the low-rank updates of the remaining
  // tiles are shared; two barriers per step.
  void
  solve_lower(const Factor &F, const int nrhs, double *X, const int ldx)
  {
    const int  nb = F.nb, b = F.b;
    const auto t0 = Clock::now();
    double     t_trsm = 0;
#pragma omp parallel
    {
      mkl_set_num_threads_local(1);
      std::vector<double> W;
      for (int j = 0; j < nb; ++j)
        {
          double *Xj = X + (size_t)j * b;
#pragma omp single
          {
            const auto ta = Clock::now();
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasNoTrans, CblasNonUnit, b, nrhs, 1.0,
                        F.Ld[j].data(), b, Xj, ldx);
            t_trsm += since(ta);
          }
#pragma omp for schedule(dynamic, 1)
          for (int i = j + 1; i < nb; ++i)
            {
              const size_t id = (size_t)i + (size_t)nb * j;
              const int    r  = F.R[id];
              if (r == 0)
                continue;
              W.resize((size_t)r * nrhs);
              cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r, nrhs, b, 1.0, F.V[id].data(), b, Xj, ldx, 0.0,
                          W.data(), r);
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, nrhs, r, -1.0, F.U[id].data(), b, W.data(), r,
                          1.0, X + (size_t)i * b, ldx);
            }
        }
      mkl_set_num_threads_local(0);
    }
    solve_timers[0] += t_trsm;
    solve_timers[1] += since(t0) - t_trsm;
  }


  void
  solve(const Factor &F, const int nrhs, double *X, const int ldx)
  {
    solve_lower(F, nrhs, X, ldx);
    const int  nb = F.nb, b = F.b;
    const auto t0 = Clock::now();
    double     t_trsm = 0;
#pragma omp parallel
    {
      mkl_set_num_threads_local(1);
      std::vector<double> W;
      for (int j = nb - 1; j >= 0; --j)
        {
          double *Xj = X + (size_t)j * b;
#pragma omp single
          {
            const auto ta = Clock::now();
            cblas_dtrsm(CblasColMajor, CblasLeft, CblasLower, CblasTrans, CblasNonUnit, b, nrhs, 1.0,
                        F.Ld[j].data(), b, Xj, ldx);
            t_trsm += since(ta);
          }
#pragma omp for schedule(dynamic, 1)
          for (int i = 0; i < j; ++i)
            {
              const size_t id = (size_t)j + (size_t)nb * i; // tile (j, i), j > i
              const int    r  = F.R[id];
              if (r == 0)
                continue;
              W.resize((size_t)r * nrhs);
              cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, r, nrhs, b, 1.0, F.U[id].data(), b, Xj, ldx, 0.0,
                          W.data(), r);
              cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, b, nrhs, r, -1.0, F.V[id].data(), b, W.data(), r,
                          1.0, X + (size_t)i * b, ldx);
            }
        }
      mkl_set_num_threads_local(0);
    }
    solve_timers[2] += t_trsm;
    solve_timers[3] += since(t0) - t_trsm;
  }
} // namespace TLRChol
