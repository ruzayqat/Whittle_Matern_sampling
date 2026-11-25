// Compiled with -O3 -march=x86-64-v3 (see source/CMakeLists.txt).  With AVX2
// the loops use explicit intrinsics and glibc's libmvec vector log/exp
// (_ZGVdN4v_log, _ZGVdN4v_exp, <= 4 ulp); a scalar loop handles the rest.
#include <FractionalVO/tlr_kernels.h>

#include <algorithm>
#include <cmath>

#if defined(__AVX2__) && defined(__FMA__) && defined(__x86_64__)
#  include <immintrin.h>
#  define TLR_KERNELS_AVX2 1
extern "C"
{
  __m256d
  _ZGVdN4v_log(__m256d);
  __m256d
  _ZGVdN4v_exp(__m256d);
}
#endif

namespace TLRKernels
{
  namespace
  {
    inline double
    interp(const double *g, const double u)
    {
      const int    i  = (int)u;
      const double f  = u - i;
      const double gm = g[i - 1], g0 = g[i], g1 = g[i + 1], g2 = g[i + 2];
      // 4-point Lagrange interpolation on the uniform log r grid
      return -f * (f - 1) * (f - 2) * (1.0 / 6.0) * gm + (f + 1) * (f - 1) * (f - 2) * 0.5 * g0 -
             (f + 1) * f * (f - 2) * 0.5 * g1 + (f + 1) * f * (f - 1) * (1.0 / 6.0) * g2;
    }

    inline double
    value_r2(const TableView &T, const double r2)
    {
      const double u = std::min((0.5 * std::log(std::max(r2, T.r2min)) - T.t0) * T.idt, T.umax);
      return std::exp(interp(T.g, u));
    }

#ifdef TLR_KERNELS_AVX2
    // gamma for 4 squared distances
    inline __m256d
    value4(const TableView &T, __m256d r2)
    {
      const __m256d half = _mm256_set1_pd(0.5), one = _mm256_set1_pd(1.0), two = _mm256_set1_pd(2.0);
      const __m256d sixth = _mm256_set1_pd(1.0 / 6.0);
      r2                  = _mm256_max_pd(r2, _mm256_set1_pd(T.r2min));
      const __m256d lr    = _ZGVdN4v_log(r2);
      __m256d       u     = _mm256_mul_pd(_mm256_fmsub_pd(half, lr, _mm256_set1_pd(T.t0)), _mm256_set1_pd(T.idt));
      u                   = _mm256_min_pd(u, _mm256_set1_pd(T.umax));
      const __m128i i     = _mm256_cvttpd_epi32(u); // u >= 1
      const __m256d f     = _mm256_sub_pd(u, _mm256_cvtepi32_pd(i));
      const __m256d gm    = _mm256_i32gather_pd(T.g - 1, i, 8);
      const __m256d g0    = _mm256_i32gather_pd(T.g, i, 8);
      const __m256d g1    = _mm256_i32gather_pd(T.g + 1, i, 8);
      const __m256d g2    = _mm256_i32gather_pd(T.g + 2, i, 8);
      const __m256d fm1   = _mm256_sub_pd(f, one), fm2 = _mm256_sub_pd(f, two), fp1 = _mm256_add_pd(f, one);
      const __m256d a     = _mm256_mul_pd(fm1, fm2); // (f-1)(f-2)
      const __m256d c     = _mm256_mul_pd(fp1, f);   // (f+1) f
      // -f(f-1)(f-2)/6 gm + (f+1)(f-1)(f-2)/2 g0 - (f+1)f(f-2)/2 g1 + (f+1)f(f-1)/6 g2
      __m256d v = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(f, a), sixth), gm);
      v         = _mm256_fmsub_pd(_mm256_mul_pd(_mm256_mul_pd(fp1, a), half), g0, v);
      v         = _mm256_fnmadd_pd(_mm256_mul_pd(_mm256_mul_pd(c, fm2), half), g1, v);
      v         = _mm256_fmadd_pd(_mm256_mul_pd(_mm256_mul_pd(c, fm1), sixth), g2, v);
      return _ZGVdN4v_exp(v);
    }
#endif
  } // namespace


  double
  group_sum(const TableView &T,
            const double     x,
            const double     y,
            const double    *px,
            const double    *py,
            const double    *w,
            const std::size_t n)
  {
    std::size_t j = 0;
    double      s = 0;
#ifdef TLR_KERNELS_AVX2
    const __m256d vx = _mm256_set1_pd(x), vy = _mm256_set1_pd(y);
    __m256d       acc = _mm256_setzero_pd();
    for (; j + 4 <= n; j += 4)
      {
        const __m256d dx = _mm256_sub_pd(vx, _mm256_loadu_pd(px + j));
        const __m256d dy = _mm256_sub_pd(vy, _mm256_loadu_pd(py + j));
        const __m256d r2 = _mm256_fmadd_pd(dx, dx, _mm256_mul_pd(dy, dy));
        acc              = _mm256_fmadd_pd(value4(T, r2), _mm256_loadu_pd(w + j), acc);
      }
    alignas(32) double buf[4];
    _mm256_store_pd(buf, acc);
    s = (buf[0] + buf[1]) + (buf[2] + buf[3]);
#endif
    for (; j < n; ++j)
      {
        const double dx = x - px[j], dy = y - py[j];
        s += value_r2(T, dx * dx + dy * dy) * w[j];
      }
    return s;
  }


  void
  values_r2(const TableView &T, const double *r2, double *out, const std::size_t n)
  {
    std::size_t k = 0;
#ifdef TLR_KERNELS_AVX2
    for (; k + 4 <= n; k += 4)
      _mm256_storeu_pd(out + k, value4(T, _mm256_loadu_pd(r2 + k)));
#endif
    for (; k < n; ++k)
      out[k] = value_r2(T, r2[k]);
  }
} // namespace TLRKernels
