#pragma once

// SIMD kernels for the direct (region-aware) assembly of the density and of
// the far-field coupling in TLRLikelihood: sums of the tabulated Matern kernel
// over contiguous point sets.  Compiled separately with AVX2 (explicit
// intrinsics, vector log/exp from libmvec); the inputs are clamped so that no
// infinities or NaNs occur.

#include <cstddef>

namespace TLRKernels
{
  // View of a kernel table: g[k] = log gamma at log r = t0 + k dt.
  struct TableView
  {
    double        t0    = 0; // log r of node 0
    double        idt   = 1; // 1 / dt
    double        umax  = 0; // largest admissible grid coordinate (M - 3 - tiny)
    double        r2min = 0; // squared distances are clamped to >= r2min (grid coordinate >= 1)
    const double *g     = nullptr;
  };

  // sum_j w[j] gamma(|(x, y) - (px[j], py[j])|); points closer than
  // sqrt(r2min) must carry zero weight (attached cells).
  double
  group_sum(const TableView &T,
            double           x,
            double           y,
            const double    *px,
            const double    *py,
            const double    *w,
            std::size_t      n);

  // out[k] = gamma(sqrt(max(r2[k], r2min))), k < n.
  void
  values_r2(const TableView &T, const double *r2, double *out, std::size_t n);
} // namespace TLRKernels
