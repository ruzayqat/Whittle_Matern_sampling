// Stub for OpenMP when not available
#ifndef OMP_STUB_H
#define OMP_STUB_H

#ifndef _OPENMP
static inline void
omp_set_num_threads(int n)
{
  (void)n;
}
static inline int
omp_get_max_threads(void)
{
  return 1;
}
#endif

#endif
