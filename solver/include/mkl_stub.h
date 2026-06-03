// Stub for MKL when not available
#ifndef MKL_STUB_H
#define MKL_STUB_H

#ifndef HAS_MKL
static inline void
mkl_set_num_threads(int n)
{
  (void)n;
}
static inline int
mkl_get_max_threads(void)
{
  return 1;
}
#endif

#endif
