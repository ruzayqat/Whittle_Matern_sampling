# Executable
set(_target "${PROJECT_NAME}-lib")

set(_sources
	parameter.cc
	integral_fractional_laplacian.cc
	be_integration.cc
	h2opus_wrappers.cc
	h2_integral_fractional_laplacian.cc
	local_assembler.cc
	dealii_utilities.cc
	variable_kernel.cc
	mg_tools.cc
	singular_integral_tools.cc
	inverse_matrix.cc
)

set(_mpi_sources
	parameter.cc
	be_integration.cc
	h2opus_wrappers.cc
	# mpi_integral_fractional_laplacian.cc
	local_assembler.cc
	dealii_utilities.cc
	variable_kernel.cc
	mpi_variable_order.cc
	mg_tools.cc
	gmsh_ellipse.cc
	spde_utilities.cc
	singular_integral_tools.cc
	inverse_matrix.cc
	tlr_likelihood.cc
	tlr_cholesky.cc
	tlr_kernels.cc
)

# SIMD kernels of the direct assembly (AVX2 intrinsics + libmvec log/exp).
set_source_files_properties(tlr_kernels.cc PROPERTIES COMPILE_OPTIONS "-O3;-march=x86-64-v3")

file(GLOB_RECURSE _headers ../include/*.h)

set(_deps 
	${h2opus_LIBRARY}
	${GMSH_LIBRARY}
	Eigen3::Eigen
)
# MKL (gfortran LP64 interface, GNU OpenMP threading) and OpenMP: used by the
# H2OPUS TLR module and the TLR likelihood (tlr_likelihood.cc).
if(DEFINED ENV{MKLROOT})
  set(_mkl_lib "$ENV{MKLROOT}/lib/intel64")
  list(APPEND _deps ${_mkl_lib}/libmkl_gf_lp64.so ${_mkl_lib}/libmkl_gnu_thread.so ${_mkl_lib}/libmkl_core.so)
endif()
find_package(OpenMP REQUIRED)
list(APPEND _deps OpenMP::OpenMP_CXX)

add_library(${_target} SHARED ${_sources} ${_headers})
add_library(mpi-${_target} SHARED ${_mpi_sources} ${_headers})

DEAL_II_SETUP_TARGET(${_target})
DEAL_II_SETUP_TARGET(mpi-${_target})
target_link_libraries(${_target} ${_deps})
target_link_libraries(mpi-${_target} ${_deps})

add_definitions(-DRESOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/../resources\")


add_executable(mpi_main_triangulation mpi_main_triangulation.cc)
deal_ii_setup_target(mpi_main_triangulation)
target_link_libraries(mpi_main_triangulation mpi-${_target})

add_executable(mpi_main_assembling mpi_main_assembling.cc)
deal_ii_setup_target(mpi_main_assembling)
target_link_libraries(mpi_main_assembling mpi-${_target})

add_executable(mpi_main_square mpi_main_square.cc)
deal_ii_setup_target(mpi_main_square)
target_link_libraries(mpi_main_square mpi-${_target})

add_executable(mpi_main_covariance mpi_main_covariance.cc)
deal_ii_setup_target(mpi_main_covariance)
target_link_libraries(mpi_main_covariance mpi-${_target})

add_executable(mpi_main_likelihood mpi_main_likelihood.cc)
deal_ii_setup_target(mpi_main_likelihood)
target_link_libraries(mpi_main_likelihood mpi-${_target})

# Scalable TLR likelihood server (Section 4, Algorithm 1); needs MKL (BLAS,
# LAPACKE) and OpenMP for the shared-memory TLR phases.
add_executable(mpi_main_tlr_mle mpi_main_tlr_mle.cc)
deal_ii_setup_target(mpi_main_tlr_mle)
target_link_libraries(mpi_main_tlr_mle mpi-${_target})

add_executable(mpi_main_ellipse mpi_main_ellipse.cc)
deal_ii_setup_target(mpi_main_ellipse)
target_link_libraries(mpi_main_ellipse mpi-${_target})
deal_ii_setup_target(mpi_main_ellipse)
target_link_libraries(mpi_main_ellipse mpi-${_target})
