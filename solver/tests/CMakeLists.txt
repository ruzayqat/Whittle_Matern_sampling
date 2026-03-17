set(_target ${PROJECT_TESTS})

set(_main gtest_main.cc)
set(_tests 
	constant_order_test.cc
	variable_order_test.cc
	kd_tree_test.cc
	hmatrix_test.cc
	assembling_test.cc
	h2_variable_order_test.cc
	mg_tools_test.cc
	quadrature_test.cc
	variable_kernel_test.cc
)
set(_source_tests 
	${_main}
	${_tests}
)


set(_mpi_main mpi_gtest_main.cc)
set(_mpi_tests
	mpi_random_vector_test.cc
	mpi_convergence_test.cc
	mpi_random_test.cc
	mpi_ma_test.cc
)
set(_mpi_source_tests
	${_mpi_main}
	${_mpi_tests})

set(_deps 
	${PROJECT_NAME}-lib 
	${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES}
)
set(_mpi_deps 
	mpi-${PROJECT_NAME}-lib 
	${GTEST_LIBRARIES} ${GTEST_MAIN_LIBRARIES}
)

add_definitions(-DRESOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/../resources\")


add_executable(${_target} ${_source_tests})
DEAL_II_SETUP_TARGET(${_target} DEBUG)
target_link_libraries(${_target} ${_deps})
GTEST_DISCOVER_TESTS(${_target} DISCOVERY_TIMEOUT 300)

add_executable(mpi-${_target} ${_mpi_source_tests})
DEAL_II_SETUP_TARGET(mpi-${_target} DEBUG)
target_link_libraries(mpi-${_target} ${_mpi_deps})
GTEST_DISCOVER_TESTS(mpi-${_target} DISCOVERY_TIMEOUT 300)