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
	gmsh_graded_rectangle_test.cc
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
	mpi_concentric_test.cc
	mpi_spde_square_test.cc
	mpi_spde_line_cov_test.cc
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

# Add GTest library directory to rpath so dyld can find it at runtime
get_target_property(_gtest_main_loc GTest::gtest_main IMPORTED_LOCATION_RELEASE)
if(NOT _gtest_main_loc)
    get_target_property(_gtest_main_loc GTest::gtest_main IMPORTED_LOCATION)
endif()
if(_gtest_main_loc)
	get_filename_component(_gtest_lib_dir "${_gtest_main_loc}" DIRECTORY)
endif()

function(_append_unique_build_rpath target_name rpath_dir)
	if(NOT rpath_dir)
		return()
	endif()

	get_target_property(_existing_rpath ${target_name} BUILD_RPATH)
	if(NOT _existing_rpath)
		set(_existing_rpath "")
	endif()

	list(FIND _existing_rpath "${rpath_dir}" _idx)
	if(_idx EQUAL -1)
		set_property(TARGET ${target_name} APPEND PROPERTY BUILD_RPATH "${rpath_dir}")
	endif()
endfunction()

add_executable(${_target} ${_source_tests})
DEAL_II_SETUP_TARGET(${_target} RELEASE)
target_link_libraries(${_target} ${_deps})
_append_unique_build_rpath(${_target} "${_gtest_lib_dir}")
GTEST_DISCOVER_TESTS(${_target} DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)

add_executable(mpi-${_target} ${_mpi_source_tests})
DEAL_II_SETUP_TARGET(mpi-${_target} RELEASE)
target_link_libraries(mpi-${_target} ${_mpi_deps})
_append_unique_build_rpath(mpi-${_target} "${_gtest_lib_dir}")
GTEST_DISCOVER_TESTS(mpi-${_target} DISCOVERY_TIMEOUT 600 DISCOVERY_MODE PRE_TEST)