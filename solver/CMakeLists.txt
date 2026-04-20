CMAKE_MINIMUM_REQUIRED(VERSION 3.15)

message(STATUS "")
message(STATUS "=== CMake Version ${CMAKE_VERSION} ===")
message(STATUS "")

if(NOT CMAKE_BUILD_TYPE)
    message(STATUS "CMAKE_BUILD_TYPE is set by default (DEBUG).")
    set(sCMAKE_BUILD_TYPE DEBUG)
else()
    message(STATUS "CMAKE_BUILD_TYPE is set by user (" ${CMAKE_BUILD_TYPE} ").")
endif()

message(STATUS "")

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/cmake/modules/")

# project setting
PROJECT(integral_fractional_laplaican)
set(PROJECT_TESTS tests)
set(PROJECT_NAME integral-fractional-diffusion)

#set(CMAKE_CXX_COMPILER "mpicxx")

# check compilers supprot c++11 standard
include(CheckCXXCompilerFlag)
CHECK_CXX_COMPILER_FLAG("-std=c++11" COMPILER_SUPPORTS_CXX11)

# if(COMPILER_SUPPORTS_CXX11)
#     set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wl,--no-as-needed -O3 -L//usr/local/lib/openmpi/lib -Wl,-rpath,/usr/local/lib/openmpi/lib -lopen-pal -std=c++11 -std=c++14")
# else()
#     message(STATUS "The compiler ${CMAKE_CXX_COMPILER} has no C++11 support. Please use a different C++ compiler.")
# endif()

# find deal.II 9.4
FIND_PACKAGE(deal.II 9.4.0 REQUIRED
    HINTS ${deal.II_DIR} ${DEAL_II_DIR} ../ ../../ $ENV{DEAL_II_DIR})

DEAL_II_INITIALIZE_CACHED_VARIABLES()

# find H2OPUS
SET(H2OPUS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../h2opus)
FIND_PACKAGE(h2opus REQUIRED)
include_directories(${h2opus_INCLUDE_DIR})

# find THRUST headers
SET(THRUST_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../thrust)
FIND_PACKAGE(thrust REQUIRED)
include_directories(${THRUST_DIR})

# find GMESH
FIND_PACKAGE(Gmsh REQUIRED)
include_directories(${GMSH_INCLUDE_DIR})

# MKL headers (runtime threading controlled via mkl_set_num_threads)
set(MKL_INCLUDE_DIR "$ENV{MKLROOT}/include" CACHE PATH "MKL include directory")
if(NOT EXISTS "${MKL_INCLUDE_DIR}/mkl_service.h")
    set(MKL_INCLUDE_DIR "/opt/intel/oneapi/mkl/2024.1/include")
endif()
if(EXISTS "${MKL_INCLUDE_DIR}/mkl_service.h")
    include_directories(${MKL_INCLUDE_DIR})
    message(STATUS "MKL headers at ${MKL_INCLUDE_DIR}")
endif()

# find Eigen
find_package(Eigen3 3.3 REQUIRED NO_MODULE
    HINTS ${EIGEN3_ROOT} ${EIGEN3_DIR}
)
if(Eigen3_FOUND)
    message(STATUS "Found eigen3 headers at " ${EIGEN3_INCLUDE_DIR})
    include_directories(${EIGEN3_INCLUDE_DIR})
endif()


include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include/")
add_subdirectory(source source)

# setup google tests
option(PROJECT_ENABLE_TESTS "Enable tests." ON)

if(PROJECT_ENABLE_TESTS)
    enable_testing()

    find_package(GTest REQUIRED)
    include_directories(${GTEST_INCLUDE_DIR})
    message(STATUS "GTest headers at " ${GTEST_INCLUDE_DIR})

    add_subdirectory(tests tests)
    message(STATUS "GTests enabled.")
endif()



# additional target to perform clang-format ####################################
find_program(CLANG_FORMAT NAMES "clang-format")

if(CLANG_FORMAT)
    message(STATUS "Found clang-format at ${CLANG_FORMAT}")

    # get all project files
    file(GLOB_RECURSE ALL_SOURCE_FILES *.cc *.h)
    add_custom_target(
        indent
        COMMAND clang-format
        -i
        ${ALL_SOURCE_FILES})
else()
    message(STATUS "clang-format NOT FOUND.")
endif()
