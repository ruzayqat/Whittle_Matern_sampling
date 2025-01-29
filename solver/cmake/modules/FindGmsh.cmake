##############################################################
# Try to find Gmsh                                           #
#                                                            #
# Once done this will define:                                #
#  GMSH_FOUND   - system has Gmsh                            #
#  GMSH_INC     - Gmsh include directory (static or dynamic) #
#  GMSH_LIB     - Gmsh library                               #
#                                                            #
# Usage:                                                     #
#  find_package(Gmsh)                                        #
#                                                            #
# Setting these changes the behavior of the search           #
#  GMSH_INC     - Gmsh include directory                     #
#  GMSH_LIB     - Gmsh library path (static or dynamic)      #
##############################################################

## Try to set GMSH_LIB and GMSH_INC from environment variables ##
#################################################################
if(NOT DEFINED GMSH_LIBRARY)
  find_library(GMSH_LIBRARY NAMES libgmsh.dylib OR libgmsh.so HINTS $ENV{GMSH_LIBRARY} ${GMSH_DIR}/lib NO_CACHE)
endif()
if(NOT DEFINED GMSH_INCLUDE_DIR)
  find_path(GMSH_INCLUDE_DIR gmsh.h HINTS $ENV{GMSH_INCLUDE_DIR} ${GMSH_DIR}/include NO_CACHE)
endif()

## CMake check and done ##
##########################
# include(FindPackageHandleStandardArgs)
# find_package_handle_standard_args(Gmsh
#   "Gmsh could not be found: be sure to set GMSH_LIBRARY and GMSH_INCLUDE_DIR in your environment variables"
#   GMSH_LIBRARY GMSH_INCLUDE_DIR)

if (GMSH_INCLUDE_DIR AND GMSH_LIBRARY)
    message(STATUS "Found Gmsh")
    message(STATUS "Gmsh include path: ${GMSH_INCLUDE_DIR}")
    message(STATUS "Gmsh library: ${GMSH_LIBRARY}")
else()
    message(STATUS "Gmsh NOT FOUND.")
endif()