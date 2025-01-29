# - Try to find exafmm

find_path (EXAFMM_INCLUDE_DIR exafmm_t.h
    HINTS ${EXAFMM_DIR} ${EXAFMM_DIR}/include ${EXAFMM_DIR}/exafmm-t
)
find_library (EXAFMM_LIBRARY
    NAMES libexafmm-t.a
    HINTS ${EXAFMM_DIR}/build ${EXAFMM_DIR}/lib
)

if (EXAFMM_INCLUDE_DIR)
    message(STATUS "Found exafmm-t")
    message(STATUS "exafmm-t include path: ${EXAFMM_INCLUDE_DIR}")
    message(STATUS "exafmm-t library: ${EXAFMM_LIBRARY}")
else()
    message(STATUS "exafmm-t NOT FOUND.")
endif()
