# - Try to find FractionalDunfordTaylor

find_path (FractionalDunfordTaylor_INCLUDE_DIR spectral_fractional_laplacian.h
    HINTS ${FractionalDunfordTaylor_DIR}/include/fractionalDT/
)
find_library (FractionalDunfordTaylor_LIBRARY
    NAMES libfractional-diffusion-lib.a
    HINTS ${FractionalDunfordTaylor_DIR}/lib ${FractionalDunfordTaylor_DIR}/build/src
)
if (FractionalDunfordTaylor_INCLUDE_DIR AND FractionalDunfordTaylor_LIBRARY)
    set(FractionalDunfordTaylor_INCLUDE_DIR ${FractionalDunfordTaylor_INCLUDE_DIR}/../)
    message(STATUS "Found FractionalDunfordTaylor")
    message(STATUS "FractionalDunfordTaylor include path: ${FractionalDunfordTaylor_INCLUDE_DIR}")
    message(STATUS "FractionalDunfordTaylor library: ${FractionalDunfordTaylor_LIBRARY}")
else()
    message(STATUS "FractionalDunfordTaylor NOT FOUND.")
endif()
