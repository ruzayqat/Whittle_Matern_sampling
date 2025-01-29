# - Try to find thrust

find_path (THRUST_INCLUDE_DIR version.h
    HINTS ${THRUST_DIR} ${THRUST_DIR}/include ${THRUST_DIR}/thrust
)

if (THRUST_INCLUDE_DIR)
    message(STATUS "Found THRUST")
    message(STATUS "THRUST include path: ${THRUST_INCLUDE_DIR}")
else()
    message(STATUS "THRUST NOT FOUND.")
endif()
