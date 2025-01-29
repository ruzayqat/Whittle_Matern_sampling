# - Try to find h2opus

find_path (h2opus_INCLUDE_DIR h2opus.h
    HINTS ${H2OPUS_DIR}/include
)
find_library (h2opus_LIBRARY
    NAMES libh2opus.a OR libh2opus.dylib OR libh2opus.so
    HINTS ${H2OPUS_DIR}/lib
)
if (h2opus_INCLUDE_DIR AND h2opus_LIBRARY)
    message(STATUS "Found h2opus")
    message(STATUS "h2opus include path: ${h2opus_INCLUDE_DIR}")
    message(STATUS "h2opus library: ${h2opus_LIBRARY}")
else()
    message(STATUS "h2opus NOT FOUND.")
endif()
