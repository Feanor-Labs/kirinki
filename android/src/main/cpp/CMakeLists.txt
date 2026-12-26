cmake_minimum_required(VERSION 3.22.1)
project(kirinki_android_jni LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Locate the shared C++20/NEON runtime at public_repo/cpp/
get_filename_component(
    KIRINKI_CPP_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../../cpp"
    ABSOLUTE
)

if(NOT EXISTS "${KIRINKI_CPP_DIR}/include/kirinki.h")
    message(FATAL_ERROR "Could not locate kirinki.h under ${KIRINKI_CPP_DIR}/include")
endif()

option(KIRINKI_BUILD_TESTS "Build C++ unit tests when embedding kirinki runtime" OFF)
option(KIRINKI_JNI_HEADER_ONLY_CHECK "Compile kirinki_jni.cpp as object-only without linking libkirinki" OFF)

if(KIRINKI_JNI_HEADER_ONLY_CHECK)
    add_library(kirinki_jni OBJECT kirinki_jni.cpp)
    target_include_directories(kirinki_jni PRIVATE "${KIRINKI_CPP_DIR}/include")
else()
    if(NOT EXISTS "${KIRINKI_CPP_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "Expected shared native runtime CMakeLists.txt at ${KIRINKI_CPP_DIR}/CMakeLists.txt")
    endif()
    add_subdirectory("${KIRINKI_CPP_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/kirinki_cpp")

    add_library(kirinki_jni SHARED kirinki_jni.cpp)
    target_include_directories(kirinki_jni PRIVATE "${KIRINKI_CPP_DIR}/include")
    target_link_libraries(kirinki_jni PRIVATE kirinki)

    if(ANDROID)
        find_library(ANDROID_LOG_LIB log)
        target_link_libraries(kirinki_jni PRIVATE "${ANDROID_LOG_LIB}")
    endif()
endif()

target_compile_options(kirinki_jni PRIVATE
    -Wall
    -Wextra
    -Werror
    -Wpedantic
    -Wshadow
    -fvisibility=hidden
)

if(NOT ANDROID)
    find_package(JNI REQUIRED)
    target_include_directories(kirinki_jni PRIVATE ${JNI_INCLUDE_DIRS})
endif()
