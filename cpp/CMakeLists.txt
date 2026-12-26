cmake_minimum_required(VERSION 3.18)
project(kirinki LANGUAGES C CXX VERSION 1.0.0)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Detect standalone vs embedded (e.g. Android JNI add_subdirectory)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(KIRINKI_IS_TOP_LEVEL ON)
else()
    set(KIRINKI_IS_TOP_LEVEL OFF)
endif()

option(KIRINKI_BUILD_SHARED "Build shared library target (libkirinki.so / libkirinki.dylib)" ${KIRINKI_IS_TOP_LEVEL})
option(KIRINKI_BUILD_CLI    "Build native kirinki_cli executable" ${KIRINKI_IS_TOP_LEVEL})
option(KIRINKI_BUILD_TESTS  "Build test_kernels and test_models unit tests" ${KIRINKI_IS_TOP_LEVEL})
option(KIRINKI_ENABLE_WERROR "Treat compiler warnings as errors" ON)
option(KIRINKI_ENABLE_ASAN   "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

# Core C++20 runtime sources
set(KIRINKI_CORE_SOURCES
    src/kbin_loader.cpp
    src/thread_pool.cpp
    src/lut_gemm.cpp
    src/nn_ops.cpp
    src/mel_frontend.cpp
    src/tokenizer.cpp
    src/overlap_stitcher.cpp
    src/offline_itn.cpp
    src/global_runner.cpp
    src/en110m_runner.cpp
    src/edit_runner.cpp
    src/kirinki_c_api.cpp
)

set(KIRINKI_WARNING_FLAGS -Wall -Wextra -Wshadow)
if(KIRINKI_ENABLE_WERROR)
    list(APPEND KIRINKI_WARNING_FLAGS -Werror)
endif()

set(KIRINKI_ARCH_FLAGS "")
if(ANDROID)
    if(ANDROID_ABI STREQUAL "arm64-v8a")
        # Baseline armv8-a ensures zero SIGILL on ARMv8.0 devices; FP16/dotprod kernels
        # compile via per-function target attributes or runtime-dispatched translation units.
        list(APPEND KIRINKI_ARCH_FLAGS -march=armv8-a)
    endif()
elseif(APPLE AND (CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64"))
    list(APPEND KIRINKI_ARCH_FLAGS -march=armv8.2-a+fp16+dotprod)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    list(APPEND KIRINKI_ARCH_FLAGS -march=armv8-a)
endif()

set(KIRINKI_SANITIZER_FLAGS "")
if(KIRINKI_ENABLE_ASAN)
    list(APPEND KIRINKI_SANITIZER_FLAGS -fsanitize=address,undefined -fno-omit-frame-pointer)
endif()

# Shared object library so static and shared builds compile sources only once
add_library(kirinki_obj OBJECT ${KIRINKI_CORE_SOURCES})
set_target_properties(kirinki_obj PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_include_directories(kirinki_obj
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_compile_options(kirinki_obj PRIVATE
    ${KIRINKI_WARNING_FLAGS}
    ${KIRINKI_ARCH_FLAGS}
    ${KIRINKI_SANITIZER_FLAGS}
    $<$<NOT:$<CONFIG:Debug>>:-O3>
)

# Platform system libraries (zero external deps beyond pthreads / libm / Android log)
set(KIRINKI_SYS_LIBS "")
if(NOT WIN32)
    find_package(Threads REQUIRED)
    list(APPEND KIRINKI_SYS_LIBS Threads::Threads m)
endif()
if(ANDROID)
    find_library(ANDROID_LOG_LIB log)
    if(ANDROID_LOG_LIB)
        list(APPEND KIRINKI_SYS_LIBS ${ANDROID_LOG_LIB})
    endif()
endif()

# Primary static library target: `kirinki` (also linked directly by Android JNI `kirinki_jni`)
add_library(kirinki STATIC $<TARGET_OBJECTS:kirinki_obj>)
set_target_properties(kirinki PROPERTIES
    OUTPUT_NAME kirinki
    POSITION_INDEPENDENT_CODE ON
)
target_include_directories(kirinki PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(kirinki PUBLIC ${KIRINKI_SYS_LIBS})
if(KIRINKI_ENABLE_ASAN)
    target_link_options(kirinki INTERFACE ${KIRINKI_SANITIZER_FLAGS})
endif()

# Optional shared library target: `libkirinki.so` / `libkirinki.dylib` / `kirinki.dll`
if(KIRINKI_BUILD_SHARED)
    if(WIN32)
        # On Windows, compile sources directly with KIRINKI_BUILD_SHARED=1 so KIRINKI_API
        # emits __declspec(dllexport) without affecting the static `kirinki` target.
        add_library(kirinki_shared SHARED ${KIRINKI_CORE_SOURCES})
        target_compile_definitions(kirinki_shared PRIVATE KIRINKI_BUILD_SHARED=1)
        target_include_directories(kirinki_shared
            PUBLIC
                $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_compile_options(kirinki_shared PRIVATE
            ${KIRINKI_WARNING_FLAGS}
            ${KIRINKI_ARCH_FLAGS}
            ${KIRINKI_SANITIZER_FLAGS}
            $<$<NOT:$<CONFIG:Debug>>:-O3>
        )
    else()
        add_library(kirinki_shared SHARED $<TARGET_OBJECTS:kirinki_obj>)
        target_include_directories(kirinki_shared PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        )
    endif()
    set_target_properties(kirinki_shared PROPERTIES
        OUTPUT_NAME kirinki
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}
        CXX_VISIBILITY_PRESET hidden
        C_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    target_link_libraries(kirinki_shared PRIVATE ${KIRINKI_SYS_LIBS})
    if(KIRINKI_ENABLE_ASAN)
        target_link_options(kirinki_shared PRIVATE ${KIRINKI_SANITIZER_FLAGS})
    endif()
endif()

# Native CLI for WAV transcription, parity checks, RTFx & clean/dirty RSS telemetry
if(KIRINKI_BUILD_CLI AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/kirinki_cli.cpp")
    add_executable(kirinki_cli tools/kirinki_cli.cpp)
    target_include_directories(kirinki_cli PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(kirinki_cli PRIVATE kirinki)
    target_compile_options(kirinki_cli PRIVATE
        ${KIRINKI_WARNING_FLAGS}
        ${KIRINKI_SANITIZER_FLAGS}
        $<$<NOT:$<CONFIG:Debug>>:-O3>
    )
    if(KIRINKI_ENABLE_ASAN)
        target_link_options(kirinki_cli PRIVATE ${KIRINKI_SANITIZER_FLAGS})
    endif()
endif()

# Unit tests
if(KIRINKI_BUILD_TESTS)
    enable_testing()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kernels.cpp")
        add_executable(test_kernels tests/test_kernels.cpp)
        target_include_directories(test_kernels PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(test_kernels PRIVATE kirinki)
        target_compile_options(test_kernels PRIVATE
            ${KIRINKI_WARNING_FLAGS}
            ${KIRINKI_ARCH_FLAGS}
            ${KIRINKI_SANITIZER_FLAGS}
            $<$<NOT:$<CONFIG:Debug>>:-O3>
        )
        if(KIRINKI_ENABLE_ASAN)
            target_link_options(test_kernels PRIVATE ${KIRINKI_SANITIZER_FLAGS})
        endif()
        add_test(NAME test_kernels COMMAND test_kernels)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_models.cpp")
        add_executable(test_models tests/test_models.cpp)
        target_include_directories(test_models PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_SOURCE_DIR}/src
        )
        target_link_libraries(test_models PRIVATE kirinki)
        target_compile_options(test_models PRIVATE
            ${KIRINKI_WARNING_FLAGS}
            ${KIRINKI_ARCH_FLAGS}
            ${KIRINKI_SANITIZER_FLAGS}
            $<$<NOT:$<CONFIG:Debug>>:-O3>
        )
        if(KIRINKI_ENABLE_ASAN)
            target_link_options(test_models PRIVATE ${KIRINKI_SANITIZER_FLAGS})
        endif()
        add_test(NAME test_models COMMAND test_models)
    endif()
endif()
