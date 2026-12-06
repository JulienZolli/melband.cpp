# tests/CMakeLists.txt
# Test suite for melband.cpp

#================================================
# Test Infrastructure
#================================================

add_library(test_common STATIC test_common.cpp)
target_link_libraries(test_common PUBLIC bs_roformer)
target_include_directories(test_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

#================================================
# Test Registration
#================================================

# Helper: Add a test with common configuration
function(bsr_add_test name)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp")
        return()
    endif()
    
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE test_common)
    add_test(NAME ${name} COMMAND ${name})
    
    # Copy DLLs on Windows
    bsr_copy_ggml_runtime_dlls(${name})
endfunction()

# Unit tests: no external data, run by `ctest` on every build
add_executable(test_plan test_plan.cpp)
target_link_libraries(test_plan PRIVATE bs_roformer)
add_test(NAME test_plan COMMAND test_plan)

add_executable(test_activations test_activations.cpp)
target_link_libraries(test_activations PRIVATE bs_roformer)
target_include_directories(test_activations PRIVATE ../src)
add_test(NAME test_activations COMMAND test_activations)

add_executable(test_tiling test_tiling.cpp)
target_link_libraries(test_tiling PRIVATE bs_roformer)
add_test(NAME test_tiling COMMAND test_tiling WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(test_plan test_activations test_tiling PROPERTIES LABELS unit)
bsr_copy_ggml_runtime_dlls(test_tiling)

# bsr_add_test(test_audio) -> test_audio needs src/audio.cpp
add_executable(test_audio test_audio.cpp ../src/audio.cpp)
target_link_libraries(test_audio PRIVATE test_common)
target_include_directories(test_audio PRIVATE ../src ../third_party)
add_test(NAME test_audio COMMAND test_audio)
bsr_copy_ggml_runtime_dlls(test_audio)
bsr_add_test(test_component_stft)
set_tests_properties(test_audio test_component_stft PROPERTIES LABELS unit)

# The command-line tool starts and rejects bad arguments (no model needed)
if(TARGET melband)
    add_test(NAME melband_help COMMAND melband --help)
    add_test(NAME melband_bad_option COMMAND melband model.gguf in.wav out.wav --no-such-option)
    set_tests_properties(melband_bad_option PROPERTIES WILL_FAIL TRUE)
    set_tests_properties(melband_help melband_bad_option PROPERTIES LABELS unit)
endif()
