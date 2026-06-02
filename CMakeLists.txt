cmake_minimum_required(VERSION 3.16)
project(hjm_cpp CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O2")

# --- Eigen ---------------------------------------------------------------
# Prefer the CMake package; fall back to the Homebrew include dir.
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  set(EIGEN_CANDIDATES
      /opt/homebrew/include/eigen3
      /usr/local/include/eigen3
      /usr/include/eigen3)
  foreach(_dir ${EIGEN_CANDIDATES})
    if(EXISTS "${_dir}/Eigen/Dense")
      set(EIGEN_INCLUDE_DIR "${_dir}")
      break()
    endif()
  endforeach()
  if(NOT EIGEN_INCLUDE_DIR)
    message(FATAL_ERROR "Eigen3 not found (looked for Eigen/Dense under ${EIGEN_CANDIDATES})")
  endif()
  message(STATUS "Using Eigen headers at ${EIGEN_INCLUDE_DIR}")
endif()

add_executable(hjm
  src/Csv.cpp
  src/Calibration.cpp
  src/McEngine.cpp
  src/Pricing.cpp
  src/LatexWriter.cpp
  src/main.cpp
)

target_include_directories(hjm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(Eigen3_FOUND)
  target_link_libraries(hjm PRIVATE Eigen3::Eigen)
else()
  target_include_directories(hjm PRIVATE ${EIGEN_INCLUDE_DIR})
endif()

# Record the source-tree paths so the program can find data/ and templates/
# without an install step.
target_compile_definitions(hjm PRIVATE
  HJM_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
