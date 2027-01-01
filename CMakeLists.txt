cmake_minimum_required(VERSION 3.20)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})
find_package(nanobind CONFIG REQUIRED)

if(NOT "$ENV{SOX_ROOT}" STREQUAL "")
  find_path(SOX_INCLUDE_DIR sox.h PATHS "$ENV{SOX_ROOT}/include" PATH_SUFFIXES sox NO_DEFAULT_PATH)
else()
  find_program(SOX_EXECUTABLE sox)
  if(SOX_EXECUTABLE)
    file(REAL_PATH "${SOX_EXECUTABLE}" _sox)
    cmake_path(GET _sox PARENT_PATH _sox_bin)
    cmake_path(GET _sox_bin PARENT_PATH _sox_root)
  endif()
  find_path(
    SOX_INCLUDE_DIR sox.h
    HINTS "${_sox_root}/include"
    PATHS /usr/include /usr/local/include /opt/homebrew/include
    PATH_SUFFIXES sox # RHEL/Fedora sox-devel installs include/sox/sox.h
  )
endif()
if(NOT SOX_INCLUDE_DIR)
  message(FATAL_ERROR "sox.h not found: install the libsox headers (libsox-dev, sox-devel, brew install sox) or set SOX_ROOT")
endif()

nanobind_add_module(_core STABLE_ABI NB_STATIC src/sox_effects/sox_effects.cpp)
target_compile_features(_core PRIVATE cxx_std_17)
target_include_directories(_core PRIVATE "${SOX_INCLUDE_DIR}")
target_link_libraries(_core PRIVATE ${CMAKE_DL_LIBS})
install(TARGETS _core LIBRARY DESTINATION sox_effects)
