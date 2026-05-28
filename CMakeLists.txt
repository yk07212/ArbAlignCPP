cmake_minimum_required(VERSION 3.10)

# Set the project name
project(ArbAlignCPP)

# Specify the C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)
set(CMAKE_CXX_EXTENSIONS OFF)



# Add the sources for the project
set(SOURCES
    src/main.cpp
    src/molecule.cpp
)

# Add the headers for the project (optional, for IDE integration or custom configurations)
set(HEADERS
)


#Eigen
include(FetchContent)
FetchContent_Declare(
  eigen
  GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
  GIT_TAG        3.4.0  # Specify the version tag you need
)
FetchContent_MakeAvailable(eigen)

# Add the executable
add_executable(ArbAlignCPP ${SOURCES})

# Include the headers directory
target_include_directories(ArbAlignCPP PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
find_package(OpenMP REQUIRED)
target_link_libraries(ArbAlignCPP PRIVATE Eigen3::Eigen OpenMP::OpenMP_CXX)

# Detect the operating system
if (WIN32)
    message(STATUS "Configuring for Windows")
    # Windows-specific settings (if any)
elseif (UNIX)
    message(STATUS "Configuring for Linux/Unix")
    # Linux-specific settings (if any)
    target_compile_options(ArbAlignCPP PRIVATE -mavx2)
endif()
