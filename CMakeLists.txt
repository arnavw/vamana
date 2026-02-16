cmake_minimum_required(VERSION 3.15)
project(Vamana VERSION 1 LANGUAGES CXX)

set(CMAKE_BUILD_TYPE Release)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(APPLE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=native -mcx16 -pthread")
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG -DSTATS -DHOMEGROWN")

include(CheckIPOSupported)
check_ipo_supported(RESULT supported OUTPUT error)

if( supported )
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -flto=auto")
endif()

include(FetchContent)
FetchContent_Declare(
  parlaylib
  GIT_REPOSITORY https://github.com/cmuparlay/parlaylib.git
  GIT_TAG        master
)
FetchContent_MakeAvailable(parlaylib)

FetchContent_Declare(
    simsimd
    GIT_REPOSITORY https://github.com/ashvardanian/simsimd.git
    GIT_TAG main
    GIT_SHALLOW TRUE
)
if(NOT simsimd_POPULATED)
    FetchContent_Populate(simsimd)
endif()

add_library(simsimd INTERFACE)
target_include_directories(simsimd
    INTERFACE
        ${simsimd_SOURCE_DIR}/include
)

add_library(vamana_core INTERFACE)
target_include_directories(vamana_core 
    INTERFACE 
        ${PROJECT_SOURCE_DIR}/include
        ${simsimd_SOURCE_DIR}/include
)
find_package(Threads QUIET)
target_link_libraries(vamana_core
    INTERFACE
        parlay
        simsimd
        $<$<BOOL:${Threads_FOUND}>:Threads::Threads>
        ${CMAKE_DL_LIBS}
)

add_executable(build_index src/build.cpp)
target_link_libraries(build_index
    PRIVATE
        vamana_core
)

