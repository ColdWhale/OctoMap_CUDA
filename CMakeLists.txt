cmake_minimum_required(VERSION 3.18)
project(cuda_octomap_sort_reduce_demo LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(octomap REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(OpenMP)

list(APPEND CMAKE_PREFIX_PATH "/opt/ros/noetic")
find_package(roscpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(rosbag REQUIRED)

set(CUDA_OCTOMAP_LIB_SOURCES
    src/leaf_key.cpp
    src/window.cu
    src/fake_scan.cpp
    src/chunk_kernels.cu
)

# Object library: compiled once, linked into both the shared lib and the demo exe.
# The demo links these objects directly so it never depends on a stale .so at runtime.
add_library(cuda_octomap_core OBJECT ${CUDA_OCTOMAP_LIB_SOURCES})

target_include_directories(cuda_octomap_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
        ${OCTOMAP_INCLUDE_DIRS}
)

target_link_libraries(cuda_octomap_core PUBLIC CUDA::cudart ${OCTOMAP_LIBRARIES})

if(OpenMP_CXX_FOUND)
    target_link_libraries(cuda_octomap_core PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(cuda_octomap_core PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:${OpenMP_CXX_FLAGS}>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
endif()

set(CUDA_OCTOMAP_CUDA_PROPS
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_ARCHITECTURES 75
    POSITION_INDEPENDENT_CODE ON
)

set_target_properties(cuda_octomap_core PROPERTIES ${CUDA_OCTOMAP_CUDA_PROPS})

add_library(cuda_octomap_sort_reduce SHARED $<TARGET_OBJECTS:cuda_octomap_core>)
target_compile_definitions(cuda_octomap_sort_reduce PRIVATE CUDA_OCTOMAP_BUILD_SHARED)
set_target_properties(cuda_octomap_sort_reduce PROPERTIES
    ${CUDA_OCTOMAP_CUDA_PROPS}
    OUTPUT_NAME cuda_octomap_sort_reduce
)

add_executable(cuda_octomap_sort_reduce_demo
    demo/main.cpp
    demo/simulated_scan.cpp
    demo/bag_pose.cpp
)

target_include_directories(cuda_octomap_sort_reduce_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/demo
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OCTOMAP_INCLUDE_DIRS}
    ${roscpp_INCLUDE_DIRS}
    ${sensor_msgs_INCLUDE_DIRS}
    ${tf2_ros_INCLUDE_DIRS}
    ${tf2_geometry_msgs_INCLUDE_DIRS}
    ${rosbag_INCLUDE_DIRS}
)

target_link_libraries(cuda_octomap_sort_reduce_demo PRIVATE
    cuda_octomap_core
    CUDA::cudart
    ${OCTOMAP_LIBRARIES}
    ${roscpp_LIBRARIES}
    ${sensor_msgs_LIBRARIES}
    ${tf2_ros_LIBRARIES}
    ${tf2_geometry_msgs_LIBRARIES}
    ${rosbag_LIBRARIES}
)

if(OpenMP_CXX_FOUND)
    target_link_libraries(cuda_octomap_sort_reduce_demo PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(cuda_octomap_sort_reduce_demo PRIVATE ${OpenMP_CXX_FLAGS})
endif()

set_target_properties(cuda_octomap_sort_reduce_demo PROPERTIES ${CUDA_OCTOMAP_CUDA_PROPS})
