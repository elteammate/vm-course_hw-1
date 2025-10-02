cmake_minimum_required(VERSION 4.0)
project(vm_course_01)

set(CMAKE_CXX_STANDARD 20)

add_definitions(-O0)

add_executable(vm_course_01 main.cpp la.h)
target_include_directories(vm_course_01 PRIVATE numcpp/include)
