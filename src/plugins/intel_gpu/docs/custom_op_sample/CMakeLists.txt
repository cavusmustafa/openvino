# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
#

cmake_minimum_required(VERSION 3.13)
project(gpu_custom_op_sample CXX)

set(CMAKE_CXX_STANDARD 17)
find_package(OpenVINO REQUIRED COMPONENTS Runtime)

add_executable(gpu_custom_op main.cpp)
target_link_libraries(gpu_custom_op PRIVATE openvino::runtime)
