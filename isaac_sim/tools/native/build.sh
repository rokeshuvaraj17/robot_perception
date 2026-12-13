#!/usr/bin/env bash
# Build the native Nav2 AMCL harness against the installed ROS 2 Jazzy nav2_amcl libraries (no sudo).
set -e
cd "$(dirname "$0")"
R=/opt/ros/jazzy
g++ -O2 -std=c++17 amcl_lf_native.cpp -I$R/include/nav2_amcl -I$R/include -L$R/lib -Wl,-rpath,$R/lib \
  -lsensors_lib -lmap_lib -lpf_lib -o amcl_lf_native
echo built tools/native/amcl_lf_native
