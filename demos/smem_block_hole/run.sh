#!/usr/bin/env bash
# LV1 入口（C5 R1：验证命令以 docker run 起手）
#   镜像 tag 与 C4 base 同源，取 devel 变体以提供 nvcc
#   宿主编排、容器内编译执行；结论数据只认这条路径（宿主直接 nvcc 仅供语法自检）
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out

docker run --rm --gpus all \
  -v "$PWD":/w -w /w \
  nvidia/cuda:13.0.1-devel-ubuntu24.04 \
  bash -lc 'nvcc -O3 -arch=native -o probe probe.cu && ./probe' | tee out/run.log
