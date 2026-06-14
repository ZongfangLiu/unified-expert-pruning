#!/bin/bash
set -euo pipefail

bash experiments/unified-cli.sh \
  0,1 \
  Qwen/Qwen3-30B-A3B-Instruct-2507 \
  msan \
  0.25 \
  42 \
  allenai/c4 \
  128

bash experiments/unified-cli.sh \
  1 \
  allenai/OLMoE-1B-7B-0125-Instruct \
  msan \
  0.25 \
  42 \
  allenai/c4 \
  128

bash experiments/unified-cli.sh \
  0,1 \
  baidu/ERNIE-4.5-21B-A3B-PT \
  msan \
  0.25 \
  42 \
  allenai/c4 \
  128