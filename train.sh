#!/bin/bash

# 设置环境变量（分布式训练所需）
export CUDA_VISIBLE_DEVICES=0,1  # 仅使用 GPU 0
export OMP_NUM_THREADS=4      # 调整 CPU 线程数

# 使用 torchrun 启动单卡分布式训练
torchrun \
  --nproc_per_node=2 \
  --master_port=29500 \
  ./train.py \
  --depth=16 \
  --bs=192 \
  --ep=200 \
  --fp16=1 \
  --alng=1e-3 \
  --auto_resume=1 \
  --local_out_dir_pth ./local_output/ \
  --wpe=0.1