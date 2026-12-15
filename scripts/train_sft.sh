#!/bin/bash
# SFT：Qwen2.5-7B-Instruct + LoRA，数据由 scholarrag/training/sft_data.py 生成。ms-swift 4.1.1，两张卡数据并行。
#   bash scripts/train_sft.sh <sft jsonl> <输出目录>      # 环境变量 MODEL 可指定本地模型目录
# loss 只算 assistant 的回复（loss_scale default）；超过 24k token 的样本丢掉。
set -e
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1} NPROC_PER_NODE=2
swift sft \
    --model "${MODEL:-Qwen/Qwen2.5-7B-Instruct}" \
    --dataset "$1" \
    --output_dir "$2" \
    --tuner_type lora --lora_rank 32 --lora_alpha 64 --target_modules all-linear \
    --agent_template hermes --loss_scale default \
    --max_length 24576 --truncation_strategy delete \
    --torch_dtype bfloat16 --attn_impl sdpa --gradient_checkpointing true \
    --per_device_train_batch_size 1 --gradient_accumulation_steps 8 \
    --learning_rate 1e-4 --warmup_ratio 0.03 --num_train_epochs 3 \
    --save_strategy epoch --save_only_model true --logging_steps 5 \
    --dataset_num_proc 4
