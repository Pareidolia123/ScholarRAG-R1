#!/bin/bash
# 阶段 4 SFT：Qwen2.5-7B-Instruct + LoRA，数据由 make_sft_data.py 生成。用 llm-eda 环境的 ms-swift 4.1.1，两张卡数据并行。
#   bash train_sft.sh <sft jsonl> <输出目录>
# loss 只算 assistant 的回复（loss_scale default）；超过 24k token 的样本丢掉（v1 数据 353 条中 4 条）。
set -e
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,5} NPROC_PER_NODE=2
~/anaconda3/envs/llm-eda/bin/swift sft \
    --model /data5/jiadong/models/Qwen2.5-7B-Instruct \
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
