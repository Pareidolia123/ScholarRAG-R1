#!/bin/bash
# GRPO：从合并了 SFT LoRA 的模型出发，再训一个 LoRA。ms-swift 4.1.1，默认两张卡（CUDA_VISIBLE_DEVICES 可改成一张），vLLM 与训练共用显存（colocate）。
#   先在另一个窗口启动工具服务：CUDA_VISIBLE_DEVICES=1 python -m scholarrag.training.serve_tools
#   bash scripts/train_grpo.sh <合并后的模型> <grpo jsonl> <输出目录> [其他 swift 参数，如 --adapters <上一轮 LoRA> 接着训]
# 每步 4 道题 × 8 条轨迹，每次只前向一条（4 条一起算 logits 要 34G，会 OOM），梯度累积按卡数调整；奖励只有官方判分（答对 1，答错或没作答 0）；beta=0 不要参考模型。
set -e
cd "$(dirname "$0")/.."

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export NPROC_PER_NODE=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)
swift rlhf --rlhf_type grpo \
    --model "$1" \
    --dataset "$2" \
    --output_dir "$3" \
    --external_plugins scholarrag/training/grpo_plugin.py --multi_turn_scheduler airqa --max_turns 8 --reward_funcs airqa \
    --tuner_type lora --lora_rank 32 --lora_alpha 64 --target_modules all-linear \
    --agent_template hermes \
    --use_vllm true --vllm_mode colocate --vllm_gpu_memory_utilization 0.4 --vllm_max_model_len 24576 \
    --sleep_level 1 --offload_model true --offload_optimizer true \
    --max_length 24576 --max_completion_length 2048 \
    --num_generations 8 --per_device_train_batch_size 1 --gradient_accumulation_steps $((32 / NPROC_PER_NODE)) \
    --temperature 1.0 --beta 0.0 \
    --torch_dtype bfloat16 --attn_impl sdpa --gradient_checkpointing true \
    --learning_rate 1e-5 --warmup_ratio 0.05 --num_train_epochs 1 \
    --save_steps 5 --save_only_model true --logging_steps 1 --log_completions true \
    --dataset_num_proc 1 "${@:4}"
