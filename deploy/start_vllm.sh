#!/usr/bin/env bash
# 阶段 11 vLLM 部署启动脚本（RTX 4050 6GB 防爆显存核验参数）
# 启动前请先停止 llama-server，避免并发争抢 6GB 显存！
# 运行命令：bash deploy/start_vllm.sh

set -euo pipefail

MODEL_ID="${VLLM_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
HOST="${LLM_HOST:-127.0.0.1}"
PORT="${LLM_PORT:-8001}"
ALIAS="${LLM_MODEL:-visionqa-llm}"

exec .venv-vllm/bin/vllm serve "${MODEL_ID}" \
  --served-model-name "${ALIAS}" \
  --host "${HOST}" --port "${PORT}" \
  --dtype half \
  --gpu-memory-utilization 0.75 \
  --max-model-len 2048 \
  --max-num-seqs 8 \
  --max-num-batched-tokens 2048 \
  --enforce-eager \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
