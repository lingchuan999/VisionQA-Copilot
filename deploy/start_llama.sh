#!/usr/bin/env bash
# 阶段 7 / 阶段 9 本地大模型启动脚本（llama.cpp / llama-server）
# 日常 Agent 模式 (默认 3B Q4 保障双工具稳定调用): bash deploy/start_llama.sh
# 8 并发压测模式 (1.5B Q4 与 vLLM 公平对比):      bash deploy/start_llama.sh bench

set -euo pipefail

HOST="${LLM_HOST:-127.0.0.1}"
PORT="${LLM_PORT:-8001}"
ALIAS="${LLM_MODEL:-visionqa-llm}"
MODE="${1:-dev}"

if [[ "${MODE}" == "bench" ]]; then
  MODEL_PATH="${LLM_GGUF_PATH:-models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
  [[ -f "${MODEL_PATH}" ]] || { echo "未找到模型文件: ${MODEL_PATH}" >&2; exit 1; }
  exec llama-server \
    -m "${MODEL_PATH}" \
    --alias "${ALIAS}" \
    --host "${HOST}" --port "${PORT}" \
    -ngl 99 -c 8192 -np 8 --cache-ram 0 --jinja
else
  DEFAULT_DEV="models/llm/qwen2.5-3b-instruct-q4_k_m.gguf"
  [[ -f "${DEFAULT_DEV}" ]] || DEFAULT_DEV="models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf"
  MODEL_PATH="${LLM_GGUF_PATH:-${DEFAULT_DEV}}"
  [[ -f "${MODEL_PATH}" ]] || { echo "未找到模型文件: ${MODEL_PATH}" >&2; exit 1; }
  exec llama-server \
    -m "${MODEL_PATH}" \
    --alias "${ALIAS}" \
    --host "${HOST}" --port "${PORT}" \
    -ngl 99 -c 4096 -np 1 --cache-ram 0 --jinja
fi
