"""
阶段 7 本地大模型 HTTP 调测脚本：
1. 流式调用本地 OpenAI 兼容接口 (http://127.0.0.1:8001/v1/chat/completions)，实测首字延迟 TTFT 与生成速度；
2. 测试原生 Function Calling (tools)，验证 Qwen2.5-1.5B 能正确决定调用业务工具并生成结构化参数。
运行命令：.venv-app/bin/python learning/05_llm_http_demo.py
"""

import json
import time
import httpx

BASE_URL = "http://127.0.0.1:8001/v1"
MODEL_NAME = "visionqa-llm"

# 【动手小练习修改处】：把下面的问题改成任意工地安全问题，看看本地大模型怎么流式回答！
STREAM_QUESTION = "请用两句大白话解释：工地上为什么必须戴安全帽？"


def demo_stream_chat() -> None:
    print(f"=== 1. 流式对话测试 (model={MODEL_NAME}) ===")
    print(f"问：{STREAM_QUESTION}\n答：", end="", flush=True)

    payload = {
        "model": MODEL_NAME,
        "stream": True,
        "temperature": 0.2,
        "max_tokens": 160,
        "messages": [
            {"role": "system", "content": "你是一名简洁专业的工地安全巡检助手。"},
            {"role": "user", "content": STREAM_QUESTION},
        ],
    }

    t0 = time.perf_counter()
    first_token_at = None
    chunks = 0
    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", f"{BASE_URL}/chat/completions", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                delta = json.loads(data_str)["choices"][0].get("delta", {})
                piece = delta.get("content") or ""
                if piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    chunks += 1
                    print(piece, end="", flush=True)

    total_s = time.perf_counter() - t0
    ttft_ms = ((first_token_at or time.perf_counter()) - t0) * 1000.0
    tps = chunks / max(total_s, 1e-6)
    print(f"\n\n[实测性能] 首字延迟 TTFT={ttft_ms:.1f} ms | 总耗时={total_s:.2f} s | 约 {tps:.1f} chunks/s\n")


def demo_tool_calling() -> None:
    print("=== 2. Function Calling 工具调用能力验证 ===")
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_inspection_stats",
                "description": "查询指定日期范围内的工地安全巡检异常统计数据",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "start_date": {"type": "string", "description": "开始日期 YYYY-MM-DD"},
                        "end_date": {"type": "string", "description": "结束日期 YYYY-MM-DD"},
                    },
                    "required": ["start_date", "end_date"],
                },
            },
        }
    ]
    payload = {
        "model": MODEL_NAME,
        "temperature": 0.0,
        "tools": tools,
        "tool_choice": "auto",
        "messages": [
            {"role": "user", "content": "帮我查一下 2026-12-30 到 2026-12-31 的工地违规统计数据"},
        ],
    }
    resp = httpx.post(f"{BASE_URL}/chat/completions", json=payload, timeout=60.0)
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    print("模型返回的 tool_calls:", json.dumps(msg.get("tool_calls"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    demo_stream_chat()
    demo_tool_calling()
