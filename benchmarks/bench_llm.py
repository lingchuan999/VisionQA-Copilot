"""
阶段 11 双推理引擎（llama.cpp vs vLLM）单/多并发压测脚本（经 Codex CLI 终审加固）：
- 强校验收到非空文本与 [DONE] 结束标志才计为成功
- 显式记录 usage_source（server_usage vs chunk_fallback），记录预热前基线显存与峰值显存
- 支持追加写入 benchmarks/results_llm.csv
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

PROMPT_POOL = [
    "请简要说明工地发现工人未戴安全帽时的现场处置步骤和考核要求。",
    "施工现场夜间作业穿戴反光背心有哪些时间段和反光条要求？",
    "打磨切割作业时未佩戴护目镜存在什么风险？安全员应如何处置？",
    "高速旋转钻床作业时为什么严禁佩戴松散的线手套？请分点说明。",
    "进入钢筋加工棚和吊装区对劳保安全靴有哪些硬性规定？",
    "叉车作业区人车分流的安全距离是多少米？复合隐患怎么上报？",
    "巡检系统什么情况下会判定为 REVIEW 人工复核？安全员多久内确认？",
    "当日工地巡检单类违规达到多少次或异常率超过多少需要升级上报？",
    "请给工地新入场班组写一段 100 字左右的早班安全防护交底提醒。",
    "请对比未戴安全帽与未穿反光衣在施工现场高风险区域的主要危害。",
    "如何区分巡检统计里的异常图片次数和异常框总数？请举个简单例子。",
    "如果巡检摄像头出现背光或起雾导致漏检，现场运维和安全员如何配合？",
    "请总结工地安全台账数据不出内网的私有化留存周期与合规要点。",
    "高处作业面如果出现人员拒不佩戴安全帽的情况，应按哪级流程处理？",
    "搬运玻璃与带电检修分别应佩戴什么类型的防护手套？请简要区分。",
    "请为项目安全总监起草一份 80 字的每日巡检异常率超标专项整改通知。",
]


def query_gpu_mem_mib() -> int:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return 0
    try:
        return int(res.stdout.strip().splitlines()[0])
    except Exception:
        return 0


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


async def send_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": "你是工地安全巡检专家，请用简洁准确的中文回答。"},
            {"role": "user", "content": prompt},
        ],
    }
    async with sem:
        t0 = time.perf_counter()
        first_tok_at: float | None = None
        completion_tokens = 0
        chunk_count = 0
        saw_done = False
        try:
            async with client.stream("POST", f"{base_url}/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    body = line[6:].strip()
                    if body == "[DONE]":
                        saw_done = True
                        break
                    obj = json.loads(body)
                    usage = obj.get("usage")
                    if usage and usage.get("completion_tokens"):
                        completion_tokens = int(usage["completion_tokens"])
                    choices = obj.get("choices") or []
                    if choices:
                        piece = (choices[0].get("delta") or {}).get("content") or ""
                        if piece:
                            if first_tok_at is None:
                                first_tok_at = time.perf_counter()
                            chunk_count += 1
            t_end = time.perf_counter()
            if not saw_done or chunk_count == 0:
                return {"ok": False, "error": "incomplete_or_empty_stream", "ttft_ms": 0.0, "e2e_ms": 0.0, "tokens": 0, "has_usage": False}
            has_usage = completion_tokens > 0
            tokens = completion_tokens if has_usage else chunk_count
            return {
                "ok": True,
                "ttft_ms": ((first_tok_at or t_end) - t0) * 1000.0,
                "e2e_ms": (t_end - t0) * 1000.0,
                "tokens": tokens,
                "has_usage": has_usage,
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc), "ttft_ms": 0.0, "e2e_ms": 0.0, "tokens": 0, "has_usage": False}


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    base_url = args.base_url.rstrip("/")
    vram_baseline = query_gpu_mem_mib()
    peak_vram = [vram_baseline]
    stop_evt = threading.Event()

    def sampler() -> None:
        while not stop_evt.is_set():
            m = query_gpu_mem_mib()
            if m > peak_vram[0]:
                peak_vram[0] = m
            time.sleep(0.2)

    t_sampler = threading.Thread(target=sampler, daemon=True)
    t_sampler.start()

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            warm_sem = asyncio.Semaphore(1)
            for i in range(args.warmup):
                await send_one(client, warm_sem, base_url, args.model, PROMPT_POOL[i], args.max_tokens)

            sem = asyncio.Semaphore(args.concurrency)
            prompts = [PROMPT_POOL[i % len(PROMPT_POOL)] for i in range(args.num_requests)]
            t_wall0 = time.perf_counter()
            results = await asyncio.gather(
                *[send_one(client, sem, base_url, args.model, p, args.max_tokens) for p in prompts]
            )
            wall_s = time.perf_counter() - t_wall0
    finally:
        stop_evt.set()
        t_sampler.join(timeout=1.0)

    oks = [r for r in results if r["ok"]]
    ttfts = [r["ttft_ms"] for r in oks]
    e2es = [r["e2e_ms"] for r in oks]
    total_tokens = sum(r["tokens"] for r in oks)
    throughput = total_tokens / max(wall_s, 1e-6)
    usage_source = "server_usage" if oks and all(r["has_usage"] for r in oks) else "chunk_fallback"

    row = {
        "group": args.group,
        "backend": args.backend,
        "model_format": args.model_format,
        "concurrency": args.concurrency,
        "requests": args.num_requests,
        "max_tokens": args.max_tokens,
        "success_rate": round(len(oks) / len(results), 4),
        "usage_source": usage_source,
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "e2e_p50_ms": round(percentile(e2es, 50), 1),
        "e2e_p95_ms": round(percentile(e2es, 95), 1),
        "total_tokens": total_tokens,
        "wall_s": round(wall_s, 2),
        "throughput_tps": round(throughput, 1),
        "vram_baseline_mib": vram_baseline,
        "peak_vram_mib": peak_vram[0],
    }

    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="VisionQA Copilot 双引擎 LLM 并发压测工具")
    parser.add_argument("--group", required=True, help="实验组编号，如 A1 / A2 / B1 / B2")
    parser.add_argument("--backend", required=True, help="llama.cpp 或 vLLM")
    parser.add_argument("--model-format", required=True, help="如 1.5B-GGUF-Q4_K_M 或 1.5B-FP16")
    parser.add_argument("--concurrency", type=int, required=True, help="并发数 (1 或 8)")
    parser.add_argument("--num-requests", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model", default="visionqa-llm")
    parser.add_argument("--csv", default="benchmarks/results_llm.csv")
    args = parser.parse_args()

    row = asyncio.run(run_benchmark(args))
    print(json.dumps(row, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
