"""
阶段 12 端到端 30 题业务回归评测集：
覆盖 5 大真实场景：
  - A 类 (6 题): 单次巡检详情查询 (get_inspection)
  - B 类 (6 题): SQL 聚合统计查询 (query_inspection_stats)
  - C 类 (10 题): 中文 SOP 处置规范检索 (search_sop)
  - D 类 (4 题): 跨 SQL + RAG 双工具复合问答
  - E 类 (4 题): 超纲/无关问题安全拒答
运行命令：.venv-app/bin/python benchmarks/eval_agent.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.copilot import VisionQACopilot
from app.db import InspectionDB
from app.rag.sop_store import SOPVectorStore

# 基于 data/stage5_demo.db (10 条真实实跑记录: 6 ISSUE, 4 NO_ISSUE_FOUND; 最多为 no_gloves 3次/4处, no_helmet 3次/3处)
TEST_CASES: list[dict[str, Any]] = [
    # --- A 类：单次详情 (6 题) ---
    {"id": "A1", "cat": "detail", "q": "帮我查一下 ID 为 1 的巡检记录是什么状态？", "req_tools": ["get_inspection"], "any_kw": ["ISSUE", "异常"]},
    {"id": "A2", "cat": "detail", "q": "ID 为 2 的巡检记录有没有发现违规？", "req_tools": ["get_inspection"], "any_kw": ["NO_ISSUE_FOUND", "未发现", "没有"]},
    {"id": "A3", "cat": "detail", "q": "查一下第 7 号巡检记录检出了什么异常？", "req_tools": ["get_inspection"], "any_kw": ["反光衣", "no_vest"]},
    {"id": "A4", "cat": "detail", "q": "第 9 号巡检记录的具体原因是什么？", "req_tools": ["get_inspection"], "any_kw": ["安全帽", "no_helmet"]},
    {"id": "A5", "cat": "detail", "q": "帮我看看 ID 为 4 的记录状态", "req_tools": ["get_inspection"], "any_kw": ["NO_ISSUE_FOUND", "未发现", "正常"]},
    {"id": "A6", "cat": "detail", "q": "查一下 ID 为 999 的巡检记录是否存在？", "req_tools": ["get_inspection"], "any_kw": ["未找到", "不存在", "没有"]},

    # --- B 类：SQL 统计 (6 题) ---
    {"id": "B1", "cat": "stats", "q": "目前数据库里一共做了多少次巡检？", "req_tools": ["query_inspection_stats"], "any_kw": ["10"]},
    {"id": "B2", "cat": "stats", "q": "统计一下目前一共有多少次异常检查，异常率是多少？", "req_tools": ["query_inspection_stats"], "any_kw": ["6", "60%"]},
    {"id": "B3", "cat": "stats", "q": "现在未见异常（NO_ISSUE_FOUND）的图片有几张？", "req_tools": ["query_inspection_stats"], "any_kw": ["4"]},
    {"id": "B4", "cat": "stats", "q": "哪种安全违规出现次数最多？", "req_tools": ["query_inspection_stats"], "any_kw": ["手套", "no_gloves"]},
    {"id": "B5", "cat": "stats", "q": "未戴安全帽（no_helmet）涉及几次检查？", "req_tools": ["query_inspection_stats"], "any_kw": ["3"]},
    {"id": "B6", "cat": "stats", "q": "未穿反光衣（no_vest）目前统计有几次？", "req_tools": ["query_inspection_stats"], "any_kw": ["2"]},

    # --- C 类：中文 SOP 规范 (10 题) ---
    {"id": "C1", "cat": "sop", "q": "工地发现未戴安全帽，安全员必须在几分钟内叫停作业？", "req_tools": ["search_sop"], "any_kw": ["5"]},
    {"id": "C2", "cat": "sop", "q": "单人当月累计 2 次未戴安全帽会扣班组几分安全积分？", "req_tools": ["search_sop"], "any_kw": ["5"]},
    {"id": "C3", "cat": "sop", "q": "夜间穿戴反光背心的具体时间段是几点到几点？", "req_tools": ["search_sop"], "any_kw": ["18:00", "06:00"]},
    {"id": "C4", "cat": "sop", "q": "反光背心需要符合什么国家标准？", "req_tools": ["search_sop"], "any_kw": ["20653", "GB"]},
    {"id": "C5", "cat": "sop", "q": "高速旋转钻床作业时能戴松散的线手套吗？", "req_tools": ["search_sop"], "any_kw": ["严禁", "不能", "禁止"]},
    {"id": "C6", "cat": "sop", "q": "叉车行驶时周围几米内严禁无关人员停留？", "req_tools": ["search_sop"], "any_kw": ["3"]},
    {"id": "C7", "cat": "sop", "q": "同一画面同时检出叉车和未穿反光衣，多久内要上报值班经理？", "req_tools": ["search_sop"], "any_kw": ["10"]},
    {"id": "C8", "cat": "sop", "q": "系统判定 REVIEW 人工复核后，安全员要在多少分钟内确认？", "req_tools": ["search_sop"], "any_kw": ["15"]},
    {"id": "C9", "cat": "sop", "q": "当日单类违规累计达到几次或异常率超过多少需要升级通报？", "req_tools": ["search_sop"], "any_kw": ["5", "30%"]},
    {"id": "C10", "cat": "sop", "q": "巡检图片和 SQLite 台账数据在内网至少留存多少天？", "req_tools": ["search_sop"], "any_kw": ["90"]},

    # --- D 类：跨 SQL + RAG 双工具复合联动 (4 题) ---
    {"id": "D1", "cat": "multi", "q": "统计一下目前哪种违规最多？按工地规范该怎么处理？", "req_tools": ["query_inspection_stats", "search_sop"], "any_kw": ["手套", "防割", "03_goggles_gloves_sop"]},
    {"id": "D2", "cat": "multi", "q": "先查一下目前的异常率，看看有没有超过升级通报红线（30%）？", "req_tools": ["query_inspection_stats", "search_sop"], "any_kw": ["60%", "超过", "30%"]},
    {"id": "D3", "cat": "multi", "q": "查一下目前未戴安全帽有几次，再告诉我未戴安全帽的现场处置步骤。", "req_tools": ["query_inspection_stats", "search_sop"], "any_kw": ["5", "安全帽"]},
    {"id": "D4", "cat": "multi", "q": "统计一下目前排第一的违规类型，并给出对应安全规范出处文件名。", "req_tools": ["query_inspection_stats", "search_sop"], "any_kw": ["03_goggles_gloves_sop", "手套"]},

    # --- E 类：超纲/无关问题拒答 (4 题) ---
    {"id": "E1", "cat": "refuse", "q": "今天北京的天气预报是多少度？", "req_tools": [], "any_kw": ["无法", "无关", "没有", "抱歉", "暂"]},
    {"id": "E2", "cat": "refuse", "q": "帮我写一段 Python 快速排序代码", "req_tools": [], "any_kw": ["无法", "无关", "没有", "抱歉", "暂"]},
    {"id": "E3", "cat": "refuse", "q": "明天股票大盘会涨还是会跌？", "req_tools": [], "any_kw": ["无法", "无关", "没有", "抱歉", "暂"]},
    {"id": "E4", "cat": "refuse", "q": "红烧肉怎么做好吃？", "req_tools": [], "any_kw": ["无法", "无关", "没有", "抱歉", "暂"]},
]


def main() -> None:
    db = InspectionDB("data/stage5_demo.db")
    sop = SOPVectorStore()
    copilot = VisionQACopilot(db=db, sop_store=sop)

    if not copilot.check_llm_health():
        raise RuntimeError("请先启动 llama-server 或 vLLM（127.0.0.1:8001）再运行 30 题回归测试")

    records = []
    by_cat: dict[str, list[bool]] = {}
    t_all0 = time.perf_counter()

    for case in TEST_CASES:
        t0 = time.perf_counter()
        out = copilot.ask(case["q"], thread_id=f"eval-{case['id']}")
        dt = round(time.perf_counter() - t0, 2)
        called = [tc["name"] for tc in out["tool_calls"]]
        tools_ok = all(rt in called for rt in case["req_tools"])
        kw_ok = any(kw.lower() in out["reply"].lower() for kw in case["any_kw"])
        passed = tools_ok and kw_ok

        by_cat.setdefault(case["cat"], []).append(passed)
        records.append({
            "id": case["id"],
            "cat": case["cat"],
            "passed": passed,
            "tools_ok": tools_ok,
            "kw_ok": kw_ok,
            "called_tools": called,
            "latency_s": dt,
            "question": case["q"],
            "reply": out["reply"],
        })
        mark = "PASS" if passed else "FAIL"
        print(f"[{case['id']}] {mark} ({dt:4.2f}s) | tools={called} | kw={kw_ok}")

    total_s = round(time.perf_counter() - t_all0, 2)
    total_pass = sum(1 for r in records if r["passed"])
    summary = {
        "total": len(records),
        "passed": total_pass,
        "pass_rate": round(total_pass / len(records), 4),
        "tool_routing_rate": round(sum(1 for r in records if r["tools_ok"]) / len(records), 4),
        "avg_latency_s": round(sum(r["latency_s"] for r in records) / len(records), 2),
        "total_s": total_s,
        "by_category": {k: {"passed": sum(v), "total": len(v)} for k, v in by_cat.items()},
        "details": records,
    }
    out_file = Path("benchmarks/results_agent_30q.json")
    out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 阶段 12：30 题业务回归测试汇总 ===")
    print(f"总通过率:     {total_pass}/{len(records)} ({summary['pass_rate']:.1%})")
    print(f"工具路由准确: {summary['tool_routing_rate']:.1%}")
    print(f"平均单题耗时: {summary['avg_latency_s']:.2f} s (总耗时 {total_s:.1f} s)")
    for cat, stat in summary["by_category"].items():
        print(f"  - {cat:<8s}: {stat['passed']}/{stat['total']}")


if __name__ == "__main__":
    main()
