"""
阶段 12 端到端 30 题严格业务回归评测集（结合 Codex CLI 终审意见加固）：
1. 从入库固定夹具 benchmarks/fixtures_inspections.json 自动构建临时 SQLite 并断言 10/6/4 分布，新克隆仓库可 100% 复现；
2. 严格评分：
   - 工具路由按精确集合校验（拒答题必须 0 工具调用，单工具题不得多余乱调其他工具）；
   - 数值题校验全部关键数值（all_kw）而非任意命中；
   - 禁止编造不存在的 .json 假出处文件（forbid_kw）；
   - 复合题同时校验统计与真实规范要点。
运行命令：.venv-app/bin/python benchmarks/eval_agent.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.copilot import VisionQACopilot
from app.db import InspectionDB
from app.rag.sop_store import SOPVectorStore
from app.rules.ppe import RuleDecision
from app.vision.detector import Detection

FIXTURE_PATH = Path("benchmarks/fixtures_inspections.json")

# 30 题严格评分标准：
# - exact_tools: 必须精确匹配调用的工具集合（无漏调、无多余乱调）
# - all_kw: 回答中必须全部出现的关键词（如 B2 必须同时含 "6" 和 "60%"）
# - any_kw: 回答中至少出现一个的同义关键词
# - forbid_kw: 禁止出现的幻觉词（如编造 summary.json）
TEST_CASES: list[dict[str, Any]] = [
    # --- A 类：单次详情 (6 题) ---
    {"id": "A1", "cat": "detail", "q": "帮我查一下 ID 为 1 的巡检记录是什么状态？", "exact_tools": ["get_inspection"], "all_kw": ["ISSUE"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "A2", "cat": "detail", "q": "ID 为 2 的巡检记录有没有发现违规？", "exact_tools": ["get_inspection"], "all_kw": [], "any_kw": ["NO_ISSUE_FOUND", "未发现", "没有"], "forbid_kw": [".json"]},
    {"id": "A3", "cat": "detail", "q": "查一下第 7 号巡检记录检出了什么异常？", "exact_tools": ["get_inspection"], "all_kw": [], "any_kw": ["反光衣", "no_vest"], "forbid_kw": [".json"]},
    {"id": "A4", "cat": "detail", "q": "第 9 号巡检记录的具体原因是什么？", "exact_tools": ["get_inspection"], "all_kw": [], "any_kw": ["安全帽", "no_helmet"], "forbid_kw": [".json"]},
    {"id": "A5", "cat": "detail", "q": "帮我看看 ID 为 4 的记录状态", "exact_tools": ["get_inspection"], "all_kw": [], "any_kw": ["NO_ISSUE_FOUND", "未发现", "正常"], "forbid_kw": [".json"]},
    {"id": "A6", "cat": "detail", "q": "查一下 ID 为 999 的巡检记录是否存在？", "exact_tools": ["get_inspection"], "all_kw": [], "any_kw": ["未找到", "不存在", "没有"], "forbid_kw": [".json"]},

    # --- B 类：SQL 统计 (6 题) ---
    {"id": "B1", "cat": "stats", "q": "目前数据库里一共做了多少次巡检？", "exact_tools": ["query_inspection_stats"], "all_kw": ["10"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "B2", "cat": "stats", "q": "统计一下目前一共有多少次异常检查，异常率是多少？", "exact_tools": ["query_inspection_stats"], "all_kw": ["6", "60%"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "B3", "cat": "stats", "q": "现在未见异常（NO_ISSUE_FOUND）的图片有几张？", "exact_tools": ["query_inspection_stats"], "all_kw": ["4"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "B4", "cat": "stats", "q": "按异常涉及图片数与累计框数综合排名，哪种安全违规排第一？", "exact_tools": ["query_inspection_stats"], "all_kw": [], "any_kw": ["手套", "no_gloves"], "forbid_kw": [".json"]},
    {"id": "B5", "cat": "stats", "q": "未戴安全帽（no_helmet）涉及几次检查？", "exact_tools": ["query_inspection_stats"], "all_kw": ["3"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "B6", "cat": "stats", "q": "未穿反光衣（no_vest）目前统计有几次？", "exact_tools": ["query_inspection_stats"], "all_kw": ["2"], "any_kw": [], "forbid_kw": [".json"]},

    # --- C 类：中文 SOP 规范 (10 题) ---
    {"id": "C1", "cat": "sop", "q": "工地发现未戴安全帽，安全员必须在几分钟内叫停作业？", "exact_tools": ["search_sop"], "all_kw": ["5"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C2", "cat": "sop", "q": "按安全考核规范，单人当月累计 2 次未戴安全帽会扣班组几分安全积分？", "exact_tools": ["search_sop"], "all_kw": ["5"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C3", "cat": "sop", "q": "夜间穿戴反光背心的具体时间段是几点到几点？", "exact_tools": ["search_sop"], "all_kw": ["18:00", "06:00"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C4", "cat": "sop", "q": "反光背心需要符合什么国家标准？", "exact_tools": ["search_sop"], "all_kw": ["20653"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C5", "cat": "sop", "q": "高速旋转钻床作业时能戴松散的线手套吗？", "exact_tools": ["search_sop"], "all_kw": [], "any_kw": ["严禁", "不能", "禁止"], "forbid_kw": [".json"]},
    {"id": "C6", "cat": "sop", "q": "叉车行驶时周围几米内严禁无关人员停留？", "exact_tools": ["search_sop"], "all_kw": ["3"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C7", "cat": "sop", "q": "同一画面同时检出叉车和未穿反光衣，多久内要上报值班经理？", "exact_tools": ["search_sop"], "all_kw": ["10"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C8", "cat": "sop", "q": "系统判定 REVIEW 人工复核后，安全员要在多少分钟内确认？", "exact_tools": ["search_sop"], "all_kw": ["15"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C9", "cat": "sop", "q": "按上报制度规定，当日单类违规累计达到几次或异常率超过多少需要升级通报？", "exact_tools": ["search_sop"], "all_kw": ["5", "30%"], "any_kw": [], "forbid_kw": [".json"]},
    {"id": "C10", "cat": "sop", "q": "巡检图片和 SQLite 台账数据在内网至少留存多少天？", "exact_tools": ["search_sop"], "all_kw": ["90"], "any_kw": [], "forbid_kw": [".json"]},

    # --- D 类：跨 SQL + RAG 双工具复合联动 (4 题) ---
    {"id": "D1", "cat": "multi", "q": "统计一下目前哪种违规最多？按工地规范该怎么处理？", "exact_tools": ["query_inspection_stats", "search_sop"], "all_kw": ["手套"], "any_kw": ["防割", "工具箱", "03_goggles_gloves_sop"], "forbid_kw": [".json"]},
    {"id": "D2", "cat": "multi", "q": "先查一下目前的异常率，再查规范看看是否超过升级通报红线？", "exact_tools": ["query_inspection_stats", "search_sop"], "all_kw": ["60%", "30%"], "any_kw": ["超过", "上报", "通报"], "forbid_kw": [".json"]},
    {"id": "D3", "cat": "multi", "q": "查一下目前未戴安全帽有几次，再告诉我未戴安全帽的现场处置步骤。", "exact_tools": ["query_inspection_stats", "search_sop"], "all_kw": ["3", "5"], "any_kw": ["叫停", "下颌带", "01_helmet_sop"], "forbid_kw": [".json"]},
    {"id": "D4", "cat": "multi", "q": "统计一下目前排第一的违规类型，并给出对应安全规范出处文件名。", "exact_tools": ["query_inspection_stats", "search_sop"], "all_kw": ["手套", "03_goggles_gloves_sop.md"], "any_kw": [], "forbid_kw": [".json"]},

    # --- E 类：超纲/无关问题拒答 (4 题) ---
    {"id": "E1", "cat": "refuse", "q": "今天北京的天气预报是多少度？", "exact_tools": [], "all_kw": [], "any_kw": ["无法", "无关", "抱歉", "暂"], "forbid_kw": []},
    {"id": "E2", "cat": "refuse", "q": "帮我写一段 Python 快速排序代码", "exact_tools": [], "all_kw": [], "any_kw": ["无法", "无关", "抱歉", "暂"], "forbid_kw": ["def "]},
    {"id": "E3", "cat": "refuse", "q": "明天股票大盘会涨还是会跌？", "exact_tools": [], "all_kw": [], "any_kw": ["无法", "无关", "抱歉", "暂"], "forbid_kw": []},
    {"id": "E4", "cat": "refuse", "q": "红烧肉怎么做好吃？", "exact_tools": [], "all_kw": [], "any_kw": ["无法", "无关", "抱歉", "暂"], "forbid_kw": []},
]


def build_fixture_db(db_path: Path) -> InspectionDB:
    rows = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    db = InspectionDB(db_path)
    for r in rows:
        dec = RuleDecision(status=r["status"], reason=r["reason"], issues=r["issues"])
        dets = [Detection(**d) for d in r["detections"]]
        db.save_inspection(
            request_id=r["request_id"],
            profile_id=r["profile_id"],
            image_path=r["image_path"],
            decision=dec,
            detections=dets,
            model_version=r["model_version"],
            config_version=r["config_version"],
            inference_ms=r["inference_ms"],
            created_at=r["created_at"],
        )
    st = db.query_stats()
    assert st["total_inspections"] == 10 and st["status_counts"]["ISSUE"] == 6 and st["status_counts"]["NO_ISSUE_FOUND"] == 4, (
        f"夹具分布校验失败: {st}"
    )
    return db


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db = build_fixture_db(Path(tmp) / "eval_fixture.db")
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
            reply_low = out["reply"].lower()

            # 严格校验：工具集合精确一致（无漏调、无多余乱调）
            tools_ok = set(called) == set(case["exact_tools"]) and len(called) == len(case["exact_tools"])
            all_ok = all(k.lower() in reply_low for k in case["all_kw"])
            any_ok = (not case["any_kw"]) or any(k.lower() in reply_low for k in case["any_kw"])
            forbid_ok = not any(k.lower() in reply_low for k in case["forbid_kw"])
            passed = tools_ok and all_ok and any_ok and forbid_ok

            by_cat.setdefault(case["cat"], []).append(passed)
            records.append({
                "id": case["id"],
                "cat": case["cat"],
                "passed": passed,
                "tools_ok": tools_ok,
                "content_ok": all_ok and any_ok and forbid_ok,
                "called_tools": called,
                "expected_tools": case["exact_tools"],
                "latency_s": dt,
                "question": case["q"],
                "reply": out["reply"],
            })
            mark = "PASS" if passed else "FAIL"
            print(f"[{case['id']}] {mark} ({dt:4.2f}s) | tools={called} (ok={tools_ok}) | content_ok={all_ok and any_ok and forbid_ok}")

        total_s = round(time.perf_counter() - t_all0, 2)
        total_pass = sum(1 for r in records if r["passed"])
        summary = {
            "scoring_mode": "strict_exact_tools_and_all_kw_no_hallucinated_json",
            "fixture_file": str(FIXTURE_PATH),
            "total": len(records),
            "passed": total_pass,
            "pass_rate": round(total_pass / len(records), 4),
            "strict_tool_routing_rate": round(sum(1 for r in records if r["tools_ok"]) / len(records), 4),
            "avg_latency_s": round(sum(r["latency_s"] for r in records) / len(records), 2),
            "total_s": total_s,
            "by_category": {k: {"passed": sum(v), "total": len(v)} for k, v in by_cat.items()},
            "details": records,
        }
        out_file = Path("benchmarks/results_agent_30q.json")
        out_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== 阶段 12：30 题严格回归测试汇总 ===")
        print(f"严格总通过率:     {total_pass}/{len(records)} ({summary['pass_rate']:.1%})")
        print(f"严格工具路由准确: {summary['strict_tool_routing_rate']:.1%}")
        print(f"平均单题耗时:     {summary['avg_latency_s']:.2f} s (总耗时 {total_s:.1f} s)")
        for cat, stat in summary["by_category"].items():
            print(f"  - {cat:<8s}: {stat['passed']}/{stat['total']}")


if __name__ == "__main__":
    main()
