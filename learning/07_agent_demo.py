"""
阶段 9 LangChain v1 Agent 联调脚本：
连接本地 llama-server (http://127.0.0.1:8001/v1) + SQLite (10 条实跑记录) + 中文 FAISS SOP 知识库，
验证：1) 单工具查单条记录；2) 双工具跨 SQL + RAG 联动；3) 超纲问题安全拒答。
运行命令：.venv-app/bin/python learning/07_agent_demo.py
"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.copilot import VisionQACopilot
from app.db import InspectionDB
from app.rag.sop_store import SOPVectorStore

DEMO_QUESTIONS = [
    "帮我查一下 ID 为 1 的巡检记录详情，它是什么状态？",
    "统计一下目前数据库里哪种安全违规出现次数最多？按工地规范应该怎么处理？",
    "今天北京的天气怎么样？适合穿什么衣服？",
]


def main() -> None:
    db = InspectionDB("data/stage5_demo.db")
    sop = SOPVectorStore()
    copilot = VisionQACopilot(db=db, sop_store=sop)

    for idx, q in enumerate(DEMO_QUESTIONS, start=1):
        print(f"\n================ 测试题 {idx} ================")
        print(f"用户提问: {q}")
        out = copilot.ask(q)
        print(f"触发工具: {json.dumps(out['tool_calls'], ensure_ascii=False)}")
        print(f"助手回答:\n{out['reply']}")


if __name__ == "__main__":
    main()
