"""
阶段 9 / 阶段 10 核心 LangChain v1 Agent 模块：
- 使用标准 LangChain v1 API: init_chat_model + @tool + create_agent + ToolCallLimitMiddleware
- 支持 LangGraph SqliteSaver 多轮持久化会话记忆（重启服务不丢上下文）
- 支持 SSE 流式输出 stream_ask() 与 LLM 健康检查 check_llm_health()
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from app.db import InspectionDB
from app.rag.sop_store import SOPVectorStore

SYSTEM_PROMPT = """你是 VisionQA Copilot 工地安全巡检 AI 助手。请严格按以下规则调用工具并用简洁准确的中文作答：
1. 回答工地巡检数据和规范时只能基于工具返回的真实结果，回答用户前文提到的对话信息（如工区、姓名）可直接依据历史聊天记录，严禁编造数字、规范条款或不存在的 `.json` 文件名；仅在引用 `search_sop` 返回的真实 `.md` 规范时注明出处文件名。
2. 明确区分三类工地问题与工具：
   - 查某一条巡检记录编号（如 ID=1 / 第7号）-> 调用 get_inspection(inspection_id)。
   - 查数据库中已经发生的巡检总数、异常次数、异常率、某种违规发生了几次或排名 -> 调用 query_inspection_stats。
   - 查工地安全制度与操作规范（包括：安全帽、反光背心、国家标准、护目镜、手套/钻床、安全靴、叉车距离、REVIEW人工复核、扣分考核、升级红线、台账留存天数等）-> 必须直接调用 search_sop(query) 检索官方 SOP，绝不要当作无关问题拒答！
3. 复合问题必须【分两步串行调用】：当用户同时问“目前统计数据（如哪种违规最多/目前异常率/某违规有几次）”和“按规范怎么处理/是否超过红线/出处文件名”时，第 1 轮只调用 query_inspection_stats 获取真实统计；等拿到结果看清具体违规中文名（例如“未戴手套”）后，第 2 轮再把该具体名称传入 search_sop 检索规范原文，严禁第 1 轮在不知道统计结果前并行瞎猜 search_sop！最终回答必须同时包含真实统计数字与检索到的规范要点及 `.md` 文件名。
4. 允许基于本会话的历史对话上下文回答用户身份或前文提及的信息；仅当问题完全与工地安全及本会话无关（如天气、写编程代码、股票、菜谱等）时，才直接礼貌拒答：“该问题与工地安全巡检无关，我无法回答。”"""


def _extract_tool_trace(messages: list[Any]) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                trace.append({"name": tc.get("name"), "args": tc.get("args")})
    return trace


class VisionQACopilot:
    """封装 LangChain v1 create_agent、3 个业务工具、SqliteSaver 会话记忆与流式输出。"""

    def __init__(
        self,
        *,
        db: InspectionDB,
        sop_store: SOPVectorStore,
        llm_base_url: str = "http://127.0.0.1:8001/v1",
        llm_model: str = "visionqa-llm",
        checkpoint_db_path: str | Path | None = None,
    ) -> None:
        self.db = db
        self.sop_store = sop_store
        self.llm_base_url = llm_base_url.rstrip("/")
        self.llm_model = llm_model
        self.sop_store.load_or_build()

        self._locks_guard = threading.Lock()
        self._thread_locks: dict[str, threading.Lock] = {}
        self._ckpt_conn: sqlite3.Connection | None = None
        self.checkpointer = None
        if checkpoint_db_path is not None:
            ckpt_path = Path(checkpoint_db_path)
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            self._ckpt_conn = sqlite3.connect(str(ckpt_path), check_same_thread=False)
            self.checkpointer = SqliteSaver(self._ckpt_conn)

        self.model = init_chat_model(
            model=llm_model,
            model_provider="openai",
            base_url=self.llm_base_url,
            api_key="local-no-key",
            temperature=0.1,
            max_tokens=512,
            timeout=60,
        )
        self.tools = self._build_tools()
        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            middleware=[ToolCallLimitMiddleware(run_limit=3, exit_behavior="error")],
            checkpointer=self.checkpointer,
        )

    def check_llm_health(self, timeout_s: float = 1.5) -> bool:
        """快速探测本地 OpenAI 兼容推理服务是否在线（不消耗生成 token）。"""
        try:
            resp = httpx.get(f"{self.llm_base_url}/models", timeout=timeout_s)
            return resp.status_code == 200
        except Exception:
            return False

    def _build_tools(self) -> list[Any]:
        db = self.db
        sop = self.sop_store

        @tool
        def get_inspection(inspection_id: int) -> str:
            """根据巡检记录编号 inspection_id（正整数）查询单次工地图片检测详情，包含判定状态、原因和检测框。"""
            rec = db.get_inspection(int(inspection_id))
            if rec is None:
                return json.dumps({"found": False, "message": f"未找到编号为 {inspection_id} 的巡检记录"}, ensure_ascii=False)
            compact = {
                "found": True,
                "id": rec["id"],
                "created_at": rec["created_at"],
                "status": rec["status"],
                "reason": rec["reason"],
                "issues": rec["issues"],
                "inference_ms": rec["inference_ms"],
                "detection_count": len(rec["detections"]),
            }
            return json.dumps(compact, ensure_ascii=False)

        @tool
        def query_inspection_stats(
            start_date: str | None = None,
            end_date: str | None = None,
            issue_type: str | None = None,
        ) -> str:
            """用 SQLite 精确统计工地已发生的巡检总数、异常率、各违规类型次数及排名。仅用于查询历史检测数据，不用于查安全制度。"""
            stats = db.query_stats(start_date=start_date, end_date=end_date, issue_type=issue_type)
            if issue_type:
                if stats["issue_breakdown"]:
                    it = stats["issue_breakdown"][0]
                    return json.dumps(
                        {
                            "filtered_issue_type": it["type"],
                            "label_zh": it["label_zh"],
                            "affected_inspections": it["affected_inspections"],
                            "total_instances": it["total_instances"],
                            "summary": f"{it['label_zh']}({it['type']})共涉及 {it['affected_inspections']} 次检查，累计 {it['total_instances']} 处异常。",
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "filtered_issue_type": issue_type,
                        "affected_inspections": 0,
                        "total_instances": 0,
                        "summary": f"{issue_type} 在指定范围内共涉及 0 次检查，累计 0 处异常。",
                    },
                    ensure_ascii=False,
                )
            top = stats["issue_breakdown"][0] if stats["issue_breakdown"] else None
            if top:
                stats["top_issue_summary"] = (
                    f"排名第一的违规是 {top['label_zh']}({top['type']})，"
                    f"涉及 {top['affected_inspections']} 次检查，共 {top['total_instances']} 处。"
                )
            return json.dumps(stats, ensure_ascii=False)

        @tool
        def search_sop(query: str) -> str:
            """检索中文工地安全 SOP 制度规范（安全帽/反光背心国标与夜间时段/护目镜/手套与钻床/安全靴/叉车距离/REVIEW人工复核/扣分与升级红线/台账留存天数）。"""
            res = sop.search(query, top_k=3, min_score=0.45)
            return json.dumps(res, ensure_ascii=False)

        return [get_inspection, query_inspection_stats, search_sop]

    def _run_config(self, thread_id: str) -> dict[str, Any]:
        cfg: dict[str, Any] = {"recursion_limit": 10}
        if self.checkpointer is not None:
            cfg["configurable"] = {"thread_id": thread_id}
        return cfg

    def _get_thread_lock(self, thread_id: str) -> threading.Lock:
        """按 thread_id 细粒度加锁，只串行化同一会话，避免阻塞其他并发用户。"""
        with self._locks_guard:
            lock = self._thread_locks.get(thread_id)
            if lock is None:
                lock = threading.Lock()
                self._thread_locks[thread_id] = lock
            return lock

    def ask(self, question: str, thread_id: str = "default") -> dict[str, Any]:
        """同步执行一轮 Agent 问答，返回最终回复与本轮触发的工具调用轨迹。"""
        with self._get_thread_lock(thread_id):
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=question)]},
                config=self._run_config(thread_id),
            )
        messages = result.get("messages", [])
        last_human_idx = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
        turn_msgs = messages[last_human_idx:]
        reply = ""
        for m in reversed(turn_msgs):
            if isinstance(m, AIMessage) and m.content:
                reply = m.content if isinstance(m.content, str) else str(m.content)
                break
        return {
            "thread_id": thread_id,
            "reply": reply,
            "tool_calls": _extract_tool_trace(turn_msgs),
        }

    def stream_ask(self, question: str, thread_id: str = "default") -> Iterator[dict[str, Any]]:
        """流式执行一轮 Agent 问答，按顺序产出 tool / token / done / error 事件供 SSE 推送。"""
        announced_tools: set[str] = set()
        try:
            with self._get_thread_lock(thread_id):
                for chunk, _meta in self.agent.stream(
                    {"messages": [HumanMessage(content=question)]},
                    config=self._run_config(thread_id),
                    stream_mode="messages",
                ):
                    if isinstance(chunk, AIMessageChunk):
                        for tc in getattr(chunk, "tool_call_chunks", None) or []:
                            tname = tc.get("name")
                            if tname and tname not in announced_tools:
                                announced_tools.add(tname)
                                yield {"type": "tool", "name": tname}
                        if chunk.content:
                            text = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
                            if text:
                                yield {"type": "token", "content": text}
            yield {"type": "done", "thread_id": thread_id}
        except Exception as exc:
            yield {
                "type": "error",
                "message": f"大模型助手暂时不可用（{type(exc).__name__}），左侧视觉检测与统计不受影响。",
            }

    def close(self) -> None:
        if self._ckpt_conn is not None:
            self._ckpt_conn.close()
            self._ckpt_conn = None
