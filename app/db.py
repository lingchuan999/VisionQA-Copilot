"""
阶段 5 SQLite 业务数据库模块：
维护两张核心表（一对多关系 + 外键级联 + 同一事务写入 + request_id 防重复提交）：
  1. inspections：每次图片检测一行记录（含三态判定 status 与 issues_json）
  2. detections ：每个检测框一行记录（外键关联 inspection_id）
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from app.rules.ppe import RuleDecision
from app.vision.detector import Detection

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS inspections (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id     TEXT    UNIQUE NOT NULL,
    profile_id     TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    image_path     TEXT    NOT NULL,
    status         TEXT    NOT NULL CHECK (status IN ('ISSUE', 'NO_ISSUE_FOUND', 'REVIEW')),
    reason         TEXT    NOT NULL,
    issues_json    TEXT    NOT NULL,
    model_version  TEXT    NOT NULL,
    config_version TEXT    NOT NULL,
    inference_ms   REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL,
    class_id      INTEGER NOT NULL,
    class_name    TEXT    NOT NULL,
    confidence    REAL    NOT NULL,
    x1            REAL    NOT NULL,
    y1            REAL    NOT NULL,
    x2            REAL    NOT NULL,
    y2            REAL    NOT NULL,
    FOREIGN KEY (inspection_id) REFERENCES inspections(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_inspections_created_at ON inspections(created_at);
CREATE INDEX IF NOT EXISTS idx_inspections_status     ON inspections(status);
CREATE INDEX IF NOT EXISTS idx_detections_insp_id     ON detections(inspection_id);
"""


class InspectionDB:
    """轻量级 SQLite 业务数据访问层（所有 SQL 均使用参数化占位符防止注入）。"""

    def __init__(self, db_path: str | Path = "data/visionqa.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def save_inspection(
        self,
        *,
        request_id: str,
        profile_id: str,
        image_path: str,
        decision: RuleDecision,
        detections: list[Detection],
        model_version: str,
        config_version: str,
        inference_ms: float,
        created_at: str | None = None,
    ) -> tuple[int, bool]:
        """同一事务写入 inspections 与 detections；若 request_id 已存在则幂等返回原记录 ID。"""
        ts = created_at or datetime.now().isoformat(timespec="seconds")
        issues_str = json.dumps(decision.issues, ensure_ascii=False)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id FROM inspections WHERE request_id = ?", (request_id,)
            ).fetchone()
            if existing is not None:
                return int(existing["id"]), False

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO inspections (
                    request_id, profile_id, created_at, image_path,
                    status, reason, issues_json, model_version, config_version, inference_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id, profile_id, ts, image_path,
                    decision.status, decision.reason, issues_str,
                    model_version, config_version, inference_ms,
                ),
            )
            if cur.rowcount == 0:
                existing = conn.execute(
                    "SELECT id FROM inspections WHERE request_id = ?", (request_id,)
                ).fetchone()
                return int(existing["id"]), False
            insp_id = int(cur.lastrowid)

            if detections:
                conn.executemany(
                    """
                    INSERT INTO detections (
                        inspection_id, class_id, class_name, confidence, x1, y1, x2, y2
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (insp_id, d.class_id, d.class_name, round(d.confidence, 4), d.x1, d.y1, d.x2, d.y2)
                        for d in detections
                    ],
                )
        return insp_id, True

    def get_inspection(self, inspection_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
            if row is None:
                return None
            det_rows = conn.execute(
                "SELECT id, class_id, class_name, confidence, x1, y1, x2, y2 "
                "FROM detections WHERE inspection_id = ? ORDER BY confidence DESC",
                (inspection_id,),
            ).fetchall()
        result = dict(row)
        result["issues"] = json.loads(result.pop("issues_json"))
        result["detections"] = [dict(r) for r in det_rows]
        return result

    def list_inspections(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, request_id, profile_id, created_at, image_path, status, reason, "
                "issues_json, inference_ms FROM inspections ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            item["issues"] = json.loads(item.pop("issues_json"))
            out.append(item)
        return out

    def query_stats(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
        issue_type: str | None = None,
    ) -> dict[str, Any]:
        """统计指定日期区间内的检查总次数、三态分布，以及按异常类型汇总的异常项分布。"""
        where = []
        params: list[Any] = []
        if start_date:
            where.append("substr(created_at, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            where.append("substr(created_at, 1, 10) <= ?")
            params.append(end_date)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""

        with self._connect() as conn:
            status_rows = conn.execute(
                f"SELECT status, COUNT(*) AS cnt FROM inspections {where_sql} GROUP BY status",
                params,
            ).fetchall()
            issue_rows = conn.execute(
                f"SELECT status, issues_json FROM inspections {where_sql}",
                params,
            ).fetchall()

        status_counts = {"ISSUE": 0, "NO_ISSUE_FOUND": 0, "REVIEW": 0}
        for r in status_rows:
            status_counts[r["status"]] = int(r["cnt"])
        total_inspections = sum(status_counts.values())

        # 兼容中文别名输入（如 "未戴安全帽" -> "no_helmet"），避免小模型传中文查空
        zh_to_en = {
            "未戴安全帽": "no_helmet", "安全帽": "no_helmet",
            "未穿反光衣": "no_vest", "反光衣": "no_vest", "反光背心": "no_vest",
            "未戴护目镜": "no_goggle", "护目镜": "no_goggle",
            "未戴手套": "no_gloves", "手套": "no_gloves",
            "未穿安全靴": "no_boots", "安全靴": "no_boots",
        }
        norm_issue_type = zh_to_en.get(issue_type.strip(), issue_type.strip()) if issue_type else None

        # 明确区分：异常图片数 (affected_inspections) vs 异常框累计次数 (total_instances)
        by_issue_type: dict[str, dict[str, Any]] = {}
        for r in issue_rows:
            if r["status"] != "ISSUE":
                continue
            for it in json.loads(r["issues_json"]):
                t = it["type"]
                if norm_issue_type and t != norm_issue_type:
                    continue
                bucket = by_issue_type.setdefault(
                    t,
                    {"type": t, "label_zh": it.get("label_zh", t), "affected_inspections": 0, "total_instances": 0},
                )
                bucket["affected_inspections"] += 1
                bucket["total_instances"] += int(it.get("count", 1))

        ranked = sorted(by_issue_type.values(), key=lambda x: (-x["affected_inspections"], -x["total_instances"]))
        return {
            "date_range": {"start_date": start_date, "end_date": end_date},
            "total_inspections": total_inspections,
            "status_counts": status_counts,
            "issue_rate": round(status_counts["ISSUE"] / total_inspections, 4) if total_inspections else 0.0,
            "issue_breakdown": ranked,
        }
