"""
阶段 6 FastAPI 后端服务（里程碑 1：视觉检测、三态判定、SQLite 落库与统计 API）。
启动命令：.venv-app/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import AppSettings, get_settings
from app.db import InspectionDB
from app.rules.ppe import evaluate_ppe_rules, load_profile_config
from app.vision.detector import Detection, ONNXVisionDetector

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 单图限制 10MB


def draw_detections(bgr_img: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """在图片上画出检测框（违规类红色、正常类绿色），供网页直接展示。"""
    canvas = bgr_img.copy()
    for d in detections:
        color = (0, 0, 230) if d.class_name.startswith("no_") else (0, 185, 0)
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(canvas, p1, p2, color, 2)
        text = f"{d.class_name} {d.confidence:.2f}"
        cv2.putText(canvas, text, (p1[0], max(p1[1] - 6, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    return canvas


def create_app(settings: AppSettings | None = None) -> FastAPI:
    cfg_settings = settings or get_settings()
    profile_cfg = load_profile_config(cfg_settings.profile_config)
    cfg_settings.upload_dir.mkdir(parents=True, exist_ok=True)

    detector = ONNXVisionDetector(profile_cfg["model"]["onnx_path"], profile_cfg["model"]["meta_path"])
    db = InspectionDB(cfg_settings.db_path)

    app = FastAPI(title="VisionQA Copilot", version="0.6.0")
    app.mount("/uploads", StaticFiles(directory=str(cfg_settings.upload_dir)), name="uploads")

    web_dir = Path("web")
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        # 阶段 7~10 接入本地大模型前，llm_ready=False -> 处于 degraded 降级态，但视觉主链路 100% 可用
        return {
            "status": "degraded",
            "vision_ready": True,
            "llm_ready": False,
            "profile_id": profile_cfg["profile_id"],
            "model_version": detector.model_version,
            "message": "视觉检测与 SQLite 统计正常可用；本地大模型助手将在阶段 7-10 接入",
        }

    @app.post("/api/inspections")
    async def create_inspection(
        file: UploadFile = File(...),
        request_id: str | None = Form(default=None),
    ) -> dict[str, Any]:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"仅支持图片格式 {sorted(ALLOWED_EXTS)}，收到: {ext or '未知'}")

        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="图片为空或超过 10MB 大小限制")

        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            raise HTTPException(status_code=400, detail="无法解码为有效图片，请检查文件内容")

        req_id = (request_id or "").strip() or uuid.uuid4().hex
        dets, infer_ms = detector.predict(
            bgr_img,
            conf_thres=float(profile_cfg["model"]["conf_thres"]),
            iou_thres=float(profile_cfg["model"]["iou_thres"]),
        )
        decision = evaluate_ppe_rules(dets, profile_cfg)

        annotated_name = f"ann_{req_id}.jpg"
        annotated_path = cfg_settings.upload_dir / annotated_name
        cv2.imwrite(str(annotated_path), draw_detections(bgr_img, dets))

        insp_id, created = db.save_inspection(
            request_id=req_id,
            profile_id=profile_cfg["profile_id"],
            image_path=f"/uploads/{annotated_name}",
            decision=decision,
            detections=dets,
            model_version=detector.model_version,
            config_version=str(profile_cfg["config_version"]),
            inference_ms=infer_ms,
        )
        record = db.get_inspection(insp_id)
        return {"created": created, "inspection": record}

    @app.get("/api/inspections")
    def list_inspections(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
        return {"items": db.list_inspections(limit=limit)}

    @app.get("/api/inspections/{inspection_id}")
    def get_inspection(inspection_id: int) -> dict[str, Any]:
        record = db.get_inspection(inspection_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"未找到编号为 {inspection_id} 的巡检记录")
        return record

    @app.get("/api/stats")
    def get_stats(
        start_date: str | None = Query(default=None),
        end_date: str | None = Query(default=None),
        issue_type: str | None = Query(default=None),
    ) -> dict[str, Any]:
        return db.query_stats(start_date=start_date, end_date=end_date, issue_type=issue_type)

    @app.post("/api/chat")
    def chat_placeholder() -> dict[str, Any]:
        return {
            "status": "not_ready",
            "reply": "右侧本地大模型 + LangChain v1 问答助手将在阶段 7～10 接入。当前左侧视觉上传检测与数据库统计已可完整使用！",
        }

    return app


app = create_app()
