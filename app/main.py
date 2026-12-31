"""
阶段 10 FastAPI 完整后端服务（里程碑 2：视觉检测 + SQLite + LangChain v1 流式问答 + 离线降级）。
启动命令：.venv-app/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.agent.copilot import VisionQACopilot
from app.config import AppSettings, get_settings
from app.db import InspectionDB
from app.rag.sop_store import SOPVectorStore
from app.rules.ppe import evaluate_ppe_rules, load_profile_config
from app.vision.detector import Detection, ONNXVisionDetector

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 单图限制 10MB


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="default", min_length=1, max_length=64)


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

    # RAG / Agent 初始化失败（如完全断网且无 BGE 缓存）不得拖垮左侧纯 CPU 视觉检测主服务
    copilot: VisionQACopilot | None = None
    copilot_init_error: str | None = None
    try:
        sop_store = SOPVectorStore(
            knowledge_dir=cfg_settings.knowledge_dir,
            index_dir=cfg_settings.faiss_index_dir,
        )
        copilot = VisionQACopilot(
            db=db,
            sop_store=sop_store,
            llm_base_url=cfg_settings.llm_base_url,
            llm_model=cfg_settings.llm_model,
            checkpoint_db_path=cfg_settings.checkpoint_db_path,
        )
    except Exception as exc:
        copilot_init_error = f"{type(exc).__name__}: {exc}"

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if copilot is not None:
            copilot.close()

    app = FastAPI(title="VisionQA Copilot", version="1.0.0", lifespan=lifespan)
    app.mount("/uploads", StaticFiles(directory=str(cfg_settings.upload_dir)), name="uploads")

    web_dir = Path("web")
    if web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(web_dir / "index.html")

    @app.get("/health")
    def health() -> dict[str, Any]:
        rag_ok = copilot is not None
        llm_ok = copilot.check_llm_health() if copilot is not None else False
        all_ok = rag_ok and llm_ok
        if all_ok:
            msg = "全链路正常"
        elif not rag_ok:
            msg = f"RAG/助手未就绪（{copilot_init_error}），已降级：左侧视觉检测与统计 100% 可用"
        else:
            msg = "本地大模型离线，已优雅降级：左侧视觉检测与统计 100% 可用"
        return {
            "status": "ok" if all_ok else "degraded",
            "vision_ready": True,
            "rag_ready": rag_ok,
            "llm_ready": llm_ok,
            "profile_id": profile_cfg["profile_id"],
            "model_version": detector.model_version,
            "llm_model": cfg_settings.llm_model,
            "message": msg,
        }

    def _process_image_sync(raw_bytes: bytes, req_id: str, captured_at: str | None = None) -> dict[str, Any]:
        """同步执行解码、CPU ONNX 推理、画框落盘与 SQLite 入库，交由线程池避免阻塞事件循环。"""
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr_img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            raise HTTPException(status_code=400, detail="无法解码为有效图片，请检查文件内容")

        dets, infer_ms = detector.predict(
            bgr_img,
            conf_thres=float(profile_cfg["model"]["conf_thres"]),
            iou_thres=float(profile_cfg["model"]["iou_thres"]),
        )
        decision = evaluate_ppe_rules(dets, profile_cfg)

        # 文件名强制由服务端 UUID 生成，杜绝 request_id 路径遍历或覆盖历史图片
        annotated_name = f"ann_{uuid.uuid4().hex}.jpg"
        annotated_path = cfg_settings.upload_dir / annotated_name
        if not cv2.imwrite(str(annotated_path), draw_detections(bgr_img, dets)):
            raise HTTPException(status_code=500, detail="标注结果图保存失败")

        try:
            insp_id, created = db.save_inspection(
                request_id=req_id,
                profile_id=profile_cfg["profile_id"],
                image_path=f"/uploads/{annotated_name}",
                decision=decision,
                detections=dets,
                model_version=detector.model_version,
                config_version=str(profile_cfg["config_version"]),
                inference_ms=infer_ms,
                created_at=(captured_at or "").strip() or None,
            )
        except Exception:
            annotated_path.unlink(missing_ok=True)
            raise
        if not created and annotated_path.exists():
            annotated_path.unlink(missing_ok=True)
        record = db.get_inspection(insp_id)
        return {"created": created, "inspection": record}

    @app.post("/api/inspections")
    async def create_inspection(
        file: UploadFile = File(...),
        request_id: str | None = Form(default=None),
        captured_at: str | None = Form(default=None),
    ) -> dict[str, Any]:
        ext = Path(file.filename or "").suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise HTTPException(status_code=400, detail=f"仅支持图片格式 {sorted(ALLOWED_EXTS)}，收到: {ext or '未知'}")

        raw_bytes = await file.read()
        if not raw_bytes or len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="图片为空或超过 10MB 大小限制")

        norm_captured_at: str | None = None
        if captured_at and captured_at.strip():
            try:
                norm_captured_at = datetime.fromisoformat(captured_at.strip()).isoformat(timespec="seconds")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="captured_at 必须为合法 ISO-8601 时间格式") from exc

        req_id = (request_id or "").strip() or uuid.uuid4().hex
        return await run_in_threadpool(_process_image_sync, raw_bytes, req_id, norm_captured_at)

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
    def chat(req: ChatRequest) -> dict[str, Any]:
        if copilot is None:
            raise HTTPException(status_code=503, detail=f"RAG/助手未就绪（{copilot_init_error}），左侧视觉检测仍可正常使用。")
        if not copilot.check_llm_health():
            raise HTTPException(
                status_code=503,
                detail="本地大模型服务未启动（127.0.0.1:8001），左侧视觉检测与统计仍可正常使用。",
            )
        try:
            return copilot.ask(req.message.strip(), thread_id=req.thread_id)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"大模型问答异常（{type(exc).__name__}）") from exc

    @app.post("/api/chat/stream")
    def chat_stream(req: ChatRequest) -> StreamingResponse:
        if copilot is None:
            raise HTTPException(status_code=503, detail=f"RAG/助手未就绪（{copilot_init_error}），左侧视觉检测仍可正常使用。")
        if not copilot.check_llm_health():
            raise HTTPException(
                status_code=503,
                detail="本地大模型服务未启动（127.0.0.1:8001），左侧视觉检测与统计仍可正常使用。",
            )

        def event_gen():
            for ev in copilot.stream_ask(req.message.strip(), thread_id=req.thread_id):
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()
