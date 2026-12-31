"""
阶段 4 核心视觉推理引擎：基于纯 CPU ONNX Runtime 实现 YOLO11n 的
Letterbox 预处理 -> NCHW 张量推理 -> [1, 4+nc, 8400] 解码 -> 按类别 NMS 去重 -> 坐标还原。
全程 0 MB GPU 显存占用，把 6GB 显卡完整留给本地大模型。
（已结合 Codex CLI 交叉审查意见完成半像素对齐、输入校验、元数据一致性与无效框过滤加固）
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


@dataclass
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict:
        return asdict(self)


def letterbox(
    image: np.ndarray,
    new_shape: int = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
    """保持原图宽高比缩放到目标尺寸，四周用灰色 (114,114,114) 补齐，返回实际缩放比与整数补边量。"""
    h, w = image.shape[:2]
    ratio = min(new_shape / h, new_shape / w)
    new_unpad_w = max(1, int(round(w * ratio)))
    new_unpad_h = max(1, int(round(h * ratio)))

    dw = (new_shape - new_unpad_w) / 2.0
    dh = (new_shape - new_unpad_h) / 2.0

    if (w, h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    # 返回实际缩放比例 (scale_x, scale_y) 与实际整数补边 (left, top)，消除坐标还原半像素偏移
    return padded, (new_unpad_w / w, new_unpad_h / h), (left, top)


class ONNXVisionDetector:
    """纯 CPU ONNX Runtime 目标检测器。"""

    def __init__(
        self,
        onnx_path: str | Path = "models/vision/ppe_yolo11n_640.onnx",
        meta_path: str | Path = "models/vision/ppe_yolo11n_640.meta.json",
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path)
        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))

        self.model_version: str = meta["model_version"]
        self.imgsz: int = int(meta["imgsz"])
        self.class_names: list[str] = list(meta["class_names"])

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        in_meta = self.session.get_inputs()[0]
        out_meta = self.session.get_outputs()[0]
        self.input_name = in_meta.name
        self.output_name = out_meta.name
        self._validate_model_metadata(in_meta.shape, out_meta.shape)

    def _validate_model_metadata(self, in_shape: list, out_shape: list) -> None:
        """启动时校验 ONNX 输入/输出张量形状与元数据一致，防止错配模型静默上线。"""
        if len(in_shape) == 4 and isinstance(in_shape[2], int) and isinstance(in_shape[3], int):
            if in_shape[2] != self.imgsz or in_shape[3] != self.imgsz:
                raise ValueError(f"ONNX 输入尺寸 {in_shape[2]}x{in_shape[3]} 与元数据 imgsz={self.imgsz} 不一致")
        expected_channels = 4 + len(self.class_names)
        if len(out_shape) == 3 and isinstance(out_shape[1], int) and out_shape[1] != expected_channels:
            raise ValueError(f"ONNX 输出通道数 {out_shape[1]} 与 4+类别数({expected_channels}) 不一致")

    def _preprocess(self, bgr_img: np.ndarray) -> tuple[np.ndarray, tuple[float, float], tuple[int, int]]:
        padded, scale_xy, pad_xy = letterbox(bgr_img, new_shape=self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        # HWC -> CHW，归一化到 [0, 1]，再增加 batch 维度成 NCHW = (1, 3, 640, 640)
        chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
        nchw = np.expand_dims(chw, axis=0)
        return np.ascontiguousarray(nchw), scale_xy, pad_xy

    def _postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        scale_xy: tuple[float, float],
        pad_xy: tuple[int, int],
        conf_thres: float,
        iou_thres: float,
    ) -> list[Detection]:
        # YOLO11 ONNX 输出形状为 [1, 4 + nc, 8400]，先转成 [8400, 4 + nc]
        preds = raw_output[0].T
        boxes_xywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(preds)), class_ids]

        mask = confidences >= conf_thres
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        # 中心点 (cx, cy, w, h) -> 左上角/右下角 (x1, y1, x2, y2)
        x1 = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0
        y1 = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0
        x2 = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0
        y2 = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0

        # 按类别偏移坐标后再做 NMS；NMS 阈值略减 1e-6，防止刚好等于 conf_thres (如 0.25) 的边界框被 OpenCV 严格大于过滤掉
        max_wh = 7680.0
        offsets = class_ids.astype(np.float32) * max_wh
        nms_boxes = np.stack([x1 + offsets, y1 + offsets, x2 - x1, y2 - y1], axis=1).tolist()
        nms_score_thres = max(0.0, conf_thres - 1e-6)
        indices = cv2.dnn.NMSBoxes(nms_boxes, confidences.tolist(), nms_score_thres, iou_thres)
        if len(indices) == 0:
            return []

        orig_h, orig_w = orig_shape
        scale_x, scale_y = scale_xy
        pad_x, pad_y = pad_xy
        detections: list[Detection] = []
        for idx in np.asarray(indices).reshape(-1):
            bx1 = float(np.clip((x1[idx] - pad_x) / scale_x, 0.0, orig_w))
            by1 = float(np.clip((y1[idx] - pad_y) / scale_y, 0.0, orig_h))
            bx2 = float(np.clip((x2[idx] - pad_x) / scale_x, 0.0, orig_w))
            by2 = float(np.clip((y2[idx] - pad_y) / scale_y, 0.0, orig_h))
            if bx2 <= bx1 or by2 <= by1:
                continue  # 过滤裁剪后零面积无效框
            cid = int(class_ids[idx])
            detections.append(
                Detection(
                    class_id=cid,
                    class_name=self.class_names[cid],
                    confidence=float(confidences[idx]),
                    x1=round(bx1, 2),
                    y1=round(by1, 2),
                    x2=round(bx2, 2),
                    y2=round(by2, 2),
                )
            )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    def predict(
        self,
        bgr_img: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
    ) -> tuple[list[Detection], float]:
        """对单张 BGR 图片执行端到端 CPU 推理，返回 (检测框列表, 端到端耗时ms)。"""
        if bgr_img is None or not isinstance(bgr_img, np.ndarray) or bgr_img.ndim != 3 or bgr_img.shape[2] != 3:
            raise ValueError("输入图像必须为非空 3 通道 BGR numpy 数组")
        if bgr_img.shape[0] <= 0 or bgr_img.shape[1] <= 0:
            raise ValueError("输入图像宽高必须大于 0")
        if not (0.0 <= conf_thres <= 1.0 and 0.0 <= iou_thres <= 1.0):
            raise ValueError("conf_thres 与 iou_thres 必须在 [0.0, 1.0] 范围内")

        t0 = time.perf_counter()
        blob, scale_xy, pad_xy = self._preprocess(bgr_img)
        raw_out = self.session.run([self.output_name], {self.input_name: blob})[0]
        dets = self._postprocess(raw_out, bgr_img.shape[:2], scale_xy, pad_xy, conf_thres, iou_thres)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return dets, round(elapsed_ms, 2)
