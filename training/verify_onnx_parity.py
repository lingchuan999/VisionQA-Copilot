"""
阶段 4 一致性校验脚本：对比 PyTorch (.pt) 与纯 CPU ONNX Runtime (.onnx) 在 20 张验证集图上的输出差异。
运行分两步（由不同虚拟环境分别运行，互不污染）：
  1) .venv-train/bin/python training/verify_onnx_parity.py --mode pt
  2) .venv-app/bin/python   training/verify_onnx_parity.py --mode onnx
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PT_DUMP_PATH = Path("data/stage4_pt_ref.json")
VAL_IMG_DIR = Path("datasets/construction-ppe/images/val")
NUM_IMAGES = 20
CONF_THRES = 0.25
IOU_THRES = 0.45


def box_iou(a: dict, b: dict) -> float:
    ix1, iy1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"])
    ix2, iy2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a["x2"] - a["x1"]) * max(0.0, a["y2"] - a["y1"])
    area_b = max(0.0, b["x2"] - b["x1"]) * max(0.0, b["y2"] - b["y1"])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def run_pt_reference() -> None:
    from ultralytics import YOLO

    model = YOLO("runs/detect/exp_640/weights/best.pt")
    imgs = sorted(VAL_IMG_DIR.glob("*.jpg"))[:NUM_IMAGES]
    ref: dict[str, list[dict]] = {}
    for p in imgs:
        r = model.predict(source=str(p), imgsz=640, rect=False, conf=CONF_THRES, iou=IOU_THRES, verbose=False)[0]
        items = []
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            cid = int(b.cls[0])
            items.append({
                "class_id": cid,
                "class_name": r.names[cid],
                "confidence": round(float(b.conf[0]), 4),
                "x1": round(x1, 2), "y1": round(y1, 2), "x2": round(x2, 2), "y2": round(y2, 2),
            })
        ref[p.name] = items
    PT_DUMP_PATH.parent.mkdir(parents=True, exist_ok=True)
    PT_DUMP_PATH.write_text(json.dumps(ref, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PT] 已生成 {len(ref)} 张验证图的 PyTorch 基准结果 -> {PT_DUMP_PATH}")


def run_onnx_compare() -> None:
    from app.vision.detector import ONNXVisionDetector

    ref = json.loads(PT_DUMP_PATH.read_text(encoding="utf-8"))
    detector = ONNXVisionDetector()

    total_pt, total_onnx, matched, exact_count_imgs, same_violation_imgs = 0, 0, 0, 0, 0
    latencies: list[float] = []

    for name, pt_boxes in ref.items():
        img = cv2.imread(str(VAL_IMG_DIR / name))
        onnx_dets, ms = detector.predict(img, conf_thres=CONF_THRES, iou_thres=IOU_THRES)
        onnx_boxes = [d.to_dict() for d in onnx_dets]
        latencies.append(ms)
        total_onnx += len(onnx_boxes)

        if len(pt_boxes) == len(onnx_boxes):
            exact_count_imgs += 1

        pt_has_issue = any(b["class_name"].startswith("no_") for b in pt_boxes)
        onnx_has_issue = any(b["class_name"].startswith("no_") for b in onnx_boxes)
        if pt_has_issue == onnx_has_issue:
            same_violation_imgs += 1

        used = set()
        for pb in pt_boxes:
            total_pt += 1
            best_iou, best_j = 0.0, -1
            for j, ob in enumerate(onnx_boxes):
                if j in used or ob["class_id"] != pb["class_id"]:
                    continue
                iou = box_iou(pb, ob)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_iou >= 0.90 and best_j >= 0:
                matched += 1
                used.add(best_j)

    # 跳过第 1 张冷启动热身时间统计平均耗时
    avg_ms = sum(latencies[1:]) / max(1, len(latencies) - 1)
    print("\n=== 阶段 4：PyTorch (.pt) vs CPU ONNX Runtime (.onnx) 20 图一致性校验 ===")
    print(f"检验图片数:              {len(ref)} 张")
    print(f"框数量完全一致图片:      {exact_count_imgs}/{len(ref)} 张")
    print(f"违规结论完全一致图:      {same_violation_imgs}/{len(ref)} 张 ({same_violation_imgs/len(ref):.1%})")
    print(f"高重合框匹配(IoU>=0.90): {matched}/{total_pt} ({matched/max(1,total_pt):.2%})")
    print(f"PT 未匹配框 / ONNX 多余框: {total_pt - matched} / {total_onnx - matched}")
    print(f"CPU 单图平均推理耗时:    {avg_ms:.2f} ms (首张冷启动: {latencies[0]:.2f} ms, GPU 显存占用: 0 MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pt", "onnx"], required=True)
    args = parser.parse_args()
    if args.mode == "pt":
        run_pt_reference()
    else:
        run_onnx_compare()


if __name__ == "__main__":
    main()
