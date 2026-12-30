"""
阶段 3 评测与错误案例分析脚本：
1. 对比 exp_512 与 exp_640 两组 30 轮模型的真实 Precision / Recall / mAP50 / 单图推理耗时；
2. 用最佳模型扫描验证集，挑出 5 张最具代表性的错检/漏检图片，拼成“左真值 vs 右预测”对比图保存到 data/stage3_errors/。
运行命令：.venv-train/bin/python training/evaluate.py
"""

from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO, settings

CLASS_NAMES = [
    "helmet", "gloves", "vest", "boots", "goggles", "Person",
    "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest",
]
FOCUS_CLASSES = ["no_helmet", "no_vest", "no_goggle"]


def evaluate_model(name: str, weight_path: Path, imgsz: int) -> dict:
    model = YOLO(str(weight_path))
    metrics = model.val(data="construction-ppe.yaml", imgsz=imgsz, batch=8, device=0, verbose=False)
    box = metrics.box
    per_cls = {}
    for cname in FOCUS_CLASSES:
        cid = CLASS_NAMES.index(cname)
        ap50 = float(box.ap50[cid]) if cid < len(box.ap50) else 0.0
        per_cls[cname] = ap50
    return {
        "name": name,
        "weight": weight_path,
        "imgsz": imgsz,
        "precision": float(box.mp),
        "recall": float(box.mr),
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "infer_ms": float(metrics.speed.get("inference", 0.0)),
        "per_cls": per_cls,
    }


def draw_gt_boxes(img: np.ndarray, lbl_path: Path) -> tuple[np.ndarray, int]:
    canvas = img.copy()
    h, w = canvas.shape[:2]
    lines = lbl_path.read_text(encoding="utf-8").strip().splitlines() if lbl_path.exists() else []
    for line in lines:
        parts = line.split()
        cid = int(parts[0])
        cx, cy, bw, bh = map(float, parts[1:5])
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        label = CLASS_NAMES[cid]
        color = (0, 0, 255) if label.startswith("no_") else (0, 200, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        cv2.putText(canvas, label, (x1, max(y1 - 5, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(canvas, f"Ground Truth ({len(lines)} boxes)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return canvas, len(lines)


def export_error_cases(weight_path: Path, imgsz: int, top_k: int = 5) -> None:
    val_img_dir = Path("datasets/construction-ppe/images/val")
    val_lbl_dir = Path("datasets/construction-ppe/labels/val")
    out_dir = Path("data/stage3_errors")
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weight_path))
    scored = []
    for img_path in sorted(val_img_dir.glob("*.jpg")):
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        gt_lines = lbl_path.read_text(encoding="utf-8").strip().splitlines() if lbl_path.exists() else []
        gt_violation_cnt = sum(1 for l in gt_lines if CLASS_NAMES[int(l.split()[0])].startswith("no_"))
        res = model.predict(source=str(img_path), imgsz=imgsz, conf=0.25, verbose=False)[0]
        pred_violation_cnt = sum(1 for b in res.boxes if res.names[int(b.cls[0])].startswith("no_"))
        diff = abs(gt_violation_cnt - pred_violation_cnt)
        # 优先挑有真实违规且数量偏差大的图，方便肉眼分析错漏检
        if gt_violation_cnt > 0 and diff > 0:
            scored.append((diff, gt_violation_cnt, pred_violation_cnt, img_path, lbl_path, res))

    scored.sort(key=lambda x: x[0], reverse=True)
    print(f"\n=== 导出 Top-{top_k} 错检/漏检对比图到 {out_dir} ===")
    for idx, (diff, gt_v, pred_v, img_path, lbl_path, res) in enumerate(scored[:top_k], start=1):
        raw = cv2.imread(str(img_path))
        left, _ = draw_gt_boxes(raw, lbl_path)
        right = res.plot()
        cv2.putText(right, f"Pred ({len(res.boxes)} boxes)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        side_by_side = np.hstack([left, right])
        save_path = out_dir / f"err_{idx}_{img_path.name}"
        cv2.imwrite(str(save_path), side_by_side)
        print(f"  [{idx}] {save_path} | 真实违规框={gt_v}, 预测违规框={pred_v}, 偏差={diff}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    settings.update({"datasets_dir": str(project_root / "datasets")})

    exps = [
        ("exp_512", Path("runs/detect/exp_512/weights/best.pt"), 512),
        ("exp_640", Path("runs/detect/exp_640/weights/best.pt"), 640),
    ]
    results = [evaluate_model(n, w, s) for n, w, s in exps if w.exists()]

    print("\n=== 阶段 3 消融实验真实对比表 (Construction-PPE val 200 张) ===")
    header = f"{'实验组':<10} {'imgsz':>5} {'Precision':>10} {'Recall':>8} {'mAP50':>8} {'mAP50-95':>10} {'GPU推理ms':>10} {'no_helmet':>10} {'no_vest':>9} {'no_goggle':>10}"
    print(header)
    print("-" * len(header))
    for r in results:
        pc = r["per_cls"]
        print(
            f"{r['name']:<10} {r['imgsz']:>5d} {r['precision']:>10.4f} {r['recall']:>8.4f} "
            f"{r['map50']:>8.4f} {r['map50_95']:>10.4f} {r['infer_ms']:>10.2f} "
            f"{pc['no_helmet']:>10.4f} {pc['no_vest']:>9.4f} {pc['no_goggle']:>10.4f}"
        )

    if results:
        best = max(results, key=lambda x: x["map50"])
        print(f"\n综合 mAP50 胜出模型: {best['name']} ({best['weight']}, mAP50={best['map50']:.4f})")
        export_error_cases(best["weight"], best["imgsz"], top_k=5)


if __name__ == "__main__":
    main()
