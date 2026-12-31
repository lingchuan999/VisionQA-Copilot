"""
阶段 5 串联演练脚本：用纯 CPU ONNX 检测 10 张工地验证图 -> 过 PPE 三态规则 -> 写入 SQLite -> SQL 统计查询。
运行命令：.venv-app/bin/python learning/04_sqlite_demo.py
"""

import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import InspectionDB
from app.rules.ppe import evaluate_ppe_rules, load_profile_config
from app.vision.detector import ONNXVisionDetector

# 【动手小练习修改处】：把入库图片数量从 10 改成 20，再运行一次，看 SQL 统计里的异常排名怎么变化？
NUM_DEMO_IMAGES = 10


def main() -> None:
    cfg = load_profile_config("configs/ppe.yaml")
    detector = ONNXVisionDetector(cfg["model"]["onnx_path"], cfg["model"]["meta_path"])

    demo_db_path = Path("data/stage5_demo.db")
    if demo_db_path.exists():
        demo_db_path.unlink()
    db = InspectionDB(demo_db_path)

    val_imgs = sorted(Path("datasets/construction-ppe/images/val").glob("*.jpg"))[:NUM_DEMO_IMAGES]
    print(f"开始对 {len(val_imgs)} 张验证集图执行 [ONNX 推理 -> 三态规则 -> SQLite 落库]:\n")

    first_req_id = ""
    for idx, img_path in enumerate(val_imgs, start=1):
        img = cv2.imread(str(img_path))
        dets, ms = detector.predict(img, conf_thres=cfg["model"]["conf_thres"], iou_thres=cfg["model"]["iou_thres"])
        decision = evaluate_ppe_rules(dets, cfg)
        req_id = f"demo-{img_path.stem}"
        if idx == 1:
            first_req_id = req_id

        insp_id, created = db.save_inspection(
            request_id=req_id,
            profile_id=cfg["profile_id"],
            image_path=str(img_path),
            decision=decision,
            detections=dets,
            model_version=detector.model_version,
            config_version=cfg["config_version"],
            inference_ms=ms,
        )
        print(f"  [{idx:2d}] id={insp_id} | {decision.status:<14s} | 框={len(dets):2d} | {ms:5.1f}ms | {decision.reason}")

    # 验证 request_id 防重复提交（幂等性）
    dup_id, created_again = db.save_inspection(
        request_id=first_req_id,
        profile_id=cfg["profile_id"],
        image_path="duplicate_test.jpg",
        decision=decision,
        detections=[],
        model_version=detector.model_version,
        config_version=cfg["config_version"],
        inference_ms=0.0,
    )
    print(f"\n幂等防重验证: 重复提交 {first_req_id} -> 返回原 id={dup_id}, 是否新建={created_again}")

    stats = db.query_stats()
    print("\n=== SQLite 统计查询结果 ===")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
