"""
阶段 2 预测脚本：加载刚训练出来的 best.pt 权重，对验证集（模型没背过的图）做一次真实推理并画框保存。
运行命令：.venv-train/bin/python learning/02_first_predict.py
"""

from pathlib import Path

from ultralytics import YOLO

# 【动手小练习修改处】：把置信度门槛从 0.25 改成 0.60 再运行一次，看看检测出的框数量怎么变？
CONF_THRESHOLD = 0.25


def main() -> None:
    best_pt = Path("runs/detect/smoke_512/weights/best.pt")
    val_dir = Path("datasets/construction-ppe/images/val")
    out_dir = Path("data/stage2_predict")
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_img = sorted(val_dir.glob("*.jpg"))[0]
    print(f"加载自训练权重: {best_pt}")
    print(f"待预测验证集图片: {sample_img.name} (置信度门槛={CONF_THRESHOLD})\n")

    model = YOLO(str(best_pt))
    results = model.predict(source=str(sample_img), conf=CONF_THRESHOLD, imgsz=512, verbose=False)
    r = results[0]

    print(f"共检出 {len(r.boxes)} 个目标:")
    for box in r.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        cls_name = r.names[cls_id]
        print(f"  - {cls_name:10s}  置信度={conf:.2f}")

    out_path = out_dir / f"pred_{sample_img.name}"
    r.save(filename=str(out_path))
    print(f"\n带预测框的结果图已保存到: {out_path}")


if __name__ == "__main__":
    main()
