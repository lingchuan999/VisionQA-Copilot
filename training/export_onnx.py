"""
阶段 4 模型导出脚本：把训练好的 PyTorch 权重 best.pt 导出为标准 ONNX 模型，
并同步生成元数据 JSON（类别映射、输入分辨率、版本号），供纯 CPU 推理服务加载。
运行命令：.venv-train/bin/python training/export_onnx.py
"""

import json
import shutil
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    src_pt = Path("runs/detect/exp_640/weights/best.pt")
    out_dir = Path("models/vision")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_onnx = out_dir / "ppe_yolo11n_640.onnx"
    target_meta = out_dir / "ppe_yolo11n_640.meta.json"

    print(f"加载 PyTorch 权重: {src_pt}")
    model = YOLO(str(src_pt))

    # 导出静态 640x640 ONNX，开启 simplify 精简算子图
    exported_path = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
    shutil.copy2(exported_path, target_onnx)

    names = [model.names[i] for i in sorted(model.names.keys())]
    meta = {
        "model_version": "ppe_yolo11n_640_v1",
        "imgsz": 640,
        "num_classes": len(names),
        "class_names": names,
        "source_pt": str(src_pt),
    }
    target_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    size_mb = target_onnx.stat().st_size / (1024 * 1024)
    print(f"\nONNX 导出完成: {target_onnx} ({size_mb:.2f} MB)")
    print(f"元数据已保存:  {target_meta} (类别数={len(names)})")


if __name__ == "__main__":
    main()
