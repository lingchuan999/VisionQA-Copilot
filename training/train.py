"""
阶段 2 / 阶段 3 视觉训练脚本：在 RTX 4050 (6GB) 上对 YOLO11n 进行迁移学习微调。
示例（阶段 2 冒烟 3 轮）：
  .venv-train/bin/python training/train.py --epochs 3 --imgsz 512 --batch 4 --name smoke_512
"""

import argparse
from pathlib import Path

from ultralytics import YOLO, settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO11n Construction-PPE 微调脚本")
    parser.add_argument("--data", type=str, default="construction-ppe.yaml", help="数据集配置文件")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="预训练底模权重")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数（冒烟 3 轮，正式 30 轮）")
    parser.add_argument("--imgsz", type=int, default=512, help="输入图片分辨率（512 或 640）")
    parser.add_argument("--batch", type=int, default=4, help="每批图片张数（6GB 显存建议 4 或 8）")
    parser.add_argument("--workers", type=int, default=2, help="数据加载线程数")
    parser.add_argument("--seed", type=int, default=42, help="固定随机种子，保证实验可复现")
    parser.add_argument("--name", type=str, default="smoke_512", help="本次实验保存的文件夹名称")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    datasets_dir = project_root / "datasets"
    runs_dir = project_root / "runs" / "detect"

    # 确保数据从本项目 datasets/ 读取，训练产物统一保存到 runs/detect/
    settings.update({"datasets_dir": str(datasets_dir)})

    print(
        f"开始训练 YOLO11n: epochs={args.epochs}, imgsz={args.imgsz}, "
        f"batch={args.batch}, workers={args.workers}, seed={args.seed}, name={args.name}"
    )

    # 加载官方预训练好的 yolo11n.pt（首次运行会自动下载约 5.4MB）
    model = YOLO(args.model)

    # 在 RTX 4050 (6GB) 上采用安全省显存参数：amp=True（半精度加速省显存）、cache=False（不把图全塞内存）
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=0,
        amp=True,
        cache=False,
        seed=args.seed,
        project=str(runs_dir),
        name=args.name,
        exist_ok=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\n训练完成！输出目录: {results.save_dir}")
    print(f"最佳权重路径: {best_pt}")


if __name__ == "__main__":
    main()
