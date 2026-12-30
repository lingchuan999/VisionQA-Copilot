"""
阶段 1 数据准备脚本：自动下载 Ultralytics 官方 Construction-PPE 数据集到本项目的 datasets/ 目录，
并统计训练集 / 验证集 / 测试集图片数量与类别名称。
运行命令：.venv-train/bin/python training/prepare_data.py
"""

from pathlib import Path

from ultralytics import settings
from ultralytics.data.utils import check_det_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    datasets_dir = project_root / "datasets"
    datasets_dir.mkdir(parents=True, exist_ok=True)

    # 把 Ultralytics 数据集根目录指向本项目内的 datasets/（已被 .gitignore 忽略）
    settings.update({"datasets_dir": str(datasets_dir)})

    print(f"正在检查/下载 Construction-PPE 数据集到: {datasets_dir} ...")
    info = check_det_dataset("construction-ppe.yaml")

    dataset_root = Path(info["path"])
    print(f"\n数据集根目录: {dataset_root}")
    print(f"类别总数: {info['nc']}")
    print("类别 ID -> 名称:")
    for cid, name in info["names"].items():
        print(f"  {cid:2d}: {name}")

    print("\n各数据划分统计:")
    for split in ("train", "val", "test"):
        split_path = info.get(split)
        if not split_path:
            print(f"  {split:5s}: (无)")
            continue
        img_dir = Path(split_path)
        imgs = [p for p in img_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}] if img_dir.exists() else []
        print(f"  {split:5s}: {len(imgs)} 张图片  ({img_dir})")


if __name__ == "__main__":
    main()
