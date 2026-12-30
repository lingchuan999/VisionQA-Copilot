"""
阶段 0 热身小脚本：核验本机 GPU，并用模拟的安全帽检测结果认识 Python 列表(list)、字典(dict)与 JSON。
运行命令：.venv-app/bin/python learning/00_hello_visionqa.py
"""

import json
import subprocess
import sys
from pathlib import Path


def check_gpu() -> str:
    """调用系统 nvidia-smi 查看显卡型号与显存大小。"""
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "未检测到 NVIDIA 显卡输出"


def main() -> None:
    print(f"1. 当前 Python 版本: {sys.version.split()[0]}")
    print(f"2. 本机显卡状态: {check_gpu()}\n")

    # 列表 list [...]：按顺序装了 3 个模拟检测框
    # 字典 dict {...}：每个检测框都有 "label"(类别) 和 "score"(置信度，0~1 之间代表模型有多大把握)
    raw_detections = [
        {"label": "Person", "score": 0.95},
        {"label": "no_helmet", "score": 0.86},
        {"label": "no_vest", "score": 0.32},  # 把握很低的疑似框（可能是光影误判）
    ]

    # 【动手小练习修改处】：试试把下面的 0.50 改成 0.90，看看还会留下几个检测结果？
    min_confidence = 0.50

    valid_detections = []
    for item in raw_detections:
        if item["score"] >= min_confidence:
            valid_detections.append(item)

    print(f"3. 原始框数量: {len(raw_detections)} 个 -> 过滤(score >= {min_confidence})后保留: {len(valid_detections)} 个")
    for item in valid_detections:
        print(f"   - 类别: {item['label']}, 置信度: {item['score']}")

    # 把过滤后的结果保存成标准 JSON 文件，后续阶段网页和数据库都会用到这种格式
    out_path = Path("data/stage0_sample.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(valid_detections, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n4. 结果已成功写入 JSON 文件: {out_path}")


if __name__ == "__main__":
    main()
