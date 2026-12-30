"""
阶段 1 零基础教学脚本：读取 Construction-PPE 的原图与 YOLO .txt 标签，
演示如何把归一化坐标 (cx, cy, w, h) 还原成像素框 (x1, y1, x2, y2) 并画回图片上。
运行命令：.venv-train/bin/python learning/01_draw_labels.py
"""

from pathlib import Path
import cv2

# 12 个类别名称（与 datasets/construction-ppe 的 class_id 一一对应）
CLASS_NAMES = [
    "helmet", "gloves", "vest", "boots", "goggles", "Person",
    "no_helmet", "no_goggle", "no_gloves", "no_boots", "forklift", "no_vest",
]

# 【动手小练习修改处】：试着把画图张数从 5 改成 10，看看 data/stage1_preview/ 里会多出几张图？
NUM_IMAGES = 5


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float, img_w: int, img_h: int) -> tuple[int, int, int, int]:
    """把 YOLO 归一化坐标 (0~1 比例) 还原成图片上的真实像素左上角/右下角坐标。"""
    box_w = w * img_w
    box_h = h * img_h
    center_x = cx * img_w
    center_y = cy * img_h
    x1 = int(center_x - box_w / 2)
    y1 = int(center_y - box_h / 2)
    x2 = int(center_x + box_w / 2)
    y2 = int(center_y + box_h / 2)
    return x1, y1, x2, y2


def main() -> None:
    img_dir = Path("datasets/construction-ppe/images/train")
    lbl_dir = Path("datasets/construction-ppe/labels/train")
    out_dir = Path("data/stage1_preview")
    out_dir.mkdir(parents=True, exist_ok=True)

    img_paths = sorted(img_dir.glob("*.jpg"))[:NUM_IMAGES]
    print(f"准备画框的图片数量: {len(img_paths)} 张\n")

    for idx, img_path in enumerate(img_paths, start=1):
        img = cv2.imread(str(img_path))  # 读入为三维数字数组，形状为 (高H, 宽W, 3通道BGR)
        img_h, img_w, channels = img.shape
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        lines = lbl_path.read_text(encoding="utf-8").strip().splitlines() if lbl_path.exists() else []

        if idx == 1:
            print(f"=== 第 1 张图详细拆解: {img_path.name} ===")
            print(f"图片数组 Shape (H, W, C) = ({img_h}, {img_w}, {channels})  -> 高 {img_h} 像素, 宽 {img_w} 像素, 3 色通道")
            print(f"对应标签文件共有 {len(lines)} 个物体框，展示前 2 行原始数据:")

        for line_no, line in enumerate(lines, start=1):
            parts = line.split()
            cls_id = int(parts[0])
            cx, cy, w, h = map(float, parts[1:5])
            x1, y1, x2, y2 = yolo_to_xyxy(cx, cy, w, h, img_w, img_h)
            label = CLASS_NAMES[cls_id]

            if idx == 1 and line_no <= 2:
                print(f"  原始行 {line_no}: {line}")
                print(f"    -> 类别={label}, 像素框左上角=({x1}, {y1}), 右下角=({x2}, {y2})")

            # 违规类 (no_ 开头) 画红色框 (BGR: 0,0,255)，其他正常类画绿色框 (BGR: 0,200,0)
            color = (0, 0, 255) if label.startswith("no_") else (0, 200, 0)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness=2)
            cv2.putText(img, label, (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        save_path = out_dir / f"boxed_{img_path.name}"
        cv2.imwrite(str(save_path), img)
        print(f"[{idx}/{len(img_paths)}] 已生成带框图: {save_path} (共画 {len(lines)} 个框)")


if __name__ == "__main__":
    main()
