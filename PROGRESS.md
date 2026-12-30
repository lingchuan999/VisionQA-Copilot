# VisionQA Copilot 学习与开发进度存档

## 当前进度
- **当前阶段**：阶段 0 —— 开发环境、GPU 核验与 Python 列表/字典入门
- **状态**：`IN_PROGRESS`（等待完成阶段 0 改一行代码小练习）
- **最近更新**：2026-12-30

## 已完成事项
- [x] Antigravity × Codex CLI 联合完成项目整体规划与 6GB 显存参数核验
- [x] 初始化项目目录 `/home/cuizhekai/Projects/VisionQA-Copilot`、Git 仓库与 `.venv-app` 基础环境
- [x] 写入 `SPEC.md`、`AGENTS.md`、`.gitignore`、`.env.example`
- [x] 创建并运行第一个零基础热身脚本 `learning/00_hello_visionqa.py`

## 本阶段核心概念清单
- [ ] **虚拟环境（Virtual Environment）**：为什么给不同阶段装独立“工具箱”避免版本打架
- [ ] **列表（`list`，用 `[]` 表示）**：按顺序存放一串检测框结果
- [ ] **字典（`dict`，用 `{}` 表示）**：用 `"键": 值` 给每个检测框贴上类别名称和置信度分数
- [ ] **JSON 文件**：Python 字典保存到硬盘或发给网页时的标准文本格式

## 下一步唯一目标
1. 完成 `learning/00_hello_visionqa.py` 里的小练习（把过滤分数门槛从 `0.50` 改成 `0.90` 并观察输出变化），回答 2 道自检小题；
2. 通关后进入 **阶段 1：下载 `Construction-PPE` 数据集，理解像素与 YOLO 归一化坐标并亲手把框画回图片上**。
