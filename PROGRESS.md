# VisionQA Copilot 学习与开发进度存档

## 当前进度
- **当前阶段**：阶段 4 —— 导出 `.onnx`、编写 CPU `ONNX Runtime` 预处理/推理/NMS 后处理与 20 图一致性校验（+ Codex 交叉审查）
- **状态**：`IN_PROGRESS`
- **最近更新**：2026-12-30

## 已完成事项
- [x] Antigravity × Codex CLI 联合完成项目整体规划与 6GB 显存参数核验
- [x] 初始化项目目录 `/home/cuizhekai/Projects/VisionQA-Copilot`、Git 仓库（含 GitHub 远端 `lingchuan999/VisionQA-Copilot`）与 `.venv-app` 基础环境
- [x] 写入 `SPEC.md`、`AGENTS.md`、`.gitignore`、`.env.example`
- [x] **阶段 0 通关**：运行 `learning/00_hello_visionqa.py`，理解虚拟环境隔离、列表/字典/JSON 与置信度阈值概念
- [x] **阶段 1 通关**：搭建 `.venv-train`（PyTorch CUDA + Ultralytics）、下载 `Construction-PPE`（12 类，train 800 / val 200），运行 `learning/01_draw_labels.py` 还原像素框并预览
- [x] **阶段 2 通关**：跑通 3 轮 `YOLO11n` 冒烟微调（显存峰值 `0.451 GiB`，`mAP50=0.574`），用 `best.pt` 预测验证集新图
- [x] **阶段 3 通关**：完成 `512` vs `640` 30 轮消融实验（`exp_640` 胜出：`mAP50=0.7571`，`no_helmet=0.6401`，`no_goggle=0.3602`），导出 Top-5 错漏检对比图

## 本阶段核心概念清单
- [ ] **为什么要转 `ONNX`**：脱离庞大的 PyTorch 训练框架，用轻量 `ONNX Runtime` 在 CPU 上几十毫秒推理，0 显存占用
- [ ] **张量 `NCHW` `(1, 3, 640, 640)` 与 Letterbox 缩放**：保持原图宽高比补灰边，避免把人压扁变形
- [ ] **输出张量 `[1, 16, 8400]` 与 NMS（非极大值抑制）**：`16 = 4个框坐标 + 12个类别分`，8400 个候选框去重只留最准的框

## 下一步唯一目标
1. 导出 `models/vision/ppe_yolo11n_640.onnx` 与类别元数据；
2. 实现 `app/vision/detector.py`（CPU ONNX Runtime 推理），完成 20 张图 `.pt` vs `.onnx` 一致性校验，并由 Codex CLI 交叉审查。
