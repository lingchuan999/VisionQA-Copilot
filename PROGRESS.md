# VisionQA Copilot 学习与开发进度存档

## 当前进度
- **当前阶段**：阶段 6 已完成（**【里程碑 1】视觉应用独立可用**），准备进入 **阶段 7：启动 `llama-server` 本地大模型**
- **状态**：`DONE_STAGE_6`
- **最近更新**：2026-12-31

## 已完成事项
- [x] Antigravity × Codex CLI 联合完成项目整体规划与 6GB 显存参数核验
- [x] 初始化项目目录 `/home/cuizhekai/Projects/VisionQA-Copilot`、Git 仓库（含 GitHub 远端 `lingchuan999/VisionQA-Copilot`）与 `.venv-app` 基础环境
- [x] 写入 `SPEC.md`、`AGENTS.md`、`.gitignore`、`.env.example`
- [x] **阶段 0 通关**：运行 `learning/00_hello_visionqa.py`，理解虚拟环境隔离、列表/字典/JSON 与置信度阈值概念
- [x] **阶段 1 通关**：搭建 `.venv-train`（PyTorch CUDA + Ultralytics）、下载 `Construction-PPE`（12 类，train 800 / val 200），运行 `learning/01_draw_labels.py` 还原像素框并预览
- [x] **阶段 2 通关**：跑通 3 轮 `YOLO11n` 冒烟微调（显存峰值 `0.451 GiB`，`mAP50=0.574`），用 `best.pt` 预测验证集新图
- [x] **阶段 3 通关**：完成 `512` vs `640` 30 轮消融实验（`exp_640` 胜出：`mAP50=0.7571`，`no_helmet=0.6401`，`no_goggle=0.3602`），导出 Top-5 错漏检对比图
- [x] **阶段 4 通关**：导出 `ppe_yolo11n_640.onnx`（10.1 MB），联合 Codex CLI 修复半像素偏移与 `rect=False`，20 图一致性达 **298/298 (100.00%)**，CPU 单图推理 **17.08 ms / 0 MB 显存**
- [x] **阶段 5 通关**：实现配置驱动三态规则 `configs/ppe.yaml` + `app/rules/ppe.py` 与 SQLite 两张表 `app/db.py`，10 图串联实跑与单元测试 `2/2 OK`
- [x] **阶段 6 通关（里程碑 1）**：实现 `FastAPI` 接口 `app/main.py` 与双栏 Web 控制台 `web/index.html`，API 与单测 `4/4 OK`，本地 `http://127.0.0.1:8000` 可直接传图检测并落库展示

## 下一步唯一目标
1. 进入 **阶段 7**：在本机启动 `llama.cpp` (`llama-server`) 跑 `Qwen2.5-1.5B-Instruct GGUF`，并用 Python 调通 OpenAI 兼容对话与工具调用接口。
