# VisionQA Copilot 学习与开发进度存档

## 当前进度
- **当前阶段**：**全 12 阶段主线（P0）+ 终审优化 + EventCamera 端-云桥接 全部正式通关！**
- **状态**：`COMPLETED`
- **最近更新**：2026-12-31

## 已完成事项
- [x] Antigravity × Codex CLI 联合完成项目整体规划与 6GB 显存参数核验
- [x] 初始化项目目录 `/home/cuizhekai/Projects/VisionQA-Copilot`、Git 仓库（含 GitHub 远端 `lingchuan999/VisionQA-Copilot`）与 `.venv-app` 基础环境
- [x] 写入 `SPEC.md`、`AGENTS.md`、`.gitignore`、`.env.example`
- [x] **阶段 0 通关**：运行 `learning/00_hello_visionqa.py`，理解虚拟环境隔离、列表/字典/JSON 与置信度阈值概念
- [x] **阶段 1 通关**：搭建 `.venv-train`（PyTorch CUDA + Ultralytics）、下载 `Construction-PPE`（12 类，train 800 / val 200），运行 `learning/01_draw_labels.py` 还原像素框并预览
- [x] **阶段 2 通关**：跑通 3 轮 `YOLO11n` 冒烟微调（显存峰值 `0.451 GiB`，`mAP50=0.574`），用 `best.pt` 预测验证集新图
- [x] **阶段 3 通关**：完成 `512` vs `640` 30 轮消融实验（`exp_640` 胜出：`mAP50=0.7571`，绝对提升 4.75 个百分点，`no_goggle` 绝对提升 14.86 个百分点），导出 Top-5 错漏检对比图
- [x] **阶段 4 通关**：导出 `ppe_yolo11n_640.onnx`（10.1 MB），联合 Codex CLI 修复半像素偏移与 `rect=False`，20 图一致性达 **298/298 (100.00%)**，CPU 单图推理 **17.08 ms**
- [x] **阶段 5 通关**：实现配置驱动三态规则 `configs/ppe.yaml` + `app/rules/ppe.py` 与 SQLite 两张表 `app/db.py`，10 图串联实跑与单元测试 `2/2 OK`
- [x] **阶段 6 通关（里程碑 1）**：实现 `FastAPI` 接口 `app/main.py` 与双栏 Web 控制台 `web/index.html`，API 与单测 `4/4 OK`，本地 `http://127.0.0.1:8000` 可直接传图检测并落库展示
- [x] **阶段 7 通关**：安装 CUDA 版 `llama-server` 并启动 `Qwen2.5-1.5B-Instruct Q4_K_M`（监听 `127.0.0.1:8001/v1`），RTX 4050 实测显存 `1219 MiB`、TTFT `47.4 ms`、速度 `122.8 chunks/s`，原生 Function Calling 调通
- [x] **阶段 8 通关**：编写 6 篇中文 SOP 规范至 `knowledge/`，用 CPU `bge-small-zh-v1.5` (512 维) + `FAISS` 建库并升级为 **Hybrid Search（向量 + 领域词法加权）**，10 题验证（8 命中 + 2 超纲拒答）**10/10 通过**
- [x] **阶段 9 通关**：安装 `LangChain 1.7.1 + LangGraph 1.3.6`，实现 `app/agent/copilot.py`（`init_chat_model` + 3 个 `@tool` + `create_agent` + `ToolCallLimitMiddleware`），升级日常模型至 `Qwen2.5-3B-Q4`（显存 `2171 MiB`）
- [x] **阶段 10 通关（里程碑 2）**：接入 `SqliteSaver` 重启持久化记忆、SSE 流式对话 `/api/chat/stream`、大模型离线降级与网页右栏打字机；经 **Codex CLI** 只读审查并全部修复 5 项高/中危隐患
- [x] **阶段 11 通关（里程碑 3）**：在独立 `.venv-vllm` 部署 `vLLM 0.36.0`（RTX 4050 峰值显存 `4071 MiB` 零 OOM），完成 **6 组同精度（FP16）+ 量化（Q4）1/8 并发压测**：同精度 FP16 8 并发下 `vLLM` 吞吐 **`326.4 tok/s`** 达 `llama.cpp`（`169.8 tok/s`）的 **`1.92×`**（并发扩展 **`5.87×`** vs `2.96×`），长尾 E2E P95 降低 51%
- [x] **阶段 12 通关 + 端-云桥接**：提交入库固定夹具 `benchmarks/fixtures_inspections.json` 与依赖锁文件 `requirements/app.lock.txt`，完成 **30 题严格回归评测**（严格通过 **`25/30 = 83.3%`**、严格路由 **`90.0%`**、双工具 **`2/4`**），修复 Docker `--network host` 并新增 `tools/eventcamera_bridge.py` 端-云幂等桥接器，全量测试 **`8/8 OK`** 推送 GitHub

## 可选加分项（有余力再做）
- [ ] P1：使用 C922 摄像头采集桌面三件套实物，新增 `configs/kit.yaml` 演示配置化迁移
- [ ] P2：使用 Unsloth 4-bit QLoRA 微调 `Qwen2.5-1.5B` 工具调用参数生成
