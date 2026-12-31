# VisionQA Copilot 学习与开发进度存档

## 当前进度
- **当前阶段**：阶段 10 已完成（**【里程碑 2】完整 AI 应用闭环 + Codex 审查通过**），准备进入 **阶段 11：`vLLM` 部署与 `llama.cpp` vs `vLLM` (1 vs 8 并发) 压测实验（里程碑 3）**
- **状态**：`DONE_STAGE_10`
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
- [x] **阶段 7 通关**：安装 CUDA 版 `llama-server` 并启动 `Qwen2.5-1.5B-Instruct Q4_K_M`（监听 `127.0.0.1:8001/v1`），RTX 4050 实测显存 `1219 MiB`、TTFT `47.4 ms`、速度 `122.8 chunks/s`，原生 Function Calling 调通
- [x] **阶段 8 通关**：编写 6 篇中文 SOP 规范至 `knowledge/`，用 CPU `bge-small-zh-v1.5` (512 维) + `FAISS` 建库（14 切片，0MB 显存），10 题验证（8 命中 + 2 超纲拒答）**10/10 通过**
- [x] **阶段 9 通关**：安装 `LangChain 1.7.1 + LangGraph 1.3.6`，实现 `app/agent/copilot.py`（`init_chat_model` + 3 个 `@tool` + `create_agent` + `ToolCallLimitMiddleware`），通过升级日常模型至 `Qwen2.5-3B-Q4`（显存 `2171 MiB`）+ 工具观察引导，实测完美完成跨 SQL + RAG 双工具串联与出处引用
- [x] **阶段 10 通关（里程碑 2）**：接入 `SqliteSaver` 重启持久化记忆、SSE 流式对话 `/api/chat/stream`、大模型离线降级与网页右栏打字机；经 **Codex CLI** 只读审查并全部修复 5 项高/中危隐患（UUID 防覆盖、按 `thread_id` 细粒度锁、`run_in_threadpool` 防阻塞、SSE 断流检测、SOP 内容哈希自动重建），全套测试 `6/6 OK`

## 下一步唯一目标
1. 进入 **阶段 11（里程碑 3）**：创建独立 `.venv-vllm` 环境部署 `vLLM`（`Qwen2.5-1.5B-Instruct FP16`），编写 `benchmarks/bench_llm.py` 完成 `llama.cpp` vs `vLLM` 在 `1 并发` vs `8 并发` 下的吞吐与首字延迟真实压测！
