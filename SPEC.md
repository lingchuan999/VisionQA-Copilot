# VisionQA Copilot — 整体项目规划与零基础边做边学开发规格（SPEC）
**（Antigravity × Codex CLI 联合定案版｜2027 春招「训练 + 部署 + 应用」全栈作品）**

> **项目一句话定位**：面向工业安全与产线质检私有化场景（数据不出内网），自训练 `YOLO11n` 视觉模型并导出 `ONNX` 部署，结合 `FastAPI + SQLite` 构建配置驱动的巡检/质检业务后台，基于 **`LangChain v1` + 中文 `RAG` + `llama.cpp / vLLM` 双推理后端** 实现自然语言查数、操作规范检索与多工具协同问答，并完成双推理引擎单/多并发性能压测。

---

## 一、全局蓝图與优先级分层

### 1.1 与第一项目 `EventCamera` 的能力互补矩阵

| 求职考察维度 | 项目一：`EventCamera`（已有硬核底座） | 项目二：`VisionQA Copilot`（本项目新增拼图） |
|---|---|---|
| **模型训练** | 未涉及自定义训练（使用官方现成权重） | **PyTorch + YOLO11n 迁移学习微调**、分辨率消融、错误案例分析；（选做）1.5B QLoRA |
| **模型部署** | 端侧 C++17 / CUDA / `TensorRT FP16` / `llama.cpp` | 服务端 **`ONNX Runtime`** + **`llama.cpp` vs `vLLM` 双后端部署与并发吞吐压测** |
| **AI 应用** | 原生 HTTP 监控台 + 异步多模态告警脚本 | **`FastAPI` + `SQLite` + `LangChain v1 (create_agent)` + `LangGraph 记忆` + `FAISS 中文 RAG`** |
| **硬件成本** | Jetson Orin Nano Super | **本机笔记本 0 元跑通**（i7-14650HX + 16GB 内存 + RTX 4050 6GB 显存 + 118GB 可用磁盘） |

### 1.2 优先级分层（随时可弹性裁剪）
- **P0 主线必做（核心 30～40 小时，约 3～4 周业余时间）**：
  1. 用官方现成标注的工业安全防护数据集（`Construction-PPE`，自动下载）跑通 `YOLO11n` 微调 → 导出 `ONNX`；
  2. 搭建 `FastAPI + SQLite` 业务系统（上传图片检测、规则判定、落库统计）；
  3. 用 `llama.cpp` 跑通本地大模型，完成 `LangChain v1` 中文 RAG 知识库 + 3 个业务工具 Agent 问答与网页展示；
  4. **专项部署实验**：在 RTX 4050 (6GB) 上独立部署 `vLLM`，完成 `llama.cpp` vs `vLLM` 在 `1 并发 vs 8 并发` 下的性能对比实验。
- **P1 锦上添花（主线全通后选做）**：用 C922 摄像头补拍桌面 3 类实物（鼠标 + 充电头 + 数据线），切换 `configs/kit.yaml` 训练配件齐套检测权重。
- **P2 选修加分（时间充裕选做）**：用 `Unsloth 4-bit QLoRA` 微调 `Qwen2.5-1.5B` 工具调用参数生成。

---

## 二、本机 6GB 显存与 Python 虚拟环境隔离规范

1. **虚拟环境严格隔离（使用 `uv` 管理，防依赖冲突）**：
   - `.venv-app`：日常开发（`fastapi`, `onnxruntime` CPU版, `langchain>=1.0`, `langgraph>=1.0`, `langchain-openai`, `faiss-cpu`, `sentence-transformers`）
   - `.venv-train`：视觉训练与导出（`ultralytics`, CUDA PyTorch, `onnx`）
   - `.venv-vllm`：独立 `vLLM` 实验（`uv pip install vllm --torch-backend=auto`）
   - `llama.cpp`：独立 `llama-server` 可执行程序
2. **CPU 分担非核心算力，把 6GB 显存 100% 留给大模型**：
   - 在线视觉推理使用 `ONNX Runtime` (`CPUExecutionProvider`)；
   - RAG 文本向量化使用 `BAAI/bge-small-zh-v1.5` (`device="cpu"`)；
   - 训练、`llama-server` 与 `vLLM` 严格**分时运行**，禁止同时占用显卡。

---

## 三、核心技术契约

### 3.1 视觉训练与规则三态契约
- **数据集**：`construction-ppe.yaml`（抽留 50～80 张固定测试集，对比 `imgsz=512` 与 `imgsz=640` 两组 30 Epoch 实验）。
- **业务判定三态**：`ISSUE`（检出明确违规候选如 `no_helmet` / `no_vest`）、`NO_ISSUE_FOUND`（未发现指定异常）、`REVIEW`（低置信度或图像异常转人工复核）。业务结论由确定性 Python 规则产出，大模型无权篡改原始检测结果。

### 3.2 `llama.cpp` vs `vLLM` 统一 OpenAI 兼容接口契约
- 统一地址：`LLM_BASE_URL=http://127.0.0.1:8001/v1`，统一模型别名：`LLM_MODEL=visionqa-llm`。
- **日常 `llama.cpp` 启动参考**：
  ```bash
  llama-server -m models/llm/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    --alias visionqa-llm --host 127.0.0.1 --port 8001 \
    -ngl 99 -c 4096 -np 1 --cache-ram 0 --jinja
  ```
  *(8 并发压测时改用 `-c 8192 -np 8`，确保单槽位分配到 1024 Token。)*
- **专项 `vLLM` 防爆显存启动参考（RTX 4050 6GB）**：
  ```bash
  vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --served-model-name visionqa-llm --host 127.0.0.1 --port 8001 \
    --dtype half --gpu-memory-utilization 0.75 \
    --max-model-len 2048 --max-num-seqs 8 --max-num-batched-tokens 2048 \
    --enforce-eager --enable-auto-tool-choice --tool-call-parser hermes
  ```
- **压测采集指标**：`1 并发` vs `8 并发`（每组 16 次正式请求）下的 `TTFT`（首字延迟 P50/P95）、端到端延迟、总输出吞吐 `tokens/s`、峰值显存与成功率。

### 3.3 SQLite 两张核心表
- `inspections`：`id`, `request_id` (UNIQUE 防重), `profile_id`, `created_at`, `image_path`, `status`, `reason`, `issues_json`, `model_version`, `config_version`, `inference_ms`。
- `detections`：`id`, `inspection_id` (外键级联), `class_id`, `class_name`, `confidence`, `x1`, `y1`, `x2`, `y2`。
- 会话历史独立存于 `data/checkpoints.db`（由 LangGraph `SqliteSaver` 管理）。

### 3.4 FastAPI 路由与 LangChain v1 Agent 契约
- **7 个核心接口**：`GET /health`（支持 `degraded` 离线降级状态）、`POST /api/inspections`、`GET /api/inspections`、`GET /api/inspections/{id}`、`GET /api/stats`、`POST /api/chat`、`POST /api/chat/stream`（前端用 `fetch` 读流）。
- **LangChain v1 标准实现**：使用 `init_chat_model`、`@tool`、`create_agent`、`ToolCallLimitMiddleware(run_limit=3)` 与 `recursion_limit=10`；严禁使用已废弃的 `AgentExecutor`、`LLMChain`、`ConversationBufferMemory`。
- **3 个业务工具**：`get_inspection(inspection_id)`、`query_inspection_stats(start_date, end_date, issue_type=None)`、`search_sop(query)`。

---

## 四、零基础 12 阶通关路线总表

- **阶段 0**：开发环境、`uv` 虚拟环境、GPU 核验与 Python 列表/字典读写小练习
- **阶段 1**：下载 `Construction-PPE`，理解图像数组 Shape 与 YOLO 归一化坐标并画框验证
- **阶段 2**：跑通 3 Epoch `YOLO11n` 冒烟微调，理解迁移学习、Loss 与权重产物
- **阶段 3**：完成 `512` vs `640` 两组正式训练，手算 `Precision / Recall` 并分析 5 个错漏检样本
- **阶段 4**：导出 `.onnx`，编写 CPU `ONNX Runtime` 预处理/推理/NMS 后处理，做 20 图一致性校验
- **阶段 5**：实现 `ppe.py` 三态判定规则与 `SQLite` 两张表事务写入及统计 SQL
- **阶段 6**：搭建 `FastAPI` 检测与统计接口 + 左栏网页传图展示（**里程碑 1：视觉应用独立可用**）
- **阶段 7**：启动 `llama.cpp` (`llama-server`)，掌握量化、上下文窗口并用 Python 调通 OpenAI 兼容接口
- **阶段 8**：编写 6 篇中文 SOP 规范，用 CPU `bge-small-zh-v1.5` + `FAISS` 完成带出处的 RAG 检索与超纲拒答
- **阶段 9**：用 `LangChain v1` `@tool` + `create_agent` 串联数据库统计与 SOP 检索双工具问答
- **阶段 10**：加入 `SqliteSaver` 会话记忆、工具步数护栏、大模型离线降级与右栏网页 `fetch` 流式对话（**里程碑 2：完整 AI 应用闭环**）
- **阶段 11**：在 `.venv-vllm` 部署 `vLLM`，完成 `llama.cpp` vs `vLLM`（1 vs 8 并发）性能对比实验（**里程碑 3：部署压测报告**）
- **阶段 12**：运行 30 题业务回归测试、完善 `Dockerfile` 与 `README.md` 实验报告及面试问答演练（选做 P1 实物配置或 P2 QLoRA）
