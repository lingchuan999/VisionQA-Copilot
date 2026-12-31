# VisionQA Copilot — 工业安全私有化视觉巡检与 AI 问答助手

> **面向工业安全与产线质检私有化场景（数据不出内网）的全栈「训练 + 部署 + 应用」AI 系统**：自训练 `YOLO11n` 视觉检测模型并导出纯 CPU `ONNX Runtime` 推理（`0 MB` 显存），结合 `FastAPI + SQLite` 构建配置驱动的巡检业务后台，基于 **`LangChain v1` + `LangGraph SqliteSaver` + CPU 中文 `RAG (bge-small-zh-v1.5 + FAISS)` + `llama.cpp / vLLM` 双推理后端** 实现自然语言查数、SOP 规范检索与多工具流式问答，并在消费级 **RTX 4050 (6GB)** 上完成双推理引擎并发压测与 30 题端到端回归评测。

---

## 一、系统架构与 6GB 显存异构隔离设计

单张 RTX 4050 Laptop GPU 仅有 **6141 MiB** 显存。本系统采用 **CPU/GPU 异构分工 + 虚拟环境隔离** 策略：
- **CPU 承担轻算力（0 MB 显存）**：在线视觉检测（`ONNX Runtime CPUExecutionProvider`，单图 `17.08 ms`）+ 中文 RAG 向量化（`BAAI/bge-small-zh-v1.5`，512 维，强制 `device="cpu"`）。
- **GPU 100% 留给大语言模型**：`llama.cpp` 与 `vLLM` 统一暴露 OpenAI 兼容接口 `http://127.0.0.1:8001/v1`（统一模型别名 `visionqa-llm`），分时无缝热切换，上层应用代码零修改。
- **优雅降级**：即使本地大模型后端离线，`/health` 自动切为 `degraded`，左侧视觉检测、三态判定与 SQLite 历史统计仍 **100% 正常可用**。

```mermaid
flowchart TD
    subgraph Vision["视觉训练与纯 CPU 推理链路 (0 MB 显存)"]
        Train["PyTorch + YOLO11n 微调\n(RTX 4050 离线训练)"] -->|"导出 ONNX + 元数据"| ONNX["ONNX Runtime (CPU)\n640x640, 17.08 ms/图"]
        Img["上传巡检图"] --> ONNX
        ONNX --> Rules["配置驱动三态规则引擎\nconfigs/ppe.yaml"]
        Rules -->|"ISSUE / NO_ISSUE_FOUND / REVIEW"| DB[("SQLite 业务库\ninspections + detections")]
    end

    subgraph App["FastAPI + LangChain v1 应用链路"]
        Web["双栏 Web 控制台\n(左栏视觉检测 · 右栏 SSE 流式对话)"] <--> API["FastAPI 后端\n(/api/inspections · /api/stats · /api/chat/stream)"]
        API --> Agent["LangChain v1 create_agent\n+ ToolCallLimitMiddleware(run_limit=3)\n+ LangGraph SqliteSaver 会话记忆"]
        Agent --> T1["@tool get_inspection"]
        Agent --> T2["@tool query_inspection_stats"]
        Agent --> T3["@tool search_sop (FAISS + BGE CPU)"]
        T1 & T2 --> DB
        T3 --> Docs["knowledge/ 6 篇中文安全 SOP"]
    end

    subgraph LLM["OpenAI 兼容本地推理层 (127.0.0.1:8001/v1 分时切换)"]
        Agent <--> Router{"推理后端"}
        Router -->|"日常低显存单并发"| Llama["llama.cpp (llama-server)\nQwen2.5-3B / 1.5B GGUF Q4_K_M"]
        Router -->|"高并发吞吐实验"| VLLM["vLLM (PagedAttention)\nQwen2.5-1.5B-Instruct FP16"]
    end
```

---

## 二、真实实验与压测数据（全部基于本机实测，无编造）

测试宿主机：**Intel Core i7-14650HX + 16GB RAM + NVIDIA RTX 4050 Laptop GPU (6GB VRAM) + Ubuntu 24.04**。

### 实验 1：YOLO11n 分辨率消融实验（`Construction-PPE`，30 Epochs，固定 `seed=42`）

| 实验组 | 输入分辨率 (`imgsz`) | Precision | Recall | **mAP50** | mAP50-95 | GPU 推理耗时 | `no_helmet` AP50 | `no_vest` AP50 | `no_goggle` AP50 (极小目标) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_512` | `512` | `0.8372` | `0.6512` | `0.7096` | `0.4983` | `1.70 ms` | `0.5551` | `0.7014` | `0.2116` |
| **`exp_640`** | **`640`** | **`0.8881`** | **`0.6830`** | **`0.7571`** | **`0.5317`** | `2.32 ms` | **`0.6401` (+8.5%)** | `0.6907` | **`0.3602` (+14.9%)** |

- **结论**：将分辨率从 `512` 提升至 `640`，综合 `mAP50` 提升 **`+4.75%`**，极小目标 `no_goggle` 提升 **`+14.9%`**，推理耗时仅增 `0.62 ms`，最终选定 `exp_640` 导出上线。

### 实验 2：PyTorch (`.pt`) vs 纯 CPU `ONNX Runtime` (`.onnx`) 20 图一致性校验

| 验收指标 | 初版实现 | **修复半像素偏移 & `rect=False` 后（实测）** |
|---|---:|---:|
| 框数量完全一致图片 | `12/20` | **`20/20`** |
| 高重合框匹配（`IoU >= 0.90`） | `256/291 (87.97%)` | **`298/298 (100.00%)`** |
| PT 未匹配框 / ONNX 多余框 | `35 / 42` | **`0 / 0`** |
| CPU 单图平均推理耗时 | `15.98 ms` | **`17.08 ms`（GPU 显存占用 `0 MB`）** |

### 实验 3：`llama.cpp` vs `vLLM` 单/多并发性能压测（RTX 4050 6GB，固定 16 条工地问答）

原始数据见 [benchmarks/results_llm.csv](benchmarks/results_llm.csv)：

| 实验组 | 推理后端 | 模型格式 | 并发数 | TTFT P50 | TTFT P95 | E2E P50 | 总输出吞吐 | 并发扩展倍数 | 峰值显存 | 成功率 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A1** | `llama.cpp` | `1.5B GGUF Q4_K_M` | `1` | **`11.4 ms`** | `11.8 ms` | `467.0 ms` | **`162.5 tok/s`** | `1.00×` | **`1217 MiB`** | `100%` |
| **A2** | `llama.cpp` | `1.5B GGUF Q4_K_M` | `8` | `75.1 ms` | `136.7 ms` | `1435.0 ms` | **`465.8 tok/s`** | `2.87×` | **`1333 MiB`** | `100%` |
| **B1** | `vLLM` | `1.5B FP16` | `1` | `39.4 ms` | `42.5 ms` | `2036.3 ms` | `55.6 tok/s` | `1.00×` | `4045 MiB` | `100%` |
| **B2** | `vLLM` | `1.5B FP16` | `8` | **`59.1 ms`** | **`81.1 ms`** | `2352.5 ms` | **`329.9 tok/s`** | **`5.93×`** | `4071 MiB` | `100%` |

- **工程选型与诚实边界分析**：
  - `vLLM` 在 8 并发下凭借 **Continuous Batching + PagedAttention** 实现 **`5.93×`** 吞吐扩展，且 8 并发 TTFT P95（`81.1 ms`）与显存稳定性（`4045 → 4071 MiB`）优于 `llama.cpp`；
  - 单并发下 `llama.cpp` 绝对吞吐更高，源于 **4-bit 量化权重（1.06 GB）较 FP16（3.09 GB）大幅降低显存带宽压力**，以及 `vLLM` 为在 6GB 显存防 OOM 开启了 `--enforce-eager`（关闭 CUDA Graph）。

### 实验 4：30 题端到端 Agent 业务回归评测（`Qwen2.5-3B-Q4` + `LangChain v1`）

原始结果见 [benchmarks/results_agent_30q.json](benchmarks/results_agent_30q.json)：

| 迭代版本 | 总通过率 | 工具路由准确率 | 单次详情 (6) | SQL 统计 (6) | SOP 规范 (10) | 双工具联动 (4) | 超纲拒答 (4) | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 初版 Prompt | `17/30 (56.7%)` | `73.3%` | `6/6` | `4/6` | `3/10` | `1/4` | `3/4` | `1.13 s` |
| **优化后（中文别名映射 + 工具边界清晰化）** | **`27/30 (90.0%)`** | **`93.3%`** | **`6/6`** | **`6/6`** | **`9/10`** | `2/4` | **`4/4`** | **`1.07 s`** |

---

## 三、快速启动指南

### 1. 日常完整服务启动（双终端）
```bash
# 终端 1：启动本地大模型（默认 Qwen2.5-3B Q4_K_M，占 ~2.1GB 显存，监听 127.0.0.1:8001/v1）
bash deploy/start_llama.sh

# 终端 2：启动 FastAPI 业务后端与双栏 Web 控制台（监听 127.0.0.1:8000）
.venv-app/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
打开浏览器访问 `http://127.0.0.1:8000` 即可上传工地照片检测并与右侧 LangChain 助手流式对话。

### 2. 切换至 `vLLM` 后端（零代码修改）
先停止 `llama-server` 释放显存，再启动 `vLLM`：
```bash
bash deploy/start_vllm.sh
```

### 3. 运行自动化测试与压测
```bash
# 单元测试 + FastAPI 集成测试（覆盖三态规则、SQLite 幂等、离线降级、SqliteSaver 重启记忆）
.venv-app/bin/python -m unittest -v tests/test_rules_and_db.py tests/test_api_stage6.py tests/test_agent_stage10.py

# 30 题端到端业务回归评测
.venv-app/bin/python benchmarks/eval_agent.py
```

### 4. Docker 容器化运行（应用层）
```bash
docker build -f deploy/Dockerfile -t visionqa-copilot:latest .
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway \
  -v $(pwd)/models:/app/models:ro -v $(pwd)/data:/app/data \
  visionqa-copilot:latest
```

---

## 四、已知边界与可扩展方向
1. **远景极小目标漏检**：错误案例分析表明，密集远景人群中像素极小的 `no_goggle` / `no_helmet` 易漏检，后续可通过 SAHI 切片推理或补充远景样本改善。
2. **3B 量化模型复合多步调用边界**：30 题回归中单工具与拒答均达 `90%~100%`，但复杂双工具联动仍有 2 题漏调或漏引出处；在显存更充裕的服务器上换用 `7B+` 模型可进一步提升。
3. **配置化多场景扩展**：业务规则与类别映射已完全外置在 `configs/ppe.yaml`，切换新场景（如桌面配件齐套检测 `configs/kit.yaml`）无需改动核心检测与问答代码。
