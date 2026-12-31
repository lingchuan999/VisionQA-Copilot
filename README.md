# VisionQA Copilot — 工业安全私有化视觉巡检与 AI 问答助手

[![VisionQA CI](https://github.com/lingchuan999/VisionQA-Copilot/actions/workflows/ci.yml/badge.svg)](https://github.com/lingchuan999/VisionQA-Copilot/actions/workflows/ci.yml)
![Hardware](https://img.shields.io/badge/Hardware-RTX%204050%206GB%20%2B%20i7--14650HX-76B900)
![Stack](https://img.shields.io/badge/Stack-YOLO11n%20%7C%20ONNX%20%7C%20FastAPI%20%7C%20LangChain%20v1%20%7C%20vLLM-blue)
![License](https://img.shields.io/badge/License-MIT-green)

> **面向工业安全与产线质检私有化场景（数据不出内网）的全栈「训练 + 部署 + 应用」AI 系统**：自训练 `YOLO11n` 视觉检测模型并导出纯 CPU `ONNX Runtime` 推理，结合 `FastAPI + SQLite` 构建配置驱动的巡检业务后台，基于 **`LangChain v1` + `LangGraph SqliteSaver` + CPU 中文 `RAG (bge-small-zh-v1.5 + FAISS)` + `llama.cpp / vLLM` 双推理后端** 实现自然语言查数、SOP 规范检索与流式问答，并在消费级 **RTX 4050 (6GB)** 上完成双推理部署方案并发压测与 30 题严格业务回归评测。

---

## 一、系统架构与 6GB 显存异构隔离设计

单张 RTX 4050 Laptop GPU 仅有 **6141 MiB** 显存。本系统采用 **CPU/GPU 异构分工 + 虚拟环境隔离** 策略：
- **CPU 承担轻算力**：在线视觉检测（`ONNX Runtime CPUExecutionProvider`，单图 `17.08 ms`）+ 中文 RAG 向量化（`BAAI/bge-small-zh-v1.5`，512 维，强制 `device="cpu"`）。
- **GPU 100% 留给大语言模型**：`llama.cpp` 与 `vLLM` 统一暴露 OpenAI 兼容接口 `http://127.0.0.1:8001/v1`（统一模型别名 `visionqa-llm`），分时无缝切换，上层应用代码零修改。
- **优雅降级**：即使本地大模型后端离线，`/health` 自动切为 `degraded`，左侧视觉检测、三态判定与 SQLite 历史统计仍 **100% 正常可用**。

```mermaid
flowchart TD
    subgraph Vision["视觉训练与纯 CPU 推理链路"]
        Train["PyTorch + YOLO11n 微调\n(RTX 4050 离线训练)"] -->|"导出 ONNX + 元数据"| ONNX["ONNX Runtime (CPUExecutionProvider)\n640x640, 17.08 ms/图"]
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
        Router -->|"日常低显存单机方案"| Llama["llama.cpp (llama-server)\nQwen2.5-3B / 1.5B GGUF Q4_K_M"]
        Router -->|"高并发服务端方案"| VLLM["vLLM (PagedAttention)\nQwen2.5-1.5B-Instruct FP16"]
    end
```

---

## 二、实测可视化与实验数据（全部基于本机实测与独立复算）

<table>
  <tr>
    <td width="46%">
      <img src="docs/figures/ppe_detection_demo.jpg" alt="YOLO11n 自训 PPE 检测效果" />
      <p align="center"><sub>自训 YOLO11n-640 实测检测效果（绿框合规 / 红框违规）</sub></p>
    </td>
    <td width="54%">
      <img src="docs/figures/error_analysis_demo.jpg" alt="左真值 vs 右预测错漏检分析" />
      <p align="center"><sub>Error Analysis：左 Ground Truth vs 右模型预测（定位远景极小目标漏检边界）</sub></p>
    </td>
  </tr>
</table>

测试宿主机：**Intel Core i7-14650HX + 16GB RAM + NVIDIA RTX 4050 Laptop GPU (6GB VRAM) + Ubuntu 24.04**。

### 实验 1：YOLO11n 分辨率消融实验（`Construction-PPE`，30 Epochs，固定 `seed=42`）

| 实验组 | 输入分辨率 (`imgsz`) | Precision | Recall | **mAP50** | mAP50-95 | GPU 推理耗时 | `no_helmet` AP50 | `no_vest` AP50 | `no_goggle` AP50 (极小目标) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `exp_512` | `512` | `0.8372` | `0.6512` | `0.7096` | `0.4983` | `1.70 ms` | `0.5551` | `0.7014` | `0.2116` |
| **`exp_640`** | **`640`** | **`0.8881`** | **`0.6830`** | **`0.7571`** | **`0.5317`** | `2.32 ms` | **`0.6401`** | `0.6907` | **`0.3602`** |

- **结论**：将分辨率从 `512` 提升至 `640`，综合 `mAP50` 绝对提升 **4.75 个百分点**（相对提升 `6.69%`），极小目标 `no_goggle` 绝对提升 **14.86 个百分点**，`no_helmet` 绝对提升 **8.50 个百分点**，单图 GPU 推理仅增 `0.62 ms`，最终选定 `exp_640` 导出上线。

### 实验 2：PyTorch (`.pt`) vs 纯 CPU `ONNX Runtime` (`.onnx`) 20 图一致性校验

| 验收指标 | 初版实现 | **修复半像素偏移 & `rect=False` 后（实测）** |
|---|---:|---:|
| 框数量完全一致图片 | `12/20` | **`20/20`** |
| 高重合框匹配（`IoU >= 0.90`） | `256/291 (87.97%)` | **`298/298 (100.00%)`** |
| PT 未匹配框 / ONNX 多余框 | `35 / 42` | **`0 / 0`** |
| CPU 单图平均推理耗时 | `15.98 ms` | **`17.08 ms`（`CPUExecutionProvider`）** |

### 实验 3：双推理引擎同精度（FP16）与量化（Q4）6 组并发压测（RTX 4050 6GB，固定 16 条工地问答）

> 全部 6 组均由 [benchmarks/bench_llm.py](benchmarks/bench_llm.py) 在统一口径下实测完成（`max_tokens=128`、强校验 `[DONE]`、`usage_source=server_usage`、成功率 `100%`），原始数据见 [benchmarks/results_llm.csv](benchmarks/results_llm.csv)。

| 实验组 | 推理引擎 | 模型精度与配置 | 客户端并发 | TTFT P50 | TTFT P95 | E2E P95 | 总输出吞吐 | 并发扩展倍数 | 峰值显存 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A1** | `llama.cpp` | `1.5B GGUF Q4_K_M` (`-c 2048 -np 1`) | `1` | **`11.4 ms`** | `12.0 ms` | `782.3 ms` | **`163.1 tok/s`** | `1.00×` | **`1159 MiB`** |
| **A2** | `llama.cpp` | `1.5B GGUF Q4_K_M` (`-c 8192 -np 8`) | `8` | `42.2 ms` | `101.9 ms` | `1635.9 ms` | **`532.2 tok/s`** | `3.26×` | **`1333 MiB`** |
| **A3** | `llama.cpp` | **`1.5B GGUF FP16`** (`-c 2048 -np 1`) | `1` | **`22.9 ms`** | `23.9 ms` | `2231.5 ms` | **`57.3 tok/s`** | `1.00×` | `3185 MiB` |
| **A4** | `llama.cpp` | **`1.5B GGUF FP16`** (`-c 8192 -np 8`) | `8` | `151.0 ms` | `185.6 ms` | `5069.6 ms` | `169.8 tok/s` | `2.96×` | `3357 MiB` |
| **B1** | `vLLM` | **`1.5B FP16`** (`max-len=2048, eager`) | `1` | `39.9 ms` | `47.6 ms` | `2305.1 ms` | `55.6 tok/s` | `1.00×` | `4045 MiB` |
| **B2** | `vLLM` | **`1.5B FP16`** (`max-len=2048, eager`) | `8` | **`59.8 ms`** | **`82.9 ms`** | **`2481.5 ms`** | **`326.4 tok/s`** | **`5.87×`** | `4071 MiB` |

- **同精度单变量核心结论（A3/A4 vs B1/B2）**：
  1. **单并发下几乎持平**：`llama.cpp FP16`（`57.3 tok/s`）与 `vLLM FP16`（`55.6 tok/s`）基本一致，直接验证了 A1（`163.1 tok/s`）比 B1 快 ~3 倍源于 **4-bit 量化显著降低显存带宽搬运量**；
  2. **8 并发下 `vLLM` 全面胜出**：同为 `1.5B FP16`，`vLLM` 总吞吐（**`326.4 tok/s`**）是 `llama.cpp`（`169.8 tok/s`）的 **`1.92×`**（并发扩展 **`5.87×`** vs `2.96×`），且 8 并发 TTFT P95（**`82.9 ms`** vs `185.6 ms`）与长尾 E2E P95（**`2481.5 ms`** vs `5069.6 ms`）均大幅领先，直观体现了 Continuous Batching 的高并发调度优势。

### 实验 4：30 题端到端 Agent 业务回归评测（固定入库夹具 [fixtures_inspections.json](benchmarks/fixtures_inspections.json)）

基于 `Qwen2.5-3B-Instruct Q4_K_M` + `LangChain v1` + Hybrid Search（FAISS 向量 + 领域词法加权），新克隆仓库可直接运行复现（原始结果见 [benchmarks/results_agent_30q.json](benchmarks/results_agent_30q.json)）：

| 评分口径 | 总通过率 | 工具路由准确率 | 单次详情 (6) | SQL 统计 (6) | SOP 规范 (10) | 双工具联动 (4) | 超纲拒答 (4) | 平均耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 初版宽松评分（初版 Prompt） | `17/30 (56.7%)` | `73.3%` | `6/6` | `4/6` | `3/10` | `1/4` | `3/4` | `1.13 s` |
| **终审自动严格评分（Hybrid 重排 + 串行两步调用 + 精确工具集）** | **`25/30 (83.3%)`** | **`90.0%`** | `5/6` | `5/6` | **`9/10`** | **`2/4`** | **`4/4`** | **`1.19 s`** |

*(注：人工逐题复核发现 3 条自动脚本字符子串/编造文件名误判，剔除后可信人工复核通过率为 **`22/30 (73.3%)`**。)*

---

## 三、从零复现与快速启动指南

### 1. 环境准备（使用 `uv` 隔离三套虚拟环境）
```bash
# 1) 应用服务环境（纯 CPU PyTorch + ONNX Runtime + FastAPI + LangChain v1 + FAISS）
uv venv .venv-app --python 3.12
uv pip install --python .venv-app/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-app/bin/python -r requirements/app.lock.txt

# 2) （可选）视觉训练环境
uv venv .venv-train --python 3.12
uv pip install --python .venv-train/bin/python -r requirements/train.txt
```

### 2. 日常完整服务启动（双终端）
```bash
# 终端 1：启动本地大模型（默认 Qwen2.5-3B Q4_K_M，监听 127.0.0.1:8001/v1）
bash deploy/start_llama.sh

# 终端 2：启动 FastAPI 业务后端与双栏 Web 控制台（监听 127.0.0.1:8000）
.venv-app/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
```
打开浏览器访问 `http://127.0.0.1:8000` 即可上传工地照片检测并与右侧 LangChain 助手流式对话。

### 3. 切换至 `vLLM` 后端（零代码修改）
先停止 `llama-server` 释放显存，再启动 `vLLM`（需先按 `requirements/vllm.lock.txt` 建 `.venv-vllm`）：
```bash
bash deploy/start_vllm.sh
```

### 4. 自动化测试与 30 题严格回归评测
```bash
# 单元测试 + FastAPI 与桥接器集成测试（共 8 项：三态规则、SQLite 幂等、离线降级、SqliteSaver 重启记忆、断网重试）
.venv-app/bin/python -m unittest -v tests/test_rules_and_db.py tests/test_api_stage6.py tests/test_agent_stage10.py tests/test_bridge.py

# 30 题严格业务回归评测（自动从 benchmarks/fixtures_inspections.json 构建临时库，无需预先跑图）
.venv-app/bin/python benchmarks/eval_agent.py
```

### 5. Docker 容器化运行（Linux 宿主机模式）
因宿主机 `llama-server` / `vLLM` 默认仅监听 `127.0.0.1:8001`，Linux 下使用 `--network host` 直连回环端口（容器内 Uvicorn 仅绑定 `127.0.0.1:8000`）：
```bash
docker build -f deploy/Dockerfile -t visionqa-copilot:latest .
docker run --rm --network host \
  -e LLM_BASE_URL=http://127.0.0.1:8001/v1 \
  -v $(pwd)/models:/app/models:ro -v $(pwd)/data:/app/data \
  visionqa-copilot:latest
```
*(完全离线环境交付时，请提前将 HuggingFace 缓存的 `BAAI/bge-small-zh-v1.5` 挂载至容器内 `/root/.cache/huggingface`。)*

### 6. 与端侧 `EventCamera` 跨设备协同（可选轻量桥接）
保持 `EventCamera`（Jetson 端侧 C++/TensorRT）与本项目两个仓库独立，通过 [tools/eventcamera_bridge.py](tools/eventcamera_bridge.py) 监听边缘端**单帧彩色抓拍目录**，异步推送至 `POST /api/inspections`（以图片 SHA-256 作 `request_id` 幂等防重、以文件修改时间 `mtime` 作为 `captured_at` 兜底、失败留待原文件下次扫描重试）：
```bash
# 跨设备时默认 Uvicorn 仅监听 127.0.0.1，建议通过 SSH 端口转发或 Tailscale 隧道转发至本机 8000 端口
.venv-app/bin/python tools/eventcamera_bridge.py \
  --watch-dir /path/to/single_frame_captures \
  --server-url http://127.0.0.1:8000 \
  --interval 2.0
```
*(真实联动前提边界：当前 `EventCamera` 实机部署默认带 `--no-evidence` 且内部 `triggers/trig_*.jpg` 为 `448×320` 四宫格拼图；实机联动前须在端侧额外导出独立高清单帧彩色原图并保留至上传成功，切勿直接将四宫格拼图送入 PPE 模型。)*

---

## 四、已知边界与后续优化方向
1. **远景极小目标漏检**：错误案例分析表明，密集远景人群中像素极小的 `no_goggle` / `no_helmet` 易漏检，后续可通过 SAHI 切片推理或补充远景样本改善。
2. **3B 量化模型复合多步总结边界**：在严格版 30 题回归中，单工具查询与拒答达 `23/26`，双工具联动已由 `0/4` 提升至 **`2/4`**，但在部分复杂双工具题上 3B 量化小模型仍有遗漏；在更大显存服务器上换用 `7B+` 模型或拆分为显式二阶段工作流可进一步拉高。
3. **跨场景迁移范围**：视觉模型与规则阈值已外置在 `configs/ppe.yaml`；若迁移至新场景（如桌面配件齐套检测 `configs/kit.yaml`），还需同步替换 `knowledge/` 规范文档、Agent System Prompt 与 `app/db.py` 中的中文类别别名表。
