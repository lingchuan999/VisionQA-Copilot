# VisionQA Copilot 应用服务 Dockerfile（纯 CPU 运行 FastAPI + ONNX Runtime + BGE-small + LangChain v1）
# 大模型推理后端（llama-server 或 vLLM）通过 LLM_BASE_URL 对接宿主机或独立 GPU 容器，实现算力解耦。

FROM python:3.12-slim

WORKDIR /app

# OpenCV 最小系统运行库
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements/app.txt /app/requirements/app.txt

# 仅安装纯 CPU 版 PyTorch，大幅缩减镜像体积且不占用 GPU 显存
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/requirements/app.txt

COPY app /app/app
COPY configs /app/configs
COPY knowledge /app/knowledge
COPY web /app/web

# 模型文件与本地数据库通过卷挂载 (/app/models, /app/data) 注入，保障数据不出内网
ENV PROFILE_CONFIG=configs/ppe.yaml \
    DB_PATH=data/visionqa.db \
    CHECKPOINT_DB_PATH=data/checkpoints.db \
    UPLOAD_DIR=data/uploads \
    LLM_BASE_URL=http://host.docker.internal:8001/v1 \
    LLM_MODEL=visionqa-llm

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
