# VisionQA Copilot 应用服务 Dockerfile（纯 CPU 运行 FastAPI + ONNX Runtime + BGE-small + LangChain v1）
# Linux 宿主机运行建议配合 --network host，使容器可直接访问仅监听 127.0.0.1:8001 的本地 llama-server / vLLM，
# 同时 Uvicorn 仅绑定 127.0.0.1:8000，不暴露公网端口。

FROM python:3.12-slim

WORKDIR /app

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

ENV PROFILE_CONFIG=configs/ppe.yaml \
    DB_PATH=data/visionqa.db \
    CHECKPOINT_DB_PATH=data/checkpoints.db \
    UPLOAD_DIR=data/uploads \
    LLM_BASE_URL=http://127.0.0.1:8001/v1 \
    LLM_MODEL=visionqa-llm

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"]
