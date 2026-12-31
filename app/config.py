"""VisionQA Copilot 服务端配置加载（统一走环境变量，支持 .env 与安全默认值）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppSettings:
    profile_config: Path = Path(os.getenv("PROFILE_CONFIG", "configs/ppe.yaml"))
    db_path: Path = Path(os.getenv("DB_PATH", "data/visionqa.db"))
    checkpoint_db_path: Path = Path(os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.db"))
    upload_dir: Path = Path(os.getenv("UPLOAD_DIR", "data/uploads"))
    knowledge_dir: Path = Path(os.getenv("KNOWLEDGE_DIR", "knowledge"))
    faiss_index_dir: Path = Path(os.getenv("FAISS_INDEX_DIR", "data/faiss_sop"))
    llm_base_url: str = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8001/v1")
    llm_model: str = os.getenv("LLM_MODEL", "visionqa-llm")


def get_settings() -> AppSettings:
    return AppSettings()
