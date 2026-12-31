"""VisionQA Copilot 服务端配置加载（自动读取项目根目录 .env，环境变量优先）。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_file: Path | None = None) -> None:
    """轻量读取 .env 文件（不覆盖进程已显式设置的环境变量），无需额外依赖。"""
    path = env_file or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


@dataclass(frozen=True)
class AppSettings:
    profile_config: Path = Path("configs/ppe.yaml")
    db_path: Path = Path("data/visionqa.db")
    checkpoint_db_path: Path = Path("data/checkpoints.db")
    upload_dir: Path = Path("data/uploads")
    knowledge_dir: Path = Path("knowledge")
    faiss_index_dir: Path = Path("data/faiss_sop")
    llm_base_url: str = "http://127.0.0.1:8001/v1"
    llm_model: str = "visionqa-llm"


def get_settings() -> AppSettings:
    _load_dotenv()
    return AppSettings(
        profile_config=Path(os.getenv("PROFILE_CONFIG", "configs/ppe.yaml")),
        db_path=Path(os.getenv("DB_PATH", "data/visionqa.db")),
        checkpoint_db_path=Path(os.getenv("CHECKPOINT_DB_PATH", "data/checkpoints.db")),
        upload_dir=Path(os.getenv("UPLOAD_DIR", "data/uploads")),
        knowledge_dir=Path(os.getenv("KNOWLEDGE_DIR", "knowledge")),
        faiss_index_dir=Path(os.getenv("FAISS_INDEX_DIR", "data/faiss_sop")),
        llm_base_url=os.getenv("LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
        llm_model=os.getenv("LLM_MODEL", "visionqa-llm"),
    )
