"""
阶段 10 集成测试：
1. 验证大模型后端不可达时，/health 返回 degraded、/api/chat 优雅返回 503，但左侧视觉上传检测依然 200 OK；
2. 验证在线大模型下，SqliteSaver 多轮会话记忆在“重建 Copilot 实例（模拟重启服务）”后依然记得上一轮信息。
"""

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.copilot import VisionQACopilot
from app.config import AppSettings
from app.db import InspectionDB
from app.main import create_app
from app.rag.sop_store import SOPVectorStore


class TestStage10DegradationAndMemory(unittest.TestCase):
    def test_offline_llm_graceful_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            settings = AppSettings(
                profile_config=Path("configs/ppe.yaml"),
                db_path=tmp_path / "visionqa.db",
                checkpoint_db_path=tmp_path / "checkpoints.db",
                upload_dir=tmp_path / "uploads",
                llm_base_url="http://127.0.0.1:19999/v1",  # 故意指向未监听端口模拟大模型挂掉
                llm_model="visionqa-llm",
            )
            with TestClient(create_app(settings)) as client:
                h = client.get("/health")
                self.assertEqual(h.status_code, 200)
                self.assertEqual(h.json()["status"], "degraded")
                self.assertTrue(h.json()["vision_ready"])
                self.assertFalse(h.json()["llm_ready"])

                # 聊天接口优雅返回 503
                c = client.post("/api/chat", json={"message": "你好", "thread_id": "t1"})
                self.assertEqual(c.status_code, 503)

                # 左侧视觉上传检测 100% 照常工作
                sample_img = sorted(Path("datasets/construction-ppe/images/val").glob("*.jpg"))[0]
                with sample_img.open("rb") as fh:
                    up = client.post("/api/inspections", files={"file": (sample_img.name, fh, "image/jpeg")})
                self.assertEqual(up.status_code, 200)

    def test_sqlite_saver_persists_across_restart(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db = InspectionDB(tmp_path / "visionqa.db")
            sop = SOPVectorStore()
            ckpt = tmp_path / "checkpoints.db"

            # 第 1 次启动：告诉助手一个特定暗号
            c1 = VisionQACopilot(db=db, sop_store=sop, checkpoint_db_path=ckpt)
            if not c1.check_llm_health():
                c1.close()
                self.skipTest("本地 llama-server 未启动，跳过在线持久化记忆测试")
            try:
                c1.ask("请记住，我是3号工区的安全员老张，只需要回复：已记住。", thread_id="persist-1")
            finally:
                c1.close()

            # 模拟服务重启：全新创建 Copilot 实例，读取同一个 checkpoints.db
            c2 = VisionQACopilot(db=db, sop_store=sop, checkpoint_db_path=ckpt)
            try:
                out = c2.ask("请问我是哪个工区的安全员？叫什么？", thread_id="persist-1")
                self.assertIn("3号", out["reply"])
                self.assertIn("老张", out["reply"])
            finally:
                c2.close()


if __name__ == "__main__":
    unittest.main()
