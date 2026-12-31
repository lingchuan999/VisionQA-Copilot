"""阶段 6 FastAPI 接口自动化测试：验证健康检查、上传检测、非法文件拦截与统计查询。"""

import sys
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import AppSettings
from app.main import create_app


class TestStage6FastAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        settings = AppSettings(
            profile_config=Path("configs/ppe.yaml"),
            db_path=Path(self.tmp.name) / "test_api.db",
            checkpoint_db_path=Path(self.tmp.name) / "test_ckpt.db",
            upload_dir=Path(self.tmp.name) / "uploads",
            llm_base_url="http://127.0.0.1:19999/v1",
        )
        self.client = TestClient(create_app(settings))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_health_and_bad_file_rejected(self) -> None:
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["vision_ready"])
        self.assertEqual(r.json()["status"], "degraded")

        # 传非图片文件应返回 400
        bad = self.client.post("/api/inspections", files={"file": ("evil.txt", b"hello", "text/plain")})
        self.assertEqual(bad.status_code, 400)

        # 传非法 captured_at (防 XSS 注入) 应返回 400
        sample_img = sorted(Path("datasets/construction-ppe/images/val").glob("*.jpg"))[0]
        with sample_img.open("rb") as fh:
            bad_ts = self.client.post(
                "/api/inspections",
                files={"file": (sample_img.name, fh, "image/jpeg")},
                data={"captured_at": "<script>alert(1)</script>"},
            )
        self.assertEqual(bad_ts.status_code, 400)

    def test_upload_real_image_and_stats(self) -> None:
        sample_img = sorted(Path("datasets/construction-ppe/images/val").glob("*.jpg"))[0]
        with sample_img.open("rb") as fh:
            resp = self.client.post(
                "/api/inspections",
                files={"file": (sample_img.name, fh, "image/jpeg")},
                data={"request_id": "test-req-1"},
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["created"])
        insp = body["inspection"]
        self.assertIn(insp["status"], {"ISSUE", "NO_ISSUE_FOUND", "REVIEW"})
        self.assertTrue(insp["image_path"].startswith("/uploads/ann_"))

        # 查询列表、单条与统计接口
        self.assertEqual(len(self.client.get("/api/inspections").json()["items"]), 1)
        self.assertEqual(self.client.get(f"/api/inspections/{insp['id']}").status_code, 200)
        self.assertEqual(self.client.get("/api/inspections/9999").status_code, 404)

        stats = self.client.get("/api/stats").json()
        self.assertEqual(stats["total_inspections"], 1)


if __name__ == "__main__":
    unittest.main()
