"""端-云协同桥接器单元测试：验证自动推送、SHA-256 幂等防重与断网恢复自动补传。"""

import shutil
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
from tools.eventcamera_bridge import EventCameraBridge


class _FlakyClient:
    """模拟首次网络断开、第二次恢复的客户端包装器。"""

    def __init__(self, inner: TestClient, fail_times: int = 1) -> None:
        self.inner = inner
        self.fail_times = fail_times
        self.calls = 0

    def post(self, url: str, **kwargs):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ConnectionError("simulated network outage")
        return self.inner.post(url, **kwargs)


class TestEventCameraBridge(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.watch_dir = self.tmp_path / "captures"
        self.watch_dir.mkdir()
        self.state_path = self.tmp_path / "bridge_state.json"

        sample_imgs = sorted(Path("datasets/construction-ppe/images/val").glob("*.jpg"))[:2]
        for idx, src in enumerate(sample_imgs, start=1):
            shutil.copy2(src, self.watch_dir / f"cam01_event_{idx}.jpg")

        settings = AppSettings(
            profile_config=Path("configs/ppe.yaml"),
            db_path=self.tmp_path / "visionqa.db",
            checkpoint_db_path=self.tmp_path / "ckpt.db",
            upload_dir=self.tmp_path / "uploads",
            llm_base_url="http://127.0.0.1:19999/v1",
        )
        self.client = TestClient(create_app(settings))

    def tearDown(self) -> None:
        self.client.close()
        self.tmp.cleanup()

    def test_bridge_uploads_and_deduplicates(self) -> None:
        bridge = EventCameraBridge(
            watch_dir=self.watch_dir,
            server_url="http://testserver",
            state_path=self.state_path,
            client=self.client,
        )
        r1 = bridge.scan_once()
        self.assertEqual(r1["uploaded_new"], 2)
        self.assertEqual(r1["failed"], 0)

        # 第 2 次扫描应直接本地跳过
        r2 = bridge.scan_once()
        self.assertEqual(r2["skipped_local"], 2)

        # 删除本地 state.json 模拟重启重扫 -> 服务端按 SHA-256 request_id 幂等防重，不新增记录
        self.state_path.unlink()
        bridge_restarted = EventCameraBridge(
            watch_dir=self.watch_dir,
            server_url="http://testserver",
            state_path=self.state_path,
            client=self.client,
        )
        r3 = bridge_restarted.scan_once()
        self.assertEqual(r3["dedup_hit"], 2)
        self.assertEqual(r3["uploaded_new"], 0)
        self.assertEqual(self.client.get("/api/stats").json()["total_inspections"], 2)

    def test_bridge_retries_after_network_failure(self) -> None:
        flaky = _FlakyClient(self.client, fail_times=2)
        bridge = EventCameraBridge(
            watch_dir=self.watch_dir,
            server_url="http://testserver",
            state_path=self.state_path,
            client=flaky,
        )
        # 断网期间全部记为 failed，绝不抛崩溃异常，也不误标记为已发
        r_down = bridge.scan_once()
        self.assertEqual(r_down["failed"], 2)
        self.assertEqual(r_down["uploaded_new"], 0)

        # 网络恢复后下轮扫描自动补传成功
        r_up = bridge.scan_once()
        self.assertEqual(r_up["uploaded_new"], 2)
        self.assertEqual(r_up["failed"], 0)
        self.assertEqual(self.client.get("/api/stats").json()["total_inspections"], 2)


if __name__ == "__main__":
    unittest.main()
