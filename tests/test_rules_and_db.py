"""阶段 5 单元测试：覆盖 PPE 三态判定规则、SQLite 事务写入、幂等防重与统计口径。"""

import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import InspectionDB
from app.rules.ppe import evaluate_ppe_rules, load_profile_config
from app.vision.detector import Detection


class TestPPERulesAndDB(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_profile_config("configs/ppe.yaml")
        self.tmp = tempfile.TemporaryDirectory()
        self.db = InspectionDB(Path(self.tmp.name) / "test.db")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_three_state_rules(self) -> None:
        # 1. 空图 -> REVIEW
        d_empty = evaluate_ppe_rules([], self.cfg)
        self.assertEqual(d_empty.status, "REVIEW")

        # 2. 只有正常穿戴 -> NO_ISSUE_FOUND
        d_ok = evaluate_ppe_rules(
            [Detection(5, "Person", 0.92, 10, 10, 100, 200), Detection(0, "helmet", 0.88, 30, 10, 70, 50)],
            self.cfg,
        )
        self.assertEqual(d_ok.status, "NO_ISSUE_FOUND")
        self.assertEqual(d_ok.issues, [])

        # 3. 低置信度疑似违规 (0.30 介于 0.25~0.45) -> REVIEW
        d_sus = evaluate_ppe_rules([Detection(6, "no_helmet", 0.30, 10, 10, 50, 50)], self.cfg)
        self.assertEqual(d_sus.status, "REVIEW")

        # 4. 高置信度违规 (no_helmet + no_vest) -> ISSUE 且列出 2 项异常明细
        d_issue = evaluate_ppe_rules(
            [Detection(6, "no_helmet", 0.85, 10, 10, 50, 50), Detection(11, "no_vest", 0.72, 10, 60, 80, 150)],
            self.cfg,
        )
        self.assertEqual(d_issue.status, "ISSUE")
        self.assertEqual({it["type"] for it in d_issue.issues}, {"no_helmet", "no_vest"})

    def test_db_idempotency_and_stats(self) -> None:
        dets = [
            Detection(6, "no_helmet", 0.82, 1, 2, 30, 40),
            Detection(6, "no_helmet", 0.76, 50, 2, 80, 40),
            Detection(11, "no_vest", 0.70, 10, 50, 70, 140),
        ]
        dec = evaluate_ppe_rules(dets, self.cfg)
        id1, created1 = self.db.save_inspection(
            request_id="req-001", profile_id="ppe_v1", image_path="a.jpg",
            decision=dec, detections=dets, model_version="v1", config_version="1.0.0",
            inference_ms=16.5, created_at="2026-12-30T10:00:00",
        )
        id2, created2 = self.db.save_inspection(
            request_id="req-001", profile_id="ppe_v1", image_path="a.jpg",
            decision=dec, detections=dets, model_version="v1", config_version="1.0.0",
            inference_ms=16.5, created_at="2026-12-30T10:00:00",
        )
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(id1, id2)

        detail = self.db.get_inspection(id1)
        self.assertIsNotNone(detail)
        self.assertEqual(len(detail["detections"]), 3)

        stats = self.db.query_stats(start_date="2026-12-30", end_date="2026-12-30")
        self.assertEqual(stats["total_inspections"], 1)
        self.assertEqual(stats["status_counts"]["ISSUE"], 1)
        by_type = {x["type"]: x for x in stats["issue_breakdown"]}
        # 1 张图检出 2 个 no_helmet 框 -> affected_inspections=1, total_instances=2
        self.assertEqual(by_type["no_helmet"]["affected_inspections"], 1)
        self.assertEqual(by_type["no_helmet"]["total_instances"], 2)


if __name__ == "__main__":
    unittest.main()
