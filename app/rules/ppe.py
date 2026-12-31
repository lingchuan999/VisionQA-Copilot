"""
阶段 5 业务判定规则引擎（PPE 工地安全防护三态判定）：
- ISSUE:          检出高置信度违规目标（如 no_helmet / no_vest >= issue_conf_thres）
- REVIEW:         仅检出低置信度疑似违规，或画面无任何目标（疑似遮挡/黑屏），转人工复核
- NO_ISSUE_FOUND: 检出正常目标且未发现任何指定违规
结论完全由确定性 Python 规则产出，后续大模型无权篡改。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from app.vision.detector import Detection


@dataclass
class RuleDecision:
    status: str  # "ISSUE" | "REVIEW" | "NO_ISSUE_FOUND"
    reason: str
    issues: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_profile_config(config_path: str | Path = "configs/ppe.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def evaluate_ppe_rules(detections: list[Detection], config: dict[str, Any]) -> RuleDecision:
    rules = config["rules"]
    zh_labels: dict[str, str] = config.get("zh_labels", {})
    violation_set = set(rules["violation_classes"])
    issue_thres = float(rules["issue_conf_thres"])
    review_thres = float(rules["review_conf_thres"])

    if not detections:
        return RuleDecision(
            status="REVIEW",
            reason="画面未检出任何有效目标（可能存在遮挡、过暗或非巡检场景），建议人工复核",
            issues=[],
        )

    confirmed: dict[str, list[float]] = {}
    suspected: dict[str, list[float]] = {}

    # 统一使用 float32 精度比较，既消除 ONNX float32(0.45) 误差，又不会把 0.449995 误判为 ISSUE
    issue_f32 = np.float32(issue_thres)
    review_f32 = np.float32(review_thres)
    for det in detections:
        if det.class_name not in violation_set:
            continue
        conf_f32 = np.float32(det.confidence)
        if conf_f32 >= issue_f32:
            confirmed.setdefault(det.class_name, []).append(det.confidence)
        elif conf_f32 >= review_f32:
            suspected.setdefault(det.class_name, []).append(det.confidence)

    if confirmed:
        issues = [
            {
                "type": cname,
                "label_zh": zh_labels.get(cname, cname),
                "count": len(scores),
                "max_confidence": round(max(scores), 4),
                "severity": "CONFIRMED",
            }
            for cname, scores in sorted(confirmed.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        summary = "、".join(f"{it['label_zh']}({it['count']}处)" for it in issues)
        return RuleDecision(status="ISSUE", reason=f"检出明确安全防护异常：{summary}", issues=issues)

    if suspected:
        issues = [
            {
                "type": cname,
                "label_zh": zh_labels.get(cname, cname),
                "count": len(scores),
                "max_confidence": round(max(scores), 4),
                "severity": "SUSPECTED",
            }
            for cname, scores in sorted(suspected.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        ]
        summary = "、".join(f"{it['label_zh']}({it['count']}处)" for it in issues)
        return RuleDecision(
            status="REVIEW",
            reason=f"仅检出低置信度疑似异常（{summary}），建议人工复核",
            issues=issues,
        )

    return RuleDecision(
        status="NO_ISSUE_FOUND",
        reason=f"共检出 {len(detections)} 个常规目标，未发现指定安全防护异常",
        issues=[],
    )
