"""
端-云协同轻量桥接脚本：监听 EventCamera 边缘端抓拍目录，将新抓拍的人员/告警图片
异步推送至 VisionQA Copilot 服务端 (POST /api/inspections)，实现：
  1. 零侵入：无需修改 EventCamera 任何 C++ 核心代码；
  2. 幂等防重：以图片内容 SHA-256 哈希作为固定 request_id，重传绝不重复入库；
  3. 断网容错：推送失败保留本地队列，网络恢复后自动重试，不阻塞端侧主画面。

运行示例：
  # 单次扫描演示
  .venv-app/bin/python tools/eventcamera_bridge.py --watch-dir /path/to/captures --once
  # 常驻监听（每 2 秒扫描一次）
  .venv-app/bin/python tools/eventcamera_bridge.py --watch-dir /path/to/captures --server-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import httpx

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_request_id(image_path: Path) -> str:
    """用图片内容 SHA-256 前 24 位生成确定性 request_id，确保同一张图多次重试绝对幂等。"""
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()[:24]
    return f"ec-{digest}"


class EventCameraBridge:
    """轻量级边缘抓拍目录 -> VisionQA Copilot 推送桥接器。"""

    def __init__(
        self,
        *,
        watch_dir: str | Path,
        server_url: str = "http://127.0.0.1:8000",
        state_path: str | Path = "data/bridge_state.json",
        client: Any | None = None,
    ) -> None:
        self.watch_dir = Path(watch_dir)
        self.server_url = server_url.rstrip("/")
        self.state_path = Path(state_path)
        self._external_client = client
        self.sent_ids: set[str] = self._load_state()

    def _load_state(self) -> set[str]:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                return set(data.get("sent_request_ids", []))
            except Exception:
                return set()
        return set()

    def _save_state(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(
            json.dumps({"sent_request_ids": sorted(self.sent_ids)}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def scan_once(self) -> dict[str, int]:
        """扫描一次目录，推送未发送的图片；单张失败不影响其他图片，留待下轮自动重试。"""
        summary = {"scanned": 0, "uploaded_new": 0, "dedup_hit": 0, "skipped_local": 0, "failed": 0}
        if not self.watch_dir.exists():
            return summary

        images = sorted(p for p in self.watch_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        summary["scanned"] = len(images)

        own_client = self._external_client is None
        client = httpx.Client(timeout=15.0) if own_client else self._external_client
        try:
            for img_path in images:
                try:
                    req_id = compute_request_id(img_path)
                    if req_id in self.sent_ids:
                        summary["skipped_local"] += 1
                        continue
                    captured_at = datetime.fromtimestamp(img_path.stat().st_mtime).isoformat(timespec="seconds")
                    with img_path.open("rb") as fh:
                        resp = client.post(
                            f"{self.server_url}/api/inspections",
                            files={"file": (img_path.name, fh, "image/jpeg")},
                            data={"request_id": req_id, "captured_at": captured_at},
                        )
                    if resp.status_code == 200:
                        body = resp.json()
                        created = bool(body.get("created", True))
                        insp = body.get("inspection") or {}
                        self.sent_ids.add(req_id)
                        self._save_state()
                        if created:
                            summary["uploaded_new"] += 1
                        else:
                            summary["dedup_hit"] += 1
                        print(
                            f"[Bridge OK] {img_path.name} -> id={insp.get('id')} "
                            f"status={insp.get('status')} created={created} req_id={req_id}"
                        )
                    else:
                        summary["failed"] += 1
                        print(f"[Bridge RETRY] {img_path.name} HTTP {resp.status_code}: {resp.text[:120]}")
                except Exception as exc:
                    summary["failed"] += 1
                    print(f"[Bridge RETRY] {img_path.name} 网络/连接异常 ({type(exc).__name__})，留待下轮重试")
        finally:
            if own_client:
                client.close()
        return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="EventCamera -> VisionQA Copilot 轻量端云协同桥接器")
    parser.add_argument("--watch-dir", required=True, help="EventCamera 抓拍图片输出目录")
    parser.add_argument("--server-url", default="http://127.0.0.1:8000", help="VisionQA Copilot 服务地址")
    parser.add_argument("--state-path", default="data/bridge_state.json", help="本地已发送状态记录文件")
    parser.add_argument("--interval", type=float, default=2.0, help="常驻轮询间隔（秒）")
    parser.add_argument("--once", action="store_true", help="仅扫描一次后退出")
    args = parser.parse_args()

    watch_abs = Path(args.watch_dir).resolve()
    if not watch_abs.exists() or not watch_abs.is_dir() or not os.access(watch_abs, os.R_OK):
        raise SystemExit(f"错误：监听目录不存在或无读取权限: {watch_abs}")

    bridge = EventCameraBridge(watch_dir=watch_abs, server_url=args.server_url, state_path=args.state_path)
    if args.once:
        res = bridge.scan_once()
        print("扫描汇总:", json.dumps(res, ensure_ascii=False))
        if res["scanned"] == 0:
            print(f"提示：目录 {watch_abs} 当前无单帧图片（若对接 EventCamera，请确认已开启单帧原图导出，而非 --no-evidence 模式）")
        return

    print(f"开始监听目录: {watch_abs} -> {args.server_url} (轮询间隔 {args.interval}s)")
    while True:
        bridge.scan_once()
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
