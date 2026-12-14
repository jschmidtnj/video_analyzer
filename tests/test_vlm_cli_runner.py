"""Tests for the Antigravity CLI (`agy`) VLM backend in video_analyzer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_analyzer.vlm import AgyCliAnalyzer, _extract_agy_json_payload


def test_extract_agy_json_payload_handles_envelopes_and_fences() -> None:
    env = json.dumps(
        {"response": '```json\n{"summary": "ok"}\n```', "stats": {"input_tokens": 120, "output_tokens": 30}}
    )
    text, stats = _extract_agy_json_payload(env)
    assert json.loads(text) == {"summary": "ok"}
    assert stats == {"input_tokens": 120, "output_tokens": 30}

    # Diagnostic lines before JSON envelope
    noisy = 'objc[123]: warning\n{"structured_output": {"summary": "clean"}, "usage": {"input_tokens": 50}}'
    text2, stats2 = _extract_agy_json_payload(noisy)
    assert json.loads(text2) == {"summary": "clean"}
    assert stats2 == {"input_tokens": 50}


def test_agy_cli_analyzer_describe_photo_360() -> None:
    seen_cmds: list[list[str]] = []

    def fake_run(cmd: list[str], capture_output: bool = True, text: bool = True, check: bool = False):
        seen_cmds.append(cmd)
        # Verify the temp image and schema files actually exist on disk during the agy call
        schema_idx = cmd.index("--json-schema") + 1
        assert Path(cmd[schema_idx]).exists()
        add_dir_idx = cmd.index("--add-dir") + 1
        tmp_dir = Path(cmd[add_dir_idx])
        assert (tmp_dir / "sheet_00.jpg").exists()

        payload = {
            "summary": "A person stands on a rocky coastal overlook.",
            "activity": "viewing coastline",
            "mount": "handheld",
            "env": "coastal cliff overlook",
            "light": "daylight",
            "tags": ["coast", "overlook", "ocean"],
            "objs": [
                {
                    "lbl": "person",
                    "desc": "person standing near cliff edge",
                    "prom": "primary",
                    "face": True,
                    "yaw": 10.0,
                    "pitch": -2.0,
                    "w": 20.0,
                    "h": 45.0,
                }
            ],
        }
        envelope = {
            "response": json.dumps(payload),
            "stats": {"input_tokens": 800, "output_tokens": 90, "thinking_tokens": 40},
        }
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps(envelope), stderr="")

    with (
        patch("video_analyzer.vlm_cli.shutil.which", return_value="/usr/local/bin/agy"),
        patch("video_analyzer.vlm_cli.subprocess.run", side_effect=fake_run),
    ):
        analyzer = AgyCliAnalyzer(model="gemini-4-hydrogen", thinking_level="LOW")
        sheet = np.zeros((120, 240, 3), dtype=np.uint8)
        res = analyzer.describe_photo_360(sheet, yolo_objects=[])

    assert res.summary == "A person stands on a rocky coastal overlook."
    assert res.activity == "viewing coastline"
    assert len(res.objs) == 1
    assert res.objs[0].prom == "primary"
    assert analyzer.total_usage.calls == 1
    assert analyzer.total_usage.input_tokens == 800
    assert analyzer.total_usage.output_tokens == 90
    assert analyzer.total_usage.thought_tokens == 40
    assert "--effort" in seen_cmds[0]
    assert seen_cmds[0][seen_cmds[0].index("--effort") + 1] == "low"
