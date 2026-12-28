"""Run the browser-console behavior test without external services."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_console_auth_status_and_stream_completion():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is not installed")
    script = Path(__file__).with_name("web_ui_console.cjs")
    result = subprocess.run(  # noqa: S603 - fixed local test script, no shell
        [node, str(script)], capture_output=True, text=True, timeout=15, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "UI source synthetic auth/status/SSE checks: PASS" in result.stdout
