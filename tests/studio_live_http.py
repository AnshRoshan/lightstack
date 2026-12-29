"""Opt-in real loopback HTTP smoke: ``python tests/studio_live_http.py``.

No browser, model artifacts, downloads, user files, inference, or indexing.
The CLI process, synthetic input and local stores are disposable. Requires
installed LightStack development/core dependencies and local TCP sockets.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import select
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _request(port, path, *, token=None, method="GET", payload=None, content_type=None):
    headers = {} if token is None else {"Authorization": f"Bearer {token}"}
    if content_type:
        headers["Content-Type"] = content_type
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        connection.request(method, path, body=payload, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    finally:
        connection.close()


def run():
    with (
        tempfile.TemporaryDirectory(prefix="lightstack-studio-http-") as temp,
        socket.socket() as sentinel,
    ):
        root = Path(temp)
        sentinel.bind(("127.0.0.1", 0))
        sentinel.listen(4)  # If contacted, fail; there is no model or responding service.
        endpoint = f"http://127.0.0.1:{sentinel.getsockname()[1]}/v1"
        token = secrets.token_hex(32)
        cfg = {
            "mode": "local",
            "runtime": {"offline": True},
            "embedding": {"provider": "openai-compatible", "base_url": endpoint, "model": "unused"},
            "llm": {"provider": "ollama", "base_url": endpoint, "model": "unused"},
            "rerank": {"provider": "none"},
            "graph": {"enabled": False},
            # Leave cache, recall and memory at their defaults. Status must not
            # construct an embedding provider or initialize optional local stores.
            "generation": {"trace_enabled": False},
            "databases": {},
            "ocr": {"enabled": False},
            "index": {"root": str(root / "index")},
            "server": {
                "host": "127.0.0.1",
                "port": 0,
                "uploads_enabled": True,
                "auth_token": token,
            },
        }
        config = root / "config.json"  # JSON is valid YAML; no installed model referenced.
        config.write_text(json.dumps(cfg), encoding="utf-8")
        env = os.environ.copy()
        env.pop("LIGHTSTACK_AUTH_TOKEN", None)
        env.update(
            PYTHONPATH=str(REPO / "src"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            NO_PROXY="127.0.0.1,localhost",
            no_proxy="127.0.0.1,localhost",
        )
        log_path = root / "server.log"
        with log_path.open("wb") as log:
            process = subprocess.Popen(  # noqa: S603 -- fixed CLI invocation, generated local config
                [sys.executable, "-m", "lightstack.cli", "--config", str(config), "serve"],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    match = re.search(
                        r"Uvicorn running on http://127\.0\.0\.1:(\d+)",
                        log_path.read_text(encoding="utf-8", errors="replace"),
                    )
                    if match:
                        port = int(match.group(1))
                        break
                    if process.poll() is not None:
                        raise RuntimeError("Disposable CLI exited before loopback startup")
                    time.sleep(0.05)
                else:
                    raise RuntimeError("Disposable CLI loopback startup timed out")

                def check(path, status, *, authorized=True, **kwargs):
                    actual, body = _request(
                        port, path, token=token if authorized else None, **kwargs
                    )
                    assert actual == status, f"{path}: expected HTTP {status}, got {actual}"
                    return body

                def post(path, payload, status=200, **kwargs):
                    return json.loads(
                        check(
                            path,
                            status,
                            method="POST",
                            payload=json.dumps(payload),
                            content_type="application/json",
                            **kwargs,
                        )
                    )

                assert b"LightStack" in check("/", 200, authorized=False)
                check("/api/uploads", 401, authorized=False)
                assert json.loads(check("/api/uploads", 200))["uploads"] == []
                fixture = b"name,value\nfirst,10\nsecond,20\n"
                stage_path = "/api/uploads?filename=fixture.csv"
                check(
                    stage_path,
                    401,
                    authorized=False,
                    method="POST",
                    payload=fixture,
                    content_type="application/octet-stream",
                )
                assert json.loads(check("/api/uploads", 200))["uploads"] == []
                staged = json.loads(
                    check(
                        stage_path,
                        200,
                        method="POST",
                        payload=fixture,
                        content_type="application/octet-stream",
                    )
                )
                selection = {"upload_id": staged["upload_id"]}
                post("/api/uploads/preview", selection, 401, authorized=False)
                result = post("/api/uploads/preview", selection)
                assert result["upload_id"] == selection["upload_id"]
                assert result["scope"] == "parse-and-chunk-only" and result["indexed"] is False
                assert any(
                    s["locator"]
                    == {"kind": "csv", "start_row": 2, "end_row": 2, "start_col": 1, "end_col": 2}
                    and "first" in s["excerpt"]
                    for s in result["samples"]
                )
                assert json.loads(check("/api/uploads", 200))["uploads"] == [staged]
                post("/api/uploads/discard", selection, 401, authorized=False)
                assert json.loads(check("/api/uploads", 200))["uploads"] == [staged]
                assert post("/api/uploads/discard", selection)["ok"] is True
                post("/api/uploads/preview", selection, 404)  # Discarded lease must never preview.
                assert json.loads(check("/api/uploads", 200))["uploads"] == []
                check("/api/status", 401, authorized=False)
                status = json.loads(check("/api/status", 200))
                assert status["vector_chunks"] == status["lexical_docs"] == 0
                assert status["cache_entries"] == status["recall_entries"] == 0
                assert status["memory"] == {"sessions": 0, "turns": 0}
                assert not any(
                    (root / "index" / name).exists()
                    for name in ("qcache", "recall", "memory.db", "graph.db")
                )
                assert not select.select([sentinel], [], [], 0)[0], (
                    "Configured model endpoint was contacted"
                )
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
    print(
        "PASS: actual CLI/loopback HTTP, auth, exact CSV row preview, retain/discard, stale lease, zero index counts, no configured model endpoint contact"
    )


if __name__ == "__main__":
    run()
