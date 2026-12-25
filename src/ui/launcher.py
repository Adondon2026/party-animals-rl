"""Start or reuse the local Web console. Called off the Tk event loop."""

import json
import os
import subprocess
import sys
import time
import webbrowser
from http.client import HTTPConnection, HTTPException
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def console_running(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=0.25)
    try:
        # Windows can retry a refused loopback connection for several seconds.
        # Distinguish a connect timeout from an unresponsive but occupied port.
        try:
            connection.connect()
        except (ConnectionRefusedError, TimeoutError):
            return False
        connection.sock.settimeout(1.5)
        connection.request("GET", "/api/config")
        response = connection.getresponse()
        if response.status == 200:
            config = json.loads(response.read(65536))
            if isinstance(config, dict) and {"capture", "action_space", "model", "train"} <= config.keys():
                return True
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        connection.close()
    raise RuntimeError(f"端口 {port} 已被占用，未识别到本地训练台。")


def open_console(port=8765):
    if not console_running(port):
        process = subprocess.Popen(
            [sys.executable, "scripts/app.py", "--no-browser", "--port", str(port)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        deadline = time.monotonic() + 8
        while not console_running(port):
            if process.poll() is not None or time.monotonic() >= deadline:
                raise RuntimeError("训练台启动失败，请双击 start_web.bat 查看详情。")
            time.sleep(0.1)
    url = f"http://127.0.0.1:{port}/"
    if not webbrowser.open(url):
        raise RuntimeError(f"请手动打开 {url}")
