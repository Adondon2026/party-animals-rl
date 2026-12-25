"""Local-only HTTP API and allowlisted offline assets."""

import json
import re
import shutil
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from src.common.schema import DEFAULT_CONFIG, load_config
from .jobs import Conflict, Jobs

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name("static")
SOURCES = ("raw", "dagger")
FILES = ("meta.json", "actions.jsonl", "video.mp4")
ASSETS = {"/": "text/html", "/app.js": "text/javascript", "/style.css": "text/css",
          "/icons.svg": "image/svg+xml"}


def is_local(path):
    return not path.is_symlink() and not path.is_junction()


def frame_count(path):
    # The session contract numbers actions contiguously from zero.
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 8192))
        lines = stream.read().splitlines()
    return int(json.loads(lines[-1])["frame_idx"]) + 1 if lines else 0


def positive_int(value, label, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{label} 必须在 1 到 {maximum} 之间。")
    return value


class Console:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.data = self.root / "data"
        self.models = self.root / "checkpoints"
        self.jobs = Jobs(self.root)
        self.inference = Lock()
        self.diagnostics = None
        self.model_id = None

    def recordings(self):
        if not is_local(self.data):
            return
        for source in SOURCES:
            base = self.data / source
            if not is_local(base):
                continue
            for folder in base.glob("session_*"):
                if (folder.is_dir() and is_local(folder)
                        and all((folder / name).is_file() and is_local(folder / name) for name in FILES)):
                    yield f"{source}/{folder.name}", folder

    def library(self):
        sessions = []
        for key, folder in self.recordings():
            try:
                meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
                frames = frame_count(folder / "actions.jsonl")
                seconds = frames / positive_int(meta["fps"], "FPS", 10000)
                size = sum((folder / name).stat().st_size for name in FILES)
                sessions.append(dict(id=key, frames=frames, seconds=round(seconds, 2),
                                     size_mb=round(size / 1048576, 2), notes=str(meta.get("notes", ""))))
            except (OSError, ValueError, KeyError, TypeError):
                continue
        sessions.sort(key=lambda row: row["id"].split("/")[1], reverse=True)
        checkpoints = sorted(p.name for p in self.models.glob("*.pt")
                             if is_local(self.models) and is_local(p) and p.is_file())
        return dict(sessions=sessions, checkpoints=checkpoints)

    def session(self, key):
        if isinstance(key, str) and key in (folders := dict(self.recordings())):
            return folders[key]
        raise ValueError("找不到已保存的录像，请刷新列表。")

    def checkpoint(self, name):
        if not isinstance(name, str) or not re.fullmatch(r"[\w-][\w.-]{0,95}\.pt", name):
            raise ValueError("模型名须以 .pt 结尾，只能使用文字、数字、点、下划线和短横线。")
        path = self.models / name
        if path.is_reserved() or not is_local(self.models) or not is_local(path):
            raise ValueError("模型路径无效。")
        return path

    def existing(self, body):
        path = self.checkpoint(body.get("checkpoint"))
        if not path.is_file():
            raise ValueError("请先选择已保存的模型。")
        return path

    def train(self, body):
        sources = body.get("sources")
        if not isinstance(sources, list) or not sources or any(s not in SOURCES for s in sources):
            raise ValueError("请至少选择一个录像来源。")
        epochs = positive_int(body.get("epochs"), "训练轮数", 1000)
        batch = positive_int(body.get("batch_size"), "批次大小", 1024)
        output = self.checkpoint(body.get("output"))
        if output.exists():
            raise Conflict("模型名已存在，请使用新的文件名。")
        available = {key.split("/")[0] for key, _ in self.recordings()}
        roots = [str(self.data / s) for s in SOURCES if s in sources and s in available]
        if not roots:
            raise ValueError("所选来源中还没有录像，请先录制一局。")
        work = tempfile.TemporaryDirectory(prefix="bc-metrics-")
        try:
            metrics = Path(work.name) / "metrics.jsonl"
            args = [str(ROOT / "scripts/train_bc.py"), "--data-root", *roots, "--epochs", str(epochs),
                    "--batch-size", str(batch), "--output", str(output), "--metrics-file", str(metrics)]
            self.jobs.start("train", args, work, metrics)
        except Exception:
            work.cleanup()
            raise

    def release_model(self):
        if self.diagnostics and hasattr(self.diagnostics, "close"):
            self.diagnostics.close()
        self.diagnostics = self.model_id = None

    def inspect(self, body):
        idx = body.get("frame_idx")
        if type(idx) is not int or idx < 0:
            raise ValueError("帧序号无效。")
        if not self.inference.acquire(blocking=False):
            raise Conflict("正在处理上一帧，请稍后重试。")
        try:
            with self.jobs.lock:
                self.jobs.require_idle()
                folder = self.session(body.get("session"))
                model = self.existing(body)
                if idx >= frame_count(folder / "actions.jsonl"):
                    raise ValueError("帧序号超出录像范围。")
            try:
                from src.model.diagnostics import SessionDiagnostics
            except ImportError as exc:
                raise ValueError(f"诊断模块尚未就绪，请检查模型组件和依赖。{exc}") from exc
            key = model, model.stat().st_mtime_ns
            if key != self.model_id:
                self.release_model()
                self.diagnostics = SessionDiagnostics(checkpoint_path=str(model),
                                                      config_path=str(DEFAULT_CONFIG), device="auto")
                self.model_id = key
            return self.diagnostics.inspect_frame(session_dir=str(folder), frame_idx=idx)
        finally:
            self.inference.release()

    def action(self, route, body):
        if route == "/api/inspect":
            return self.inspect(body)
        kind = body.get("kind")
        with self.jobs.lock:
            if route == "/api/stop":
                self.jobs.stop(kind)
                return {"ok": True}
            self.jobs.require_idle()
            if self.inference.locked():
                raise Conflict("正在诊断画面，请稍后再试。")
            self.release_model()
            if route == "/api/delete":
                folder = self.session(body.get("session"))
                if set(x.name for x in folder.iterdir()) != set(FILES):
                    raise ValueError("录像目录包含其他文件，已取消删除。")
                shutil.rmtree(folder)
                self.jobs.revision += 1
            elif route != "/api/start":
                raise ValueError("未知请求。")
            elif kind == "record":
                notes = body.get("notes", "")
                if not isinstance(notes, str) or len(notes) > 200:
                    raise ValueError("备注最多 200 字。")
                self.jobs.start(kind, ["scripts/record.py", f"--notes={notes}"])
            elif kind == "train":
                self.train(body)
            elif kind == "play":
                args = ["scripts/play.py", "--checkpoint", str(self.existing(body))]
                if body.get("dagger") is True:
                    args.append("--record-dagger")
                self.jobs.start(kind, args)
            else:
                raise ValueError("未知任务。")
        return {"ok": True}


class Server(ThreadingHTTPServer):
    # Windows SO_REUSEADDR can otherwise bind a second service to the same port.
    allow_reuse_address = False

    def __init__(self, port=8765, root=ROOT):
        self.console = Console(root)
        super().__init__(("127.0.0.1", port), Handler)

    def server_close(self):
        self.console.jobs.close()
        with self.console.inference:
            self.console.release_model()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self, status, data, mime="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; "
                         "frame-ancestors 'none'; base-uri 'none'; object-src 'none'")
        self.end_headers()
        self.wfile.write(data)

    def handle_request(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or (
                self.headers.get("Origin", f"http://{host}") != f"http://{host}"):
            return self.respond(403, {"error": "仅限本机同源访问。"})
        path = urlsplit(self.path).path
        app = self.server.console
        if self.command == "POST":
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError("仅接受 JSON 请求。")
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict):
                raise ValueError("请求格式无效。")
            if path == "/api/shutdown":
                # A server launched from pythonw has no terminal to close.
                with app.jobs.lock:
                    app.jobs.require_idle()
                    if app.inference.locked():
                        raise Conflict("正在处理画面，请稍后退出。")
                    app.jobs.closed = True
                self.respond(200, {"ok": True})
                self.server.shutdown()
                return
            return self.respond(200, app.action(path, body))
        if path == "/api/config":
            return self.respond(200, load_config())
        if path == "/api/sessions":
            return self.respond(200, app.library())
        if path == "/api/state":
            state = app.jobs.state()
            # A separate recorder publishes by directory rename, outside this Jobs instance.
            folders = [app.data / name for name in SOURCES] + [app.models]
            state["library_stamp"] = [str(p.stat().st_mtime_ns) if p.is_dir() else "" for p in folders]
            return self.respond(200, state)
        if path in ASSETS:
            file = STATIC / (path[1:] or "index.html")
            return self.respond(200, file.read_bytes(), ASSETS[path])
        self.respond(404, {"error": "未找到页面。"})

    def do_GET(self):
        try:
            self.handle_request()
        except Conflict as exc:
            self.respond(409, {"error": str(exc)})
        except ValueError as exc:
            self.respond(400, {"error": str(exc)})
        except ConnectionError:
            pass
        except Exception as exc:
            self.respond(500, {"error": f"操作失败，请检查日志和所选文件。{exc}"})

    do_POST = do_GET
