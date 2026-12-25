"""Launch the local console with the project virtual environment."""

import argparse
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ui.server import Server
from src.ui.launcher import console_running


def main():
    parser = argparse.ArgumentParser(description="本地 AI 训练台")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        server = Server(args.port)
    except (OSError, OverflowError) as exc:
        if not args.no_browser and 0 < args.port <= 65535:
            try:
                if console_running(args.port):
                    webbrowser.open(f"http://127.0.0.1:{args.port}/")
                    return
            except RuntimeError as error:
                parser.error(str(error))
        parser.error(f"无法启动本地服务，请检查端口是否已被占用。{exc}")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"本地 AI 训练台  {url}\n保留此窗口，按 Ctrl+C 停止全部任务并退出。", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("正在退出…")


if __name__ == "__main__":
    main()
