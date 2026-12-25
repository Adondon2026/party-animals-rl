"""Run from the project root with python scripts/record.py [--dry-run]."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capture.recorder import dry_run, record
from src.common.schema import DEFAULT_CONFIG, load_config


def main():
    parser = argparse.ArgumentParser(description="Windows 游戏窗口录制，F9 启停，F12 退出")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dry-run", action="store_true", help="合成画面自测 3 秒，不监听输入")
    parser.add_argument("--autostart", action="store_true", help="启动后自动等待游戏窗口并开始首段录制")
    parser.add_argument("--notes", default="")
    parser.add_argument("--output-dir", type=Path, help="覆盖输出路径，自测默认写入 data/dry-run")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fullscreen", action="store_true", help="无匹配的可见窗口时允许录制主屏")
    group.add_argument("--region", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                       help="无匹配的可见窗口时允许录制指定区域")
    args = parser.parse_args()
    if args.region and min(args.region[2:]) <= 0:
        parser.error("区域的宽高必须大于零")
    config = load_config(args.config)
    cap = config["capture"]
    output = ROOT / cap["output_dir"]
    if args.dry_run:
        output = output.parent / "dry-run"
    cap["output_dir"] = args.output_dir or output
    if args.dry_run:
        dry_run(config, args.notes)
    else:
        record(config, args.notes, "desktop" if args.fullscreen else args.region,
               autostart=args.autostart)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
