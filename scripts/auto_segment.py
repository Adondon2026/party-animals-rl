"""Inspect a recorded session. Only --apply writes labels to the original session."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.segment import analyze_session, apply_segments, clock, write_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, type=Path)
    parser.add_argument("--report", type=Path, help="Standalone HTML report")
    parser.add_argument("--apply", action="store_true", help="Back up actions.jsonl before replacing labels")
    args = parser.parse_args()
    analysis = analyze_session(args.session)
    fps = analysis.fps
    for seg in analysis.segments:
        print(f"{clock(seg.start, fps)} - {clock(seg.stop, fps)}  {seg.label:12} "
              f"episode={seg.episode_id} frames={seg.start}..{seg.stop-1} count={seg.count}")
    for episode, start, stop in analysis.idle():
        print(f"Idle retained: episode={episode} {clock(start, fps)} - {clock(stop, fps)} "
              f"({(stop-start)/fps:.2f}s)")
    if args.report:
        write_report(args.session, analysis, args.report)
        print(f"Report: {args.report}")
    if args.apply:
        backup = apply_segments(args.session, analysis.segments)
        print(f"Applied labels. Backup: {backup}")
    else:
        print("Read only: actions.jsonl unchanged.")


if __name__ == "__main__":
    main()
