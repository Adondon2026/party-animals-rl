"""Visual round boundaries for the two-team HUD. Frame intervals are [start, stop)."""

import base64
import math
import shutil
from dataclasses import dataclass, replace
from html import escape
from itertools import groupby
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from src.common.schema import SessionMeta, iter_actions


@dataclass(frozen=True, slots=True)
class Cue:
    hud: bool
    ready: bool = False
    go: bool = False
    result: bool = False


@dataclass(frozen=True)
class Segment:
    start: int
    stop: int
    episode_id: int
    reason: str

    @property
    def label(self):
        return "gameplay" if self.episode_id else "non_gameplay"

    @property
    def count(self):
        return self.stop - self.start


def frame_cue(frame):
    """Measure fixed HUD geometry in normalized 320x180 coordinates, not player motion."""
    if frame.shape[:2] != (180, 320):
        frame = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Two dark strips with bright team icons on the left and pips inside.
    edges = gray[[5, 9, 13, 17], 142:178].mean()
    icons = min(gray[7:9, 142:145].max(), gray[14:16, 142:145].max())
    inside = gray[[7, 8, 14, 15], 141:179].mean()
    hud = edges < 115 and icons > 140 and inside - edges > 12

    # READY and GO have similar height but very different widths.
    white = gray[80:99, 116:204] > 232
    center = white[:, 24:64].mean()
    sides = (white[:, :24].mean() + white[:, 64:].mean()) / 2
    ready = center > .22 and sides > .25
    go = center > .42 and sides < .16

    # Red/blue team cards can swap order. Check the leading edge during
    # slide-in too, so the first visible results frame is excluded.
    result = False
    for x in (slice(1, 16), slice(10, 52)):
        top = frame[68:74, x].mean(axis=(0, 1))
        bottom = frame[98:104, x].mean(axis=(0, 1))
        if (top[2] - top[0]) * (bottom[2] - bottom[0]) < -2500 and gray[76:82, x].mean() > 175:
            result = True
            break
    return Cue(bool(hud), bool(ready), bool(go), result)


def _runs(flags):
    start = 0
    for active, group in groupby(flags):
        stop = start + sum(1 for _ in group)
        if active:
            yield start, stop
        start = stop


def split_rounds(cues, fps):
    """Debounce HUD loss, wait for GO after READY, then latch results until the HUD resets."""
    blocks = []
    for start, stop in _runs(c.hud for c in cues):
        if blocks and start - blocks[-1][1] <= .35 * fps:
            blocks[-1] = (blocks[-1][0], stop)
        else:
            blocks.append((start, stop))

    segments = []
    cursor = episode = 0
    gap_reason = "未见稳定的顶部双排比分栏，或仍在等待开局。"
    for first, stop in blocks:
        if stop - first < .8 * fps:
            continue
        opening = cues[first:min(stop, first + 2 * fps)]
        go = next((i for i, j in _runs(c.go for c in opening) if j - i >= .12 * fps), None)
        if go is None and any(j - i >= .12 * fps for i, j in _runs(c.ready for c in opening)):
            continue
        start = first + (go or 0)
        result = next((first + i for i, j in _runs(c.result for c in cues[first:stop])
                       if j - i >= .20 * fps), None)
        end = result if result is not None else stop
        if end - start < .8 * fps:
            continue
        if cursor < start:
            segments.append(Segment(cursor, start, 0, gap_reason))
        episode += 1
        reason = "顶部双排比分栏持续可见"
        if go is not None:
            reason += "，从中央 GO 出现时开始"
        reason += "，截至红蓝成绩卡滑入前。" if result is not None else "，短时遮挡不切局。"
        segments.append(Segment(start, end, episode, reason))
        gap_reason = ("左侧红蓝成绩卡已滑入，后续结算和转场跳过，即使顶部分数仍在。"
                      if result is not None else "顶部双排比分栏持续消失，等待下一局。")
        cursor = end
    if cursor < len(cues):
        segments.append(Segment(cursor, len(cues), 0, gap_reason))
    return segments


@dataclass
class Analysis:
    fps: int
    segments: list[Segment]
    pressed: bytearray
    moving: bytearray

    def idle(self, include_motion=True):
        """Return contiguous idle spans inside rounds only. Movement includes either axis."""
        spans = []
        for seg in self.segments:
            if not seg.episode_id:
                continue
            flags = (not self.pressed[i] and not (include_motion and self.moving[i])
                     for i in range(seg.start, seg.stop))
            for i, j in _runs(flags):
                if j - i >= math.ceil(1.5 * self.fps):
                    spans.append((seg.episode_id, seg.start + i, seg.start + j))
        return spans


def analyze_session(session):
    session = Path(session)
    meta = SessionMeta.load(session / "meta.json")
    video = cv2.VideoCapture(str(session / "video.mp4"))
    cues = []
    try:
        if not video.isOpened() or abs(video.get(cv2.CAP_PROP_FPS) - meta.fps) > .01:
            raise ValueError("Cannot open video or frame rate differs from meta.json")
        while True:
            ok, frame = video.read()
            if not ok:
                break
            cues.append(frame_cue(frame))
    finally:
        video.release()
    segments = split_rounds(cues, meta.fps)
    # Input is read only after all visual boundaries have been fixed.
    pressed, moving = bytearray(), bytearray()
    for action in iter_actions(session / "actions.jsonl"):
        pressed.append(any(action.keys) or any(action.mouse_buttons))
        moving.append(bool(action.mouse_dx or action.mouse_dy))
    if not cues or len(pressed) != len(cues):
        raise ValueError(f"Frame count mismatch: {len(cues)} video, {len(pressed)} actions")
    return Analysis(meta.fps, segments, pressed, moving)


def apply_segments(session, segments):
    """Create a non-overwriting backup, then atomically publish the complete new JSONL."""
    path = Path(session) / "actions.jsonl"
    backup = path.with_suffix(".jsonl.bak")
    with path.open("rb") as src, backup.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        actions = iter_actions(backup)
        with temp:
            cursor = 0
            for seg in segments:
                if seg.start != cursor or seg.stop <= seg.start:
                    raise ValueError("Segments must be contiguous and nonempty")
                for _ in range(seg.count):
                    record = next(actions, None)
                    if record is None:
                        raise ValueError("Not enough action records")
                    tag = int(record.quality_tag == 1) if seg.episode_id else -1
                    temp.write(replace(record, episode_id=seg.episode_id, quality_tag=tag).to_json() + "\n")
                cursor = seg.stop
            if not cursor or next(actions, None) is not None:
                raise ValueError("Incomplete segment coverage")
        try:
            Path(temp.name).replace(path)
        except OSError:
            # Google Drive FUSE mounts may reject atomic rename-over-existing.
            shutil.copyfile(temp.name, path)
    finally:
        actions.close()
        Path(temp.name).unlink(missing_ok=True)
    return backup


def clock(frame, fps):
    tenths = round(frame * 10 / fps)
    return f"{tenths // 600:02d}:{tenths % 600 / 10:04.1f}"


def _thumbnails(session, indices):
    """Decode sequentially and keep only the requested JPEGs."""
    video = cv2.VideoCapture(str(Path(session) / "video.mp4"))
    images = {}
    try:
        for i in range(max(indices) + 1):
            if not video.grab():
                raise OSError(f"Missing video frame {i}")
            if i in indices:
                ok, frame = video.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {i}")
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise OSError(f"Cannot encode thumbnail {i}")
                images[i] = base64.b64encode(jpg).decode("ascii")
    finally:
        video.release()
    return images


_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f1f4f3;color:#192e2b;
font:15px/1.65 'Segoe UI','Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:32px 24px 60px}
header,article,section{background:white;border:1px solid #dce4e1;border-radius:16px;padding:24px;margin:0 0 18px}
header{background:#102f2b;color:white;padding:30px 32px}h1,h2,h3,p,figure{margin:0}
h1{font-size:32px;margin:6px 0 18px}h2{margin:28px 0 12px;font-size:21px}h3{font-size:18px}
header small{letter-spacing:1px;color:#9ae6c1;overflow-wrap:anywhere}
.stats,.grid{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}
.stats{grid-template-columns:repeat(4,1fr);color:#bcd8cf;font-size:13px}
.stats b{display:block;font-size:26px;color:#fff;font-weight:600}
.track,.row{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.track{flex-wrap:nowrap;gap:2px;margin:18px 0 4px;border-radius:8px;overflow:hidden}
.track a{background:#a4afba;color:#102f2b;font-weight:700;text-align:center;line-height:44px;
min-width:0;overflow:hidden;text-decoration:none}.track a.play{background:#42d59a}
.track a:hover{filter:brightness(1.13)}.legend{font-size:13px;color:#c2d9d1}
.index{display:grid;grid-template-columns:repeat(auto-fit,minmax(120px,1fr));gap:8px;margin-top:18px}
.index a{font-size:13px;color:#cfdbdd;text-decoration:none;border-top:2px solid #a4afba;padding:6px 0}
.index b{display:block;color:white}.index a.play{border-color:#42d59a}.index .play b{color:#82efc2}
.badge{display:inline-block;border-radius:6px;padding:3px 9px;font-size:13px;
color:#435368;background:#e8edf1}.play .badge{color:#026445;background:#d4f8e8}
article{border-left:5px solid #a4afba;scroll-margin:12px}article.play{border-left-color:#19aa75}
article:target,section:target{outline:3px solid #289e7b}p,figcaption,footer{color:#526565;font-size:14px}
p{margin:7px 0 16px}img{width:100%;height:auto;border-radius:7px;display:block;background:#202525}
figcaption{padding-top:5px;font-size:13px}.grid strong{color:#086b4b;display:block;font-size:16px}
section h3{color:#06714c}a{color:inherit}details{margin-top:20px}summary{cursor:pointer;color:#086b4b}
details .grid{margin-top:12px}footer{padding:4px}code{font-size:13px}
@media(max-width:730px){main{padding:12px}header,article,section{padding:16px}h1{font-size:23px}
.stats{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.stats b{font-size:21px}
.track a{font-size:11px}figure{max-width:420px;margin:auto;width:100%}}
"""


def write_report(session, analysis, report):
    report = Path(report)
    if report.suffix.lower() not in (".html", ".htm"):
        raise ValueError("Report path must end with .html or .htm")
    fps, segments = analysis.fps, analysis.segments
    total = len(analysis.pressed)
    games = [s for s in segments if s.episode_id]
    kept = sum(s.count for s in games)
    idle, unpressed = analysis.idle(), analysis.idle(False)
    samples = [(s.start, (s.start + s.stop) // 2, s.stop - 1) for s in segments]
    indices = {i for group in samples for i in group}
    indices.update((i+j)//2 for _, i, j in idle + unpressed)
    images = _thumbnails(session, indices)

    def stamp(index):
        return clock(index, fps)

    def picture(index, caption):
        return (f'<figure><img loading="lazy" alt="第 {index} 帧" src="data:image/jpeg;base64,{images[index]}">'
                f'<figcaption>{caption}</figcaption></figure>')

    def evidence(spans):
        items = []
        for episode, start, stop in spans:
            caption = (f'<strong>第 {episode} 局 · {(stop-start)/fps:.2f} 秒</strong>'
                       f'{stamp(start)} – {stamp(stop)}　帧 {start}–{stop-1}')
            items.append(picture((start + stop) // 2, caption))
        return '<div class="grid">' + ''.join(items) + '</div>'

    track, index, cards = [], [], []
    for n, (seg, group) in enumerate(zip(segments, samples), start=1):
        style = "play" if seg.episode_id else "skip"
        label = f"第 {seg.episode_id} 局 · 保留" if seg.episode_id else "非对战 · 跳过"
        span = f"{stamp(seg.start)} – {stamp(seg.stop)}"
        duration = f"{seg.count/fps:.2f} 秒 · {seg.count/total:.1%}"
        active = sum(analysis.pressed[seg.start:seg.stop]) / seg.count
        track.append(f'<a href="#s{n}" class="{style}" style="flex:{seg.count}" '
                     f'title="{label}　{span}　{duration}">{n}</a>')
        title = f"第 {seg.episode_id} 局" if seg.episode_id else "非对战"
        index.append(f'<a href="#s{n}" class="{style}"><b>{n:02d}　{title}</b>{duration}</a>')
        pictures = ''.join(picture(i, f"{name}　{stamp(i)} · 帧 {i}")
                           for name, i in zip(("开头", "中间", "结尾"), group))
        cards.append(f'''<article class="{style}" id="s{n}">
          <div class="row"><h3>{n:02d}　{span}</h3><b class="badge">{label}　{seg.label}</b></div>
          <div class="row"><b>{duration}　帧 {seg.start}–{seg.stop-1}（{seg.count:,} 帧）</b>
          <span>按键活跃 {active:.1%}</span></div><p>{escape(seg.reason)}</p>
          <div class="grid">{pictures}</div></article>''')

    name = escape(Path(session).name)
    html = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>对战切片验收 · {name}</title><style>{_STYLE}</style><main>
    <header id="top"><small>{name}　 /　 {fps} FPS</small><h1>对战切片验收</h1>
    <div class="stats"><div>录像总长<b>{stamp(total)}</b>{total:,} 帧</div>
    <div>保留 · {len(games)} 局<b>{kept/fps:.2f} 秒</b>{kept:,} 帧 · {kept/total:.1%}</div>
    <div>跳过 · 非对战<b>{(total-kept)/fps:.2f} 秒</b>{total-kept:,} 帧 · {1-kept/total:.1%}</div>
    <div>完全无输入仍保留<b>{len(idle)} 段</b><a href="#idle">查看截图 ↓</a></div></div>
    <nav class="track" aria-label="按持续时间排列的切片">{''.join(track)}</nav>
    <div class="row legend"><span>00:00.0</span><span>绿色保留　灰色跳过　点击编号定位</span><span>{stamp(total)}</span></div>
    <div class="index">{''.join(index)}</div>
    </header>
    <section id="idle"><h3>静止核对　连续无操作 ≥ 1.5 秒</h3>
    <p>键盘和鼠标按钮均未按下，鼠标两轴位移均为零。以下区间只统计对战内的部分，截图取自各段中点。</p>
    {evidence(idle) if idle else '未发现符合条件的区间。'}
    <details><summary>放宽到只看按键，共 {len(unpressed)} 段，允许移动鼠标（与上方重叠）</summary>
    {evidence(unpressed)}</details></section>
    <h2>逐段核对 · {len(segments)} 个连续切片</h2>
    <p>时间按视频帧率计算，区间右端为下一段起点。帧号从 0 开始，两端均包含。按键活跃率为任意键盘键或鼠标按钮按下的帧占比。</p>
    {''.join(cards)}<footer>识别范围为双队比分栏布局。视觉判定不使用按键或鼠标活动。短于约 0.35 秒的比分栏遮挡会合并，
    成绩卡持续 0.2 秒才确认，并回溯到初现帧。写回时非对战标为 −1，对战标为 0，已有高光 1 保留。<a href="#top">回到时间轴 ↑</a></footer>
    </main></html>'''
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(html, encoding="utf-8")
