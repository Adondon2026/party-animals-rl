"use strict";
const $ = id => document.getElementById(id);
const all = selector => Array.from(document.querySelectorAll(selector));
const names = {record: "录制", train: "训练", play: "对战"};
const statuses = {idle: "待机", running: "运行中", stopping: "停止中", done: "已完成", failed: "异常退出", stopped: "已停止"};
const percent = n => Number.isFinite(n) ? (100 * n).toFixed(1) + "%" : "—";
let config, revision, libraryStamp, active = false, pending = false, online = false, closed = false;
let job = {}, view = "record";
let playing = false, timer, loading = false, requested = null, generation = 0;

function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
}

async function api(path, body) {
  const response = await fetch("/api/" + path, body === undefined ? {} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "请求失败");
  return data;
}

function notice(message = "") {
  $("notice").textContent = message;
  $("notice").hidden = !message;
}

function openView(name) {
  if (name !== "inspect") pause();
  view = name;
  notice();
  for (const button of all("[data-view]")) {
    const selected = button.dataset.view === name;
    $(button.dataset.view).hidden = !selected;
    if (selected) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  $("library").hidden = name !== "record";
  $("console").hidden = name === "inspect" && !active;
}

for (const button of all("[data-view]")) button.onclick = () => openView(button.dataset.view);

function fill(id, options, empty) {
  const select = $(id), old = select.value;
  select.replaceChildren(...options.map(([value, label]) => new Option(label, value)));
  if (!options.length) select.add(new Option(empty, ""));
  if (options.some(([v]) => v === old)) select.value = old;
}

function duration(seconds) {
  const whole = Math.floor(seconds);
  return [Math.floor(whole / 3600), Math.floor(whole / 60) % 60, whole % 60]
    .map(n => String(n).padStart(2, "0")).join(":");
}

async function library() {
  const {sessions, checkpoints} = await api("sessions");
  const previous = $("session").value;
  fill("session", sessions.map(s => [s.id, [s.notes, s.id].filter(Boolean).join(" · ")]), "暂无录像，请先录制");
  for (const id of ["model", "playModel"]) fill(id, checkpoints.map(c => [c, c]), "暂无模型，请先训练");
  const trained = job.epochs?.at(-1)?.checkpoint?.split(/[\\/]/).at(-1);
  $("trained").hidden = !checkpoints.includes(trained) || active;
  if (!$("trained").hidden) {
    $("trained").textContent = "已保存 " + trained + " · 查看诊断 →";
    $("trained").onclick = () => {
      $("model").value = $("playModel").value = trained;
      resetFrame();
      openView("inspect");
    };
    if (job.kind === "train" && job.status === "done" && revision !== job.revision) {
      $("model").value = $("playModel").value = trained;
    }
  }
  if (previous !== $("session").value) resetFrame();
  if (checkpoints.includes($("output").value)) {
    let v = 1;
    while (checkpoints.includes("bc_v" + v + ".pt")) v++;
    $("output").value = "bc_v" + v + ".pt";
  }
  $("total").textContent = sessions.length + " 段";
  $("empty").hidden = sessions.length > 0;
  $("rows").replaceChildren();
  for (const item of sessions) {
    const [source, name] = item.id.split("/");
    const row = el("tr");
    for (const text of [name, source === "raw" ? "原始" : "纠偏", item.frames.toLocaleString(),
        duration(item.seconds), item.size_mb.toFixed(2) + " MB", item.notes || "—"]) row.append(el("td", text));
    const actions = el("td"), inspect = el("button", "诊断"), remove = el("button", "删除", "remove");
    inspect.onclick = () => {
      $("session").value = item.id;
      resetFrame();
      openView("inspect");
      $("model").focus();
    };
    remove.onclick = async () => {
      if (!confirm("永久删除 " + item.id + " 的录像和键鼠记录？此操作无法撤销。")) return;
      try {
        await api("delete", {session: item.id});
        await library();
        notice();
      } catch (err) { notice(err.message); }
    };
    actions.append(inspect, remove);
    row.append(actions);
    $("rows").append(row);
  }
  controls();
}

$("refresh").onclick = async () => {
  notice();
  $("refresh").disabled = true;
  try { await library(); } catch (err) { notice(err.message); }
  finally { $("refresh").disabled = false; }
};

function controls() {
  const blocked = active || pending || !online || loading;
  $("quit").disabled = blocked;
  for (const form of all("form[data-kind]")) {
    const kind = form.dataset.kind, mine = job.kind === kind;
    const badge = form.querySelector(".badge");
    badge.className = "badge " + (mine ? job.status : "");
    badge.textContent = mine ? statuses[job.status] : "待机";
    if (mine && kind === "record" && job.status === "running") {
      const last = job.logs.findLast(line => /正在录制|^Saved |未找到匹配|已失焦/.test(line));
      badge.textContent = last?.startsWith("正在录制") ? "正在录制" : "等待热键";
    }
    form.querySelector(".primary").disabled = blocked || (kind === "play" && !$("playModel").value);
    form.querySelector(".stop").disabled = !mine || job.status !== "running" || pending;
    for (const field of form.querySelectorAll("input,select")) field.disabled = mine && active;
  }
  for (const b of all(".remove")) b.disabled = blocked;
  $("load").disabled = blocked || !$("session").value || !$("model").value;
  if (active) $("trained").hidden = true;
  $("load").textContent = loading && $("timeline").disabled ? "加载中…" : "加载诊断";
  $("console").hidden = view === "inspect" && !active;
}

async function command(path, body) {
  pending = true;
  controls();
  notice();
  try {
    await api(path, body);
    await update();
    if (path === "start") resetFrame();
  } catch (err) { notice(err.message); }
  finally { pending = false; controls(); }
}

for (const form of all("form[data-kind]")) {
  const kind = form.dataset.kind;
  form.onsubmit = event => {
    event.preventDefault();
    if (form.querySelector(".primary").disabled) return;
    const payload = {kind};
    if (kind === "record") payload.notes = $("notes").value.trim();
    if (kind === "play") Object.assign(payload, {checkpoint: $("playModel").value, dagger: $("dagger").checked});
    if (kind === "train") Object.assign(payload, {
      sources: all("#train input:checked").map(box => box.value),
      epochs: $("epochs").valueAsNumber, batch_size: $("batch").valueAsNumber, output: $("output").value.trim()
    });
    command("start", payload);
  };
  form.querySelector(".stop").onclick = () => command("stop", {kind});
}

function svg(tag, attrs, content) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (content !== undefined) node.textContent = content;
  return node;
}

function chart(points) {
  if (!points.length) {
    $("chart").replaceChildren(el("span", "训练开始后，这里会显示损失曲线"));
    return;
  }
  const graph = svg("svg", {viewBox: "0 0 560 210", role: "img", "aria-label": "训练损失随步数变化"});
  const maximum = Math.max(0.01, ...points) * 1.04;
  for (let tick = 0; tick <= 4; tick++) {
    const y = 20 + tick * 40;
    graph.append(svg("line", {x1: 65, x2: 540, y1: y, y2: y, stroke: "#30323d"}),
      svg("text", {x: 55, y: y + 4, fill: "#a6a9b6", "text-anchor": "end"}, (maximum * (4-tick)/4).toFixed(2)));
  }
  const xy = points.map((v, i) => [65 + i * 475 / Math.max(1, points.length - 1), 180 - v * 160 / maximum]);
  const [cx, cy] = xy.at(-1);
  graph.append(svg("polyline", {points: xy.join(" "), fill: "none", stroke: "#6de0bd", "stroke-width": 2}),
    svg("circle", {cx, cy, r: 4, fill: "#6de0bd"}),
    svg("text", {x: 540, y: 201, "text-anchor": "end", fill: "#a6a9b6"}, "最近 " + points.length + " 个采样点"));
  $("chart").replaceChildren(graph);
}

let plotted;
function metrics({steps, epochs}) {
  const step = steps.at(-1), epoch = epochs.at(-1);
  const current = (epoch?.epoch || 0) >= (step?.epoch || 0) ? epoch : step;
  const mark = JSON.stringify([current, steps.length, epochs.length]);
  if (mark === plotted) return;
  plotted = mark;
  const done = current === epoch;
  const portion = !current ? 0 : (current.epoch - 1 + (done ? 1 : step.step / step.total_steps)) / current.total_epochs;
  $("progress").value = portion;
  $("progressText").textContent = percent(portion);
  $("step").textContent = !current ? "等待训练" : done ? "本轮已完成" : "步数 " + step.step + " / " + step.total_steps;
  $("epoch").textContent = current ? current.epoch + " / " + current.total_epochs : "—";
  $("mem").textContent = step?.gpu_mem_mb?.toFixed(0) ?? "—";
  $("keyAcc").textContent = percent(epoch?.key_acc);
  $("mouseAcc").textContent = percent(epoch?.mouse_acc);
  $("loss").textContent = (current?.train_loss ?? current?.loss)?.toFixed(4) ?? "—";
  chart(steps.length ? steps.map(s => s.loss) : epochs.map(e => e.train_loss));
}

async function update() {
  job = await api("state");
  if (!online) notice();
  online = true;
  active = ["running", "stopping"].includes(job.status);
  $("connection").className = "online";
  $("connection").textContent = active ? names[job.kind] + " · " + statuses[job.status] : "本地已连接";
  $("logKind").textContent = job.kind ? names[job.kind] + " · " + statuses[job.status] : "本地终端";
  const logs = $("logs"), text = job.logs.join("\n") || "等待启动任务…";
  if (logs.textContent !== text) {
    const follow = logs.scrollHeight - logs.scrollTop - logs.clientHeight < 25;
    logs.textContent = text;
    if (follow) logs.scrollTop = logs.scrollHeight;
  }
  if (active) pause();
  metrics(job);
  controls();
  const stamp = job.library_stamp?.join("/");
  if (revision !== job.revision || libraryStamp !== stamp) {
    const next = job.revision;
    await library();
    revision = next;
    libraryStamp = stamp;
  }
}

async function poll() {
  if (closed) return;
  try {
    if (!config) {
      config = await api("config");
      const cap = config.capture;
      for (const node of all("[data-key]")) node.textContent = cap.hotkeys[node.dataset.key].toUpperCase();
      $("captureInfo").textContent = cap.resolution.join(" × ") + " · " + cap.fps + " FPS";
      $("epochs").value = config.train.epochs;
      $("batch").value = config.train.batch_size;
    }
    if (!pending) await update();
  } catch (err) {
    online = false;
    $("connection").className = "offline";
    $("connection").textContent = "连接中断";
    pause();
    controls();
    notice("本地服务连接中断，请确认启动窗口仍在运行。对战中请按 F12 急停。");
  } finally { if (!closed) setTimeout(poll, active ? 650 : 1600); }
}

$("chartSize").onclick = () => {
  const wide = $("train").classList.toggle("wide");
  $("chartSize").textContent = wide ? "恢复布局" : "放大曲线";
};

$("quit").onclick = async () => {
  if (!confirm("退出本地训练台并释放模型内存？录制球会继续独立运行。")) return;
  pause();
  try {
    await api("shutdown", {});
    closed = true;
    online = false;
    controls();
    $("connection").textContent = "已退出";
    $("connection").className = "";
    notice("训练台已退出，可以关闭此页面。需要时可从录制球重新打开。");
  } catch (err) { notice(err.message); }
};

function actions(target, data, predicted) {
  const motion = el("div", undefined, "motion");
  const dx = data.mouse_dx, dy = data.mouse_dy;
  const arrow = svg("svg", {viewBox: "-24 -24 48 48", "aria-label": "鼠标方向"});
  if (dx || dy) arrow.append(svg("path", {
    d: "M-15 0H15M7 -8L15 0L7 8", transform: "rotate(" + Math.atan2(dy, dx)*180/Math.PI + ")", "stroke-width": 3
  }));
  else arrow.append(svg("circle", {cx: 0, cy: 0, r: 3, fill: "currentColor"}));
  motion.append(arrow, el("span", "鼠标位移  X " + dx + "  ·  Y " + dy + " px"));
  const keys = el("div", undefined, "actions");
  const labels = {left: "左键", right: "右键", middle: "中键"};
  for (const k of config.action_space.keys) labels[k.name] = k.key.toUpperCase();
  const values = {...data.keys, ...data.mouse_buttons};
  const probabilities = {...data.key_probs, ...data.mouse_button_probs};
  for (const [key, flag] of Object.entries(values)) {
    const button = el("div", labels[key] ?? key, flag ? "key active" : "key");
    if (predicted) {
      const bar = el("progress");
      bar.value = probabilities[key];
      bar.setAttribute("aria-label", labels[key] + " 按下概率");
      button.append(el("span", percent(probabilities[key])), bar);
    } else button.append(el("span", flag ? "按下" : "松开"));
    keys.append(button);
  }
  $(target).replaceChildren(motion, keys);
  return values;
}

function drawFrame(data) {
  const {gt, pred, attention_summary: focus} = data;
  for (const [id, jpeg] of [["raw", data.raw_jpeg_b64], ["heat", data.overlay_jpeg_b64]]) {
    $(id).src = "data:image/jpeg;base64," + jpeg;
    $(id).hidden = false;
  }
  $("episode").textContent = "第 " + (gt.episode_id + 1) + " 局" + (gt.quality_tag === 1 ? " · 高光" : "");
  $("method").textContent = focus.method === "feature_energy" ? "特征激活热力图" : "Grad-CAM 热力图";
  $("focus").textContent = "集中度 " + percent(focus.concentration);
  $("timeline").disabled = false;
  $("frame").max = data.total_frames - 1;
  $("frame").value = data.frame_idx;
  $("frameNo").textContent = (data.frame_idx + 1) + " / " + data.total_frames + " 帧";
  const real = actions("actual", gt, false), model = actions("pred", pred, true);
  const matched = Object.keys(real).filter(k => real[k] === model[k]).length;
  $("hits").textContent = "按键一致 " + matched + " / " + Object.keys(real).length;
}

function pause() {
  clearTimeout(timer);
  playing = false;
  $("auto").textContent = "播放";
}

function resetFrame() {
  generation++;
  requested = null;
  pause();
  $("timeline").disabled = true;
  $("raw").hidden = $("heat").hidden = true;
  $("actual").textContent = $("pred").textContent = "等待加载";
  $("episode").textContent = $("hits").textContent = "";
  $("focus").textContent = "集中度 —";
  $("method").textContent = "Grad-CAM 热力图";
  $("frame").value = $("frame").max = 0;
  $("frameNo").textContent = "0 / 0 帧";
  controls();
}

// Keep a single inference request in flight. Rapid scrubbing only queues the last position.
async function seek(index) {
  requested = index;
  if (loading) return;
  loading = true;
  controls();
  notice();
  try {
    while (requested !== null) {
      const token = generation, frame_idx = requested;
      requested = null;
      const result = await api("inspect", {session: $("session").value, checkpoint: $("model").value, frame_idx});
      if (token === generation && requested === null) drawFrame(result);
    }
    const frame = $("frame");
    if (playing && frame.valueAsNumber < Number(frame.max)) timer = setTimeout(() => seek(frame.valueAsNumber + 1), 95);
    else pause();
  } catch (err) {
    pause();
    requested = null;
    notice(err.message);
  } finally {
    loading = false;
    controls();
  }
}

$("selectFrame").onsubmit = e => { e.preventDefault(); pause(); seek(0); };
$("model").onchange = $("session").onchange = resetFrame;
$("frame").oninput = e => { pause(); seek(e.target.valueAsNumber); };
for (const [id, delta] of [["prev", -1], ["next", 1]]) $(id).onclick = () => {
  pause();
  $("frame").value = $("frame").valueAsNumber + delta;
  seek($("frame").valueAsNumber);
};
$("auto").onclick = () => {
  if (playing) return pause();
  playing = true;
  $("auto").textContent = "暂停";
  const frame = $("frame");
  seek(frame.value === frame.max ? 0 : frame.valueAsNumber + 1);
};
document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
controls();
poll();
