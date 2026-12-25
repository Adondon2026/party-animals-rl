# 猛兽派对（Party Animals）端到端模仿学习与强化学习项目规范

## 1. 项目目标
构建一套面向《猛兽派对》（Party Animals，键鼠操作）的本地低延迟端到端视觉-动作 AI 系统：
1. **无感采集**：玩家正常游玩时后台静默录制低开销视频帧 + 毫秒级键鼠动作流。
2. **行为克隆（BC）起步**：使用玩家录像训练轻量级时序视觉-动作模型，学会走位、抓扔、飞踢、立回等操作习惯。
3. **纠偏与离线 RL 进阶**：支持人工接管纠偏（DAgger）与基于对局表现的加权模仿/离线强化学习，最终在自定义房间实现本地实时（20~30+ FPS）自动对战。

## 2. 硬件与环境约束（必须严格遵守）
- **OS**：Windows
- **CPU**：AMD Ryzen 9 8940HX
- **GPU**：NVIDIA GeForce RTX 5060 Laptop GPU（8 GB 显存，Blackwell 架构，需注意 PyTorch/CUDA 12.8+ 兼容性）
- **RAM**：16 GB（不可将大量未压缩图像常驻内存，必须流式落盘与流式读取）
- **Disk**：C 盘剩余约 53.5 GB（严禁保存未压缩散图帧；录屏必须使用高效视频编码，目标码率控制在每小时 200~600 MB）
- **Python**：3.13.5（如需使用 venv，统一建立在项目根目录 `.venv`，或明确兼容 Python 3.13 / 指定推荐 Python 版本）

## 3. 安全与合规红线
- **严禁读取或修改游戏内存**，仅使用纯视觉屏幕采集 + 标准输入事件。
- **实时控制必须具备硬件级/全局急停热键**（如 `F12` 或 `Esc` 组合键），随时一键释放所有按键并把控制权交还人类。
- 所有测试与自动游玩仅面向**自定义房间（人机/好友房）**。

## 4. 目录与岗位所有权划分（严禁越界修改）
```text
.
├── docs/
│   └── PROJECT_SPEC.md          # 主控维护的项目总规范与数据契约
├── configs/
│   └── default.yaml             # 公共默认配置（键位映射、采样率、分辨率等）
├── data/                        # 原始录像与训练集目录（.gitignore 忽略大文件）
├── src/
│   ├── common/                  # 公共 schema / 键位定义 / 工具函数（由岗位 2 主导设计初版，岗位 1 复用）
│   ├── capture/                 # 【岗位 1 专属】Windows 抓屏、键鼠监听、硬件编码落盘、热键启停
│   ├── control/                 # 【岗位 1 专属】低延迟键鼠输出、急停保护、实时推理主循环对接
│   ├── data/                    # 【岗位 2 专属】视频+动作对齐 Dataset、数据增强、切分与校验
│   └── model/                   # 【岗位 2 专属】轻量视觉-时序动作网络、BC/离线RL训练与推理封装
├── scripts/                     # 启动入口脚本（record.py / train.py / play.py 等）
└── tests/                       # 单元测试（按模块分文件）
```

## 5. 统一数据契约（v1）
每次录制生成一个独立 session 目录：`data/raw/session_YYYYMMDD_HHMMSS/`，包含：
1. `meta.json`：
   - `schema_version`: `"1.0"`
   - `session_id`: string
   - `created_at`: ISO-8601 timestamp
   - `fps`: int（默认 `30`）
   - `resolution`: `[width, height]`（默认 `[320, 180]`，16:9 紧凑分辨率）
   - `window_title`: string（捕获的目标窗口标题）
   - `key_bindings`: object（标准动作名 -> 实际键位，支持用户自定义覆盖）
   - `notes`: string（可选，如地图名、皮肤名）
2. `video.mp4`：
   - 固定帧率（默认 30 FPS）、320×180 分辨率、H.264 编码（优先 NVENC，不可用时平滑回退 libx264/OpenCV 编码）。
3. `actions.jsonl`：
   - 每行严格对应 `video.mp4` 的一帧（第 `frame_idx` 帧，从 0 开始连续递增），JSON 字段：
     - `frame_idx`: int
     - `ts_ms`: float（相对 session 开始的单调时钟毫秒数）
     - `keys`: list[int]（长度与 `ACTION_KEYS` 一致的 0/1 多标签按键状态向量）
     - `mouse_dx`: float（该帧周期内鼠标 X 相对位移，像素级或归一化前原始增量）
     - `mouse_dy`: float（该帧周期内鼠标 Y 相对位移）
     - `mouse_buttons`: list[int]（`[left, right, middle]`，0/1）
     - `episode_id`: int（同一 session 内通过热键标记对局切分，默认 0）
     - `human_override`: bool（采集阶段固定 `true`；后续 DAgger 纠偏阶段用于区分人工接管帧与模型自主帧）
     - `quality_tag`: int（默认 `0` 普通，`1` 高光/好操作，`-1` 失误/忽略，供后续加权 BC / Offline RL 使用）

### 默认键鼠动作空间（v1.1，匹配玩家真实键位）
标准键盘按键列表 `ACTION_KEYS`（共 6 个离散键，全部由 `configs/default.yaml` 配置，不写死）：
1. `move_w` (`W`)
2. `move_s` (`S`)
3. `move_a` (`A`)
4. `move_d` (`D`)
5. `sprint` (`Left Shift` — 疾跑)
6. `jump` (`Space` — 跳跃)

鼠标动作：
- `mouse_buttons`：`[left, right, middle]`（左键=轻按出拳/长按抓取；右键=抛/跳起后右键飞踢；中键=跑动中翻滚/静止时头槌）
- `mouse_dx`, `mouse_dy`：每帧鼠标相对位移（用于视角旋转、转圈丢人），模型侧采用 `mouse_bins` 离散分桶预测以消除“左右取平均不动”问题。

### 采样率与连招建模（v1.1）
- 默认采集与推理帧率提升至 **30 FPS（33ms/帧）**，保留跃步冲拳等快速连招的先后时序。
- 模型支持 **历史动作反馈（`use_prev_action: true`）** 与 **动作分块预测（`action_chunk_size: 4`）**，一次预测未来 4 帧（约 133ms）的连贯动作包，解决长按断档、连招脱节与转圈抽搐问题。

## 6. 工程原则（写给所有常驻 Codex 员工）
- **拒绝过度设计与防御性冗余**：代码清晰、直接、可运行优先，不写用不到的抽象层。
- **严守文件边界**：只修改自己岗位负责的目录；如需修改契约，先向主控汇报对齐。
- **每阶段必须带可运行验证**：交付时给出明确的命令与自测结果（不依赖真实启动《猛兽派对》也能完成离线/合成数据自测）。
