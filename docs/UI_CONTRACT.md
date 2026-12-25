# 本地 Web UI 控制台与视觉诊断接口契约 (v1)

## 1. 训练实时指标输出（算法端提供，UI 端消费）
`scripts/train_bc.py` 新增可选参数 `--metrics-file <path>`（JSONL 格式，逐行 flush 追加写入）：
- 每完成一个 epoch（以及可选每 N 个 step）写入一行 JSON：
  ```json
  {"event": "step", "epoch": 1, "total_epochs": 20, "step": 10, "total_steps": 80, "loss": 1.234, "key_loss": 0.45, "mouse_loss": 0.78, "lr": 0.0003, "gpu_mem_mb": 2480.0, "ts": 1735050000.0}
  {"event": "epoch_end", "epoch": 1, "total_epochs": 20, "train_loss": 0.98, "val_loss": 1.05, "key_acc": 0.86, "mouse_acc": 0.62, "elapsed_sec": 4.2, "checkpoint": "checkpoints/bc_v1.pt"}
  ```

## 2. 视觉注意力热力图与动作对比诊断（`src/model/diagnostics.py`）
供 UI 后端直接 import 调用，用于回答“模型到底有没有识别出我的皮肤/角色、动作预测准不准”：

```python
class SessionDiagnostics:
    def __init__(self, checkpoint_path: str, config_path: str = "configs/default.yaml", device: str = "auto"): ...
    def inspect_frame(self, session_dir: str, frame_idx: int) -> dict:
        """
        返回 dict:
        {
          "frame_idx": int,
          "total_frames": int,
          "overlay_jpeg_b64": str,      # 原始画面叠加 Grad-CAM / 特征激活热力图的 JPEG base64 (可直接 <img src="data:image/jpeg;base64,...">)
          "raw_jpeg_b64": str,          # 原始 320x180 画面 JPEG base64
          "gt": {
            "keys": dict[str, int],     # 如 {"move_w": 1, ...}
            "mouse_buttons": dict[str, int],
            "mouse_dx": float,
            "mouse_dy": float,
            "quality_tag": int,
            "episode_id": int
          },
          "pred": {
            "keys": dict[str, int],
            "key_probs": dict[str, float],
            "mouse_buttons": dict[str, int],
            "mouse_button_probs": dict[str, float],
            "mouse_dx": float,
            "mouse_dy": float,
            "chunk_preview": list[dict] # 未来 action_chunk_size 帧简略预测
          },
          "attention_summary": {
            "peak_xy_norm": [float, float], # 热力图最热点归一化坐标 [x, y] in [0, 1]
            "concentration": float          # 注意力集中度（0~1，越高越聚焦，越低越发散）
          }
        }
        """
```

## 3. 文件所有权边界
- **算法与建模工程师**：仅修改 `src/model/diagnostics.py`、`scripts/train_bc.py`、`tests/test_model.py`。
- **前端与控制台工程师**：仅创建/修改 `src/ui/`、`scripts/app.py`、`start_ui.bat`、`tests/test_ui.py`。
- 严禁修改 `src/capture/`、`src/control/`、`configs/default.yaml`。
