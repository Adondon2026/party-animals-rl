"""Offline contract and streaming tests. Exercise CUDA when available."""

import base64
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import yaml

from src.common.schema import (
    ACTION_KEYS, ActionRecord, SessionMeta, iter_actions, key_bindings, load_config, mouse_bin,
)
from src.data import PartyAnimalsDataset, generate_synthetic_session
from src.data.replay import ReplayPlan
from src.data.segment import Analysis, Cue, Segment, apply_segments, frame_cue, split_rounds, write_report
from src.model import ActionNet, SlidingPredictor, amp_dtype, bc_loss
from src.model.diagnostics import SessionDiagnostics
from src.model.resnet import RESNET18_URL, ResNet18, build_encoder

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(min(4, threads))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = load_config()
        self.cfg["model"]["pretrained"] = False  # No network needed by unit tests.
        self.cfg["model"]["seq_len"] = 3
        self.cfg["capture"]["resolution"] = [96, 64]
        self.cfg["action_space"]["keys"][0]["key"] = "u"

    def test_config_key_order_and_binding(self):
        path = self.root / "custom.yaml"
        path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        self.assertEqual(key_bindings(load_config(path))["move_w"], "u")
        self.cfg["action_space"]["keys"].reverse()
        path.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "order"):
            load_config(path)

    def test_v11_config_and_binning(self):
        cfg = load_config()
        self.assertEqual((cfg["capture"]["fps"], cfg["model"]["seq_len"]), (30, 10))
        self.assertEqual(len(ACTION_KEYS), 6)
        bins = cfg["action_space"]["mouse_bins"]
        self.assertEqual([mouse_bin(x, bins) for x in (-260, -7, -1.5, 0, 1.5, 7, 200)],
                         [0, 3, 5, 5, 5, 7, 10])
        path = self.root / "invalid.yaml"
        for section, name, value in (("action_space", "mouse_bins", [-1, 0, 0]),
                                     ("model", "action_chunk_size", 0),
                                     ("model", "use_prev_action", 1)):
            cfg = load_config()
            cfg[section][name] = value
            path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, name):
                load_config(path)

    def test_action_contract(self):
        action = ActionRecord(0, 0.0, [0] * len(ACTION_KEYS), 0.5, -2.0, [1, 0, 0])
        self.assertEqual(action, ActionRecord.from_json(action.to_json()))
        for field, value in (
            ("frame_idx", -1), ("ts_ms", float("nan")), ("keys", [0] * 9),
            ("keys", [True] * 6), ("mouse_buttons", [1, 0, 2]), ("quality_tag", 2),
            ("mouse_dy", float("inf")), ("human_override", 1), ("episode_id", -1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(action, **{field: value})
        with self.assertRaises(ValueError):
            ActionRecord.from_dict({"keys": []})
        path = self.root / "actions.jsonl"
        for second in (replace(action, frame_idx=2), replace(action, frame_idx=1, ts_ms=0.5)):
            path.write_text(replace(action, ts_ms=1).to_json() + "\n" + second.to_json(),
                            encoding="utf-8")
            with self.assertRaises(ValueError):
                list(iter_actions(path))

    def test_session_windows_and_labels(self):
        session = generate_synthetic_session(self.root, self.cfg, 14)
        self.assertEqual({f.name for f in session.iterdir()}, {"video.mp4", "actions.jsonl", "meta.json"})
        meta = SessionMeta.load(session / "meta.json")
        self.assertEqual(meta.key_bindings, key_bindings(self.cfg))
        self.assertEqual(meta, SessionMeta.from_json(meta.to_json()))
        with self.assertRaises(ValueError):
            replace(meta, schema_version="2.0")
        path = session / "actions.jsonl"
        actions = list(iter_actions(path))
        actions[2] = replace(actions[2], mouse_dx=180.0, mouse_dy=-240.0)
        for idx in range(8, 14):
            actions[idx] = replace(actions[idx], episode_id=1)
        path.write_text("".join(a.to_json() + "\n" for a in actions), encoding="utf-8")
        windows = list(PartyAnimalsDataset(self.root, self.cfg))
        self.assertEqual([s["frame_idx"] for s in windows], [2, 3, 4, 10])
        self.assertEqual(windows[0]["weight"].tolist(), [0, 1, 2, 0])
        self.assertEqual(windows[0]["frames"].shape, (3, 3, 64, 96))
        self.assertEqual(windows[0]["frames"].dtype, torch.uint8)
        self.assertEqual(windows[0]["buttons"].tolist(), [a.keys + a.mouse_buttons for a in actions[2:6]])
        self.assertEqual(windows[0]["mouse_dx"].tolist(), [10, 3, 4, 5])
        self.assertEqual(windows[0]["mouse_dy"].tolist(), [0, 7, 6, 5])
        self.assertEqual(windows[0]["prev_actions"].shape, (3, 11))
        for index in (0, -1):
            self.assertEqual(windows[index]["prev_actions"][0].tolist(), [0] * 11)
        self.assertEqual(windows[0]["prev_actions"][-1, :9].tolist(), actions[1].keys + actions[1].mouse_buttons)
        self.assertEqual(windows[1]["prev_actions"][-1, 9:].tolist(), [1.0, -1.0])
        self.assertEqual(windows[2]["prev_actions"][0, :9].tolist(), actions[1].keys + actions[1].mouse_buttons)
        torch.testing.assert_close(windows[0]["frames"][1:], windows[1]["frames"][:-1])

    def test_lazy_alignment_and_opencv_fallback(self):
        with patch("src.data.synthetic.shutil.which", return_value=None):
            session = generate_synthetic_session(self.root, self.cfg, 7)
        path = session / "actions.jsonl"
        records = list(iter_actions(path))
        path.write_text("".join(a.to_json() + "\n" for a in records[:-1]), encoding="utf-8")
        stream = iter(PartyAnimalsDataset(self.root, self.cfg))
        self.assertEqual(next(stream)["frame_idx"], 2)
        with self.assertRaisesRegex(ValueError, "extra video"):
            list(stream)
        records.append(replace(records[-1], frame_idx=7))
        path.write_text("".join(a.to_json() + "\n" for a in records), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing video"):
            list(PartyAnimalsDataset(self.root, self.cfg))

    def test_weighted_loss_and_gradients(self):
        logits = torch.tensor([[[0.0], [1.0], [-2.0]]], requires_grad=True)
        mouse = torch.zeros(1, 3, 2, 11, requires_grad=True)
        indices = torch.zeros(1, 3, dtype=torch.long)
        args = logits, mouse, torch.zeros_like(logits), indices, indices
        self.assertEqual(bc_loss(*args, torch.zeros(1)).item(), 0)
        loss = bc_loss(*args, torch.tensor([[1.0, 2.0, 0.0]]))
        expected = np.log(11) + (np.log(2) + 2 * np.log1p(np.e)) / 3
        self.assertAlmostEqual(loss.item(), expected, places=5)
        loss.backward()
        self.assertEqual(logits.grad[0, 2].item(), 0)
        self.assertEqual(mouse.grad[0, 2].abs().sum().item(), 0)
        self.assertGreater(mouse.grad[0, 1].abs().sum().item(), 0)

    def test_auto_pos_weight_and_valid_windows(self):
        from scripts.train_bc import _ShuffleWindows, compute_pos_weight

        session = self._recording("balance", 11)
        path = session / "actions.jsonl"
        records = []
        for i, a in enumerate(iter_actions(path)):
            t = i - 2  # two context frames, twelve valid targets, one ignored, one short episode
            keys = [1, 0, int(t < 4), 0, int(t < 2), int(t == 0)]
            records.append(replace(a, keys=keys, mouse_buttons=[int(t < 3), 0, int(t < 6)],
                                   episode_id=int(t == 13), quality_tag=-1 if t == 12 else int(t == 1)))
        path.write_text("".join(a.to_json() + "\n" for a in records), encoding="utf-8")
        ds = PartyAnimalsDataset(self.root, self.cfg)
        with patch("cv2.VideoCapture", side_effect=AssertionError("opened video")):
            actual = compute_pos_weight(ds, 8.)
        torch.testing.assert_close(actual, torch.tensor([1., 1., 2., 1., 5., 8., 3., 1., 1.]))
        stream = _ShuffleWindows(ds, ds)
        stream.capacity = 3
        self.assertEqual(sorted(s["frame_idx"] for s in stream), [s["frame_idx"] for s in ds])

    def test_onset_and_release_scale_only_changed_buttons(self):
        # The first target is a press relative to t-1, the second a hold, the third a release.
        logits = torch.zeros(1, 4, 2, requires_grad=True)
        mouse = torch.zeros(1, 4, 2, 11, requires_grad=True)
        y = torch.tensor([[[1., 0.], [1., 0.], [0., 0.], [1., 0.]]])
        idx = torch.zeros(1, 4, dtype=torch.long)
        total, key, motion = bc_loss(logits, mouse, y, idx, idx, torch.tensor([[1., 1., 1., 0.]]),
                                     pos_weight=torch.tensor([4., 1.]), onset_weight=3.,
                                     prev_buttons=torch.zeros(1, 2), return_parts=True)
        self.assertAlmostEqual(key.item(), np.log(2) * (12 + 4 + 3 + 3) / 6, places=5)
        self.assertAlmostEqual(motion.item(), np.log(11), places=5)
        total.backward()
        torch.testing.assert_close(logits.grad[0] * 12, torch.tensor(
            [[-12., 1.], [-4., 1.], [3., 1.], [0., 0.]]))

    def test_decision_metrics_exclude_w_and_ignored_frames(self):
        from scripts.train_bc import _button_counts, button_metrics

        logits = torch.full((3, 4, 9), -1.)
        logits[:, 1:] = 1.  # Future chunk steps must not inflate the decision count.
        logits[0, 0, [0, 4]] = 1.
        buttons = torch.zeros_like(logits)
        buttons[0, 0, [0, 4]] = 1.
        buttons[1, 0, [4, 6]] = 1.
        counts = _button_counts(logits, buttons, torch.tensor([[1.], [2.], [0.]]))
        summary = button_metrics(counts)
        self.assertEqual(summary["decision_frames"], 2)
        self.assertEqual(summary["activation_rates"]["Shift"], .5)
        self.assertEqual(summary["target_rates"]["Shift"], 1.)
        self.assertAlmostEqual(summary["non_w_macro_f1"], 1 / 3)

    def test_visual_only_and_legacy_resume(self):
        from scripts.train_bc import _resume_checkpoint, visual_snapshot

        self.cfg["model"]["use_prev_action"] = True
        legacy = ActionNet(self.cfg).to(DEVICE).eval()
        path = self.root / "legacy.pt"
        torch.save({"model": legacy.state_dict(), "config": self.cfg}, path)
        self.cfg["model"]["use_prev_action"] = False
        state = _resume_checkpoint(path, self.cfg)
        visual = ActionNet(self.cfg, checkpoint=state).to(DEVICE).eval()
        frames = torch.randint(256, (2, 3, 3, 64, 96), dtype=torch.uint8, device=DEVICE)
        prior = torch.randn(2, 3, 11, device=DEVICE, requires_grad=True)
        with torch.no_grad():
            outputs = visual(frames, prior)
            torch.testing.assert_close(outputs, visual(frames))
            torch.testing.assert_close(outputs, legacy(frames, torch.zeros_like(prior)), atol=1e-5, rtol=1e-4)
        sum(t.sum() for t in visual.train()(frames, prior)).backward()
        self.assertIsNone(prior.grad)
        self.assertIsNotNone(visual.gru[0].weight_ih_l0.grad)
        self.assertTrue(torch.load(path, weights_only=True, map_location="cpu")["config"]["model"]["use_prev_action"])
        torch.save(state, self.root / "visual.pt")
        predictor = SlidingPredictor.from_checkpoint(self.root / "visual.pt", device=DEVICE)
        for _ in range(6):
            predictor.predict(np.zeros((64, 96, 3), np.uint8))
        self.assertFalse(predictor.action_history)
        self._recording("eval", 21)
        check = visual_snapshot(self.root / "visual.pt", self.root, DEVICE)
        self.assertEqual(check["decision_frames"], 2)

    def test_forward_backward(self):
        self.cfg["model"]["use_prev_action"] = True
        net = ActionNet(self.cfg).to(DEVICE)
        frames = torch.randint(256, (2, 3, 3, 64, 96), dtype=torch.uint8, device=DEVICE)
        previous = torch.randn(2, 3, 11, device=DEVICE, requires_grad=True)
        dtype = amp_dtype(DEVICE, True)
        with torch.autocast(DEVICE.type, dtype=dtype, enabled=dtype is not None):
            logits, mouse = net(frames, previous)
            self.assertEqual(logits.shape, (2, 4, 9))
            self.assertEqual(mouse.shape, (2, 4, 2, 11))
            idx = torch.zeros(2, 4, dtype=torch.long, device=DEVICE)
            loss = bc_loss(logits, mouse, torch.zeros_like(logits), idx, idx, torch.ones(2, device=DEVICE))
        loss.backward()
        self.assertGreater(previous.grad.abs().sum().item(), 0)
        for part in (net.encoder.conv1, net.gru, net.button_head, net.mouse_head):
            grad = next(part.parameters()).grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_builtin_encoder_without_feedback(self):
        self.cfg["model"].update(use_prev_action=False, action_chunk_size=1)
        with patch.dict("sys.modules", {"torchvision.models": None}):
            net = ActionNet(self.cfg)
        self.assertIsInstance(net.encoder, ResNet18)
        self.assertEqual(sum(p.numel() for p in net.encoder.parameters()), 11176512)
        with torch.no_grad():
            logits, mouse = net(torch.rand(1, 3, 3, 64, 96))
        self.assertEqual(logits.shape, (1, 1, 9))
        self.assertEqual(mouse.shape, (1, 1, 2, 11))

    def test_sliding_feedback_and_chunk_execution(self):
        self.cfg["model"]["use_prev_action"] = True
        net = ActionNet(self.cfg)
        with torch.no_grad():
            net.button_head.weight.zero_()
            net.button_head.bias.fill_(-1)
            net.button_head.bias.view(4, 9)[:, [0, 6]] = 1
            net.mouse_head.weight.zero_()
            bias = net.mouse_head.bias.view(4, 2, 11)
            bias.fill_(-100)
            for k in range(4):
                bias[k, 0, 7 + k] = bias[k, 1, 3 - k] = 100
        frame = np.zeros((64, 96, 3), np.uint8)
        for interval, temp, expected in ((None, 0.0, [10, 25, 50, 90, 10]), (1, 0.2, [10] * 5)):
            policy = SlidingPredictor(net, self.cfg, device=DEVICE, replan_every=interval, temperature=temp)
            for _ in range(2):
                self.assertEqual(policy.predict(frame), dict(keys=[], mouse_buttons=[], mouse_dx=0, mouse_dy=0))
            last = [0.0] * 11
            for dx in expected:
                prediction = policy.predict(frame)
                self.assertEqual(prediction, dict(keys=["u"], mouse_buttons=["left"], mouse_dx=dx, mouse_dy=-dx))
                self.assertEqual(len(policy.history), 3)
                self.assertEqual(policy.action_history[-1], last)
                last = [1, 0, 0, 0, 0, 0, 1, 0, 0, dx / 120, -dx / 120]
            policy.reset()
            self.assertFalse(policy.history or policy.action_history or policy.pending)
            self.assertEqual(policy.previous, [0.0] * 11)

    def test_diagnostics_cpu_and_cuda(self):
        cfg = load_config()
        self.assertFalse(cfg["model"]["use_prev_action"])
        cfg["model"]["pretrained"] = False
        session = generate_synthetic_session(self.root, cfg, 36)
        path = session / "actions.jsonl"
        actions = list(iter_actions(path))
        actions[30:] = [replace(a, episode_id=1) for a in actions[30:]]
        path.write_text("".join(a.to_json() + "\n" for a in actions), encoding="utf-8")
        checkpoint = self.root / "policy.pt"
        net = ActionNet(cfg).eval()
        torch.save({"config": cfg, "model": net.state_dict()}, checkpoint)
        sample = next(iter(PartyAnimalsDataset(self.root, cfg)))
        with torch.no_grad():
            logits, _ = net(sample["frames"][None], sample["prev_actions"][None])
            expected = logits[0, 0].sigmoid().numpy()
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                diag = SessionDiagnostics(str(checkpoint), device=device)
                self.addCleanup(diag.close)
                result = diag.inspect_frame(str(session), 9)
                json.dumps(result, allow_nan=False)
                self.assertEqual((result["frame_idx"], result["total_frames"]), (9, 36))
                gt, pred = result["gt"], result["pred"]
                self.assertEqual(list(gt["keys"].values()), actions[9].keys)
                self.assertEqual(list(gt["mouse_buttons"].values()), actions[9].mouse_buttons)
                self.assertEqual(gt["mouse_dx"], actions[9].mouse_dx)
                probs = [*pred["key_probs"].values(), *pred["mouse_button_probs"].values()]
                np.testing.assert_allclose(probs, expected, atol=2e-4)
                self.assertEqual(len(pred["chunk_preview"]), 4)
                for field in ("keys", "mouse_buttons", "mouse_dx", "mouse_dy"):
                    self.assertEqual(pred[field], pred["chunk_preview"][0][field])
                self.assertIn(pred["mouse_dy"], cfg["action_space"]["mouse_bins"])
                summary = result["attention_summary"]
                for value in [*summary["peak_xy_norm"], summary["concentration"]]:
                    self.assertTrue(0 <= value <= 1)
                images = []
                for field in ("overlay_jpeg_b64", "raw_jpeg_b64"):
                    data = base64.b64decode(result[field], validate=True)
                    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    self.assertEqual(image.shape, (180, 320, 3))
                    images.append(image)
                self.assertFalse(np.array_equal(*images))
                self.assertEqual(diag.inspect_frame(session, 30)["gt"]["episode_id"], 1)
                self.assertEqual(diag._context(30)[1], [30] * 10)
                self.assertIsNone(diag._context(30)[2])
                for i in (35, 10, 0, 9):
                    self.assertEqual(diag.inspect_frame(session, i)["frame_idx"], i)
                    self.assertLessEqual(len(diag._cache), 2 * diag.seq_len)
                with self.assertRaises(IndexError):
                    diag.inspect_frame(session, 36)
                self.assertTrue(all(p.grad is None for p in diag.model.parameters()))
                diag.model.button_head.weight.zero_()
                fallback = diag.inspect_frame(session, 9)
                self.assertEqual(fallback["attention_summary"]["method"], "feature_energy")
                diag.close()

    def test_train_metrics_cli(self):
        metrics, checkpoint = self.root / "metrics.jsonl", self.root / "test.pt"
        metrics.write_text('{"event":"prior"}\n', encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "scripts" / "train_bc.py"
        subprocess.run([sys.executable, "-B", str(script), "--synthetic", "--synthetic-steps", "2",
                        "--metrics-file", str(metrics), "--output", str(checkpoint), "--no-pretrained",
                        "--device", str(DEVICE)], check=True, timeout=180)
        prior, first, second, end = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(prior["event"], "prior")
        for step, row in enumerate((first, second), start=1):
            self.assertEqual((row["event"], row["step"], row["total_steps"]), ("step", step, 2))
            self.assertEqual((row["epoch"], row["total_epochs"]), (1, 1))
            self.assertAlmostEqual(row["loss"], row["key_loss"] + row["mouse_loss"], places=5)
            self.assertGreater(row["lr"], 0)
            self.assertGreater(row["ts"], 0)
            self.assertEqual(row["gpu_mem_mb"] > 0, DEVICE.type == "cuda")
        self.assertEqual(end["event"], "epoch_end")
        self.assertEqual(end["decision_frames"], 4)
        for field in ("activation_rates", "target_rates"):
            self.assertEqual(list(end[field]), "W S A D Shift Space left right middle".split())
            self.assertTrue(all(0 <= rate <= 1 for rate in end[field].values()))
        self.assertTrue(0 <= end["non_w_macro_f1"] <= 1)
        self.assertGreater(end["elapsed_sec"], 0)
        self.assertEqual(end["checkpoint"], str(checkpoint))
        self.assertTrue(checkpoint.is_file())
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.assertFalse(saved["config"]["model"]["use_prev_action"])
        self.assertEqual(saved["model"]["gru.0.weight_ih_l0"].size(1), 512)
        self.assertEqual(saved["trained_sessions"], ["session_synth"])
        self.assertFalse(saved["pretrained"])
        self.assertIsNone(saved["normalization"])
        self.assertAlmostEqual(first["backbone_lr"], first["lr"] * 0.2)
        self.assertIsNone(end["val_loss"])
        expected = np.average([first["loss"], second["loss"]], weights=[first["weight_sum"], second["weight_sum"]])
        self.assertAlmostEqual(end["train_loss"], expected, places=5)
        for key in ("key_acc", "mouse_acc"):
            self.assertTrue(0 <= end[key] <= 1)

    def test_multi_root_progress_and_validation(self):
        from scripts.train_bc import _count_steps, _dataset, train

        raw, dagger, validation = [self.root / name for name in ("raw", "dagger", "validation")]
        for root in (raw, dagger, validation):
            generate_synthetic_session(root, self.cfg, 8)
        dataset = _dataset(self.cfg, [raw, raw, dagger])
        self.assertEqual(len(dataset.sessions), 2)
        self.assertEqual(_count_steps(dataset, 2, 0), 3)
        self.assertEqual(_count_steps(dataset, 2, 2), 4)
        self.cfg["train"].update(batch_size=3, epochs=1, num_workers=0)
        path = self.root / "metrics.jsonl"
        with path.open("a", encoding="utf-8") as stream:
            train(self.cfg, [raw, dagger], DEVICE, self.root / "test.pt", stream, validation)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["event"] for r in rows], ["step", "step", "epoch_end"])
        self.assertEqual(rows[0]["total_steps"], 2)
        self.assertGreater(rows[-1]["val_loss"], 0)

    def _recording(self, name, windows):
        frames = windows + self.cfg["model"]["seq_len"] + self.cfg["model"]["action_chunk_size"] - 2
        session = generate_synthetic_session(self.root, self.cfg, frames)
        return session.rename(self.root / f"session_{name}")

    def test_replay_exact_mix_and_seek_alignment(self):
        fresh = [self._recording("new_a", 4), self._recording("new_b", 3)]
        old = self._recording("old", 28)
        path = old / "actions.jsonl"
        rows = list(iter_actions(path))
        for i in range(6, 14):
            rows[i] = replace(rows[i], quality_tag=-1)
        for i in range(17, len(rows)):
            rows[i] = replace(rows[i], episode_id=1)
        path.write_text("".join(a.to_json() + "\n" for a in rows), encoding="utf-8")
        ds = PartyAnimalsDataset(self.root, self.cfg)
        baseline = {(s["session_name"], s["frame_idx"]): s for s in ds if s["weight"].any()}
        plan = ReplayPlan(ds, fresh, .3)
        self.assertEqual((plan.new_count, plan.old_count), (7, 3))
        selections = set()
        for seed in range(4):
            mix = plan.epoch(seed)
            selections.add(mix.old[0].first)
            samples = list(mix)
            self.assertEqual((len(samples), mix.steps(4, 0)), (10, 3))
            unique = {(s["session_name"], s["frame_idx"]) for s in samples}
            self.assertEqual(len(unique), 10)
            self.assertEqual({k for k in unique if k[0] != old.name},
                             {k for k in baseline if k[0] != old.name})
            for s in samples:
                expected = baseline[s["session_name"], s["frame_idx"]]
                for key in ("frames", "prev_actions", "buttons", "weight", "mouse_dx", "mouse_dy"):
                    torch.testing.assert_close(s[key], expected[key])
        self.assertGreater(len(selections), 1)
        self.assertEqual(len(list(ReplayPlan(ds, fresh, 0).epoch(1))), 7)
        self.assertEqual(len(list(ReplayPlan(ds, fresh, 1).epoch(1))), len(baseline))
        self.assertEqual(ReplayPlan(ds, ds.sessions, .3).old_count, 0)
        with self.assertRaisesRegex(ValueError, "not found"):
            ReplayPlan(ds, [self.root / "session_missing"], .3)
        with self.assertRaisesRegex(ValueError, "replay_ratio"):
            ReplayPlan(ds, fresh, -0.1)

    def test_resume_and_replay_cli(self):
        from scripts.train_bc import _resume_checkpoint, train

        old = self._recording("old", 9)
        fresh = self._recording("new", 7)
        self.cfg["train"].update(batch_size=5, epochs=2, num_workers=0)
        config = self.root / "config.yaml"
        parent, output = self.root / "initial.pt", self.root / "updated.pt"
        metrics = self.root / "metrics.jsonl"
        net = ActionNet(self.cfg)
        with torch.no_grad():
            net.button_head.bias.fill_(0.4321)
        torch.save({"model": net.state_dict(), "config": self.cfg, "epoch": 20,
                    "trained_sessions": ["session_archived", old.name]}, parent)
        self.cfg["model"]["pretrained"] = True
        config.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")
        script = Path(__file__).resolve().parents[1] / "scripts/train_bc.py"
        subprocess.run([sys.executable, "-B", str(script), "--resume", str(parent),
                        "--config", str(config), "--device", str(DEVICE), "--data-root", str(self.root),
                        "--new-sessions", str(fresh), "--replay-ratio", "0.3", "--metrics-file",
                        str(metrics), "--output", str(output)], check=True, timeout=180)
        saved = torch.load(output, weights_only=True, map_location="cpu")
        self.assertEqual(saved["trained_sessions"], sorted(["session_archived", fresh.name, old.name]))
        self.assertIsNone(saved["normalization"])
        self.assertFalse(saved["pretrained"])
        drift = (saved["model"]["button_head.bias"] - 0.4321).abs().max().item()
        self.assertTrue(0 < drift < 0.002)
        events = [json.loads(line) for line in metrics.read_text(encoding="utf-8").splitlines()]
        steps = [e for e in events if e["event"] == "step"]
        self.assertEqual(len(steps), 4)
        for step in steps:
            self.assertEqual(step["total_steps"], 2)
            self.assertAlmostEqual(step["lr"], 1.5e-4)
            self.assertAlmostEqual(step["backbone_lr"], 3e-5)
        self.cfg["train"]["epochs"] = 1
        with patch("src.model.policy.build_encoder", wraps=build_encoder) as factory:
            train(self.cfg, self.root, DEVICE, parent, resume=output, lr=5e-5)
            factory.assert_called_once_with(False)
        self.assertAlmostEqual(_resume_checkpoint(parent, self.cfg)["config"]["train"]["lr"], 5e-5)
        self.cfg["action_space"]["mouse_bins"][0] = -100.0
        with self.assertRaisesRegex(ValueError, "action_space.mouse_bins"):
            _resume_checkpoint(parent, self.cfg)

    def test_notebook_incremental_modes(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/train_colab.ipynb"
        code = "".join(json.loads(path.read_text(encoding="utf-8"))["cells"][3]["source"])
        self.assertEqual(code.count("#@param"), 4)
        directory = self.root / "checkpoints"
        sessions = [self.root / "session_a", self.root / "session_b"]

        def command(full=False):
            source = code.replace('训练模式 = "自动增量续训"', '训练模式 = "全量从头训练"') if full else code
            context = dict(项目=self.root, 工作区=self.root, 数据目录=[self.root], 录像列表=sessions,
                           torch=torch, subprocess=subprocess, sys=sys)
            with patch("torch.cuda.mem_get_info", return_value=(23 * 2**30, 24 * 2**30)), \
                    patch("subprocess.run") as launch:
                exec(compile(source, "train-policy", "exec"), context)
                return launch.call_args.args[0]

        first = command()
        self.assertIn("--pretrained", first)
        self.assertEqual(first[first.index("--epochs") + 1], "20")
        older = directory / "z.pt"
        latest = directory / "a.pt"
        torch.save({"trained_sessions": []}, older)
        os.utime(older, (1000, 1000))
        torch.save({"trained_sessions": ["session_a"]}, latest)
        incremental = command()
        for flag, value in (("--resume", str(latest)), ("--new-sessions", str(sessions[1])),
                            ("--epochs", "6"), ("--replay-ratio", "0.3")):
            self.assertEqual(incremental[incremental.index(flag) + 1], value)
        self.assertNotIn(str(sessions[0]), incremental)
        self.assertNotIn("--pretrained", incremental)
        torch.save({"trained_sessions": [p.name for p in sessions]}, latest)
        warm = command()
        self.assertIn("--resume", warm)
        self.assertNotIn("--new-sessions", warm)
        self.assertNotIn("--resume", command(full=True))

    def test_kaggle_staging_segmentation_and_training_modes(self):
        path = Path(__file__).resolve().parents[1] / "notebooks/train_kaggle.ipynb"
        nb = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual((nb["nbformat"], len(nb["cells"])), (4, 4))
        sources = ["".join(cell["source"]) for cell in nb["cells"]]
        cells = [compile(code, "kaggle", "exec") for code in sources]
        for token in ("github.com/Adondon2026/party-animals-rl.git", "--depth", "main",
                      "/kaggle/input", "/kaggle/working", "torch.cuda.is_available"):
            self.assertIn(token, sources[0])
        import shutil
        inputs, work = self.root / "input", self.root / "working"
        session = generate_synthetic_session(inputs / "private", load_config(), 32)
        prior_output = inputs / "previous" / "data" / "raw"
        (prior_output / session.name).mkdir(parents=True)
        (prior_output / "kaggle-staged.txt").touch()
        original = (session / "actions.jsonl").read_bytes()
        ctx = dict(输入=inputs, 工作区=work, shutil=shutil, subprocess=subprocess, json=json,
                   sys=sys, torch=torch)
        # Non-admin Windows lacks symlink privileges. Exercise the same file identity
        # and read-only input semantics with a hard link. Linux uses the real symlink.
        self.assertIn(".symlink_to(", sources[1])
        if os.name == "nt":
            self.enterContext(patch.object(Path, "symlink_to", Path.hardlink_to))
        exec(cells[1], ctx)
        copy = work / "data" / "raw" / session.name
        if os.name != "nt":
            self.assertTrue((copy / "video.mp4").is_symlink())
        self.assertTrue((copy / "video.mp4").samefile(session / "video.mp4"))
        for f in ("meta.json", "actions.jsonl"):
            self.assertFalse((copy / f).samefile(session / f))

        def segment(cmd, check):
            self.assertIn("--apply", cmd)
            self.assertEqual(cmd[cmd.index("--session") + 1], str(copy))
            apply_segments(copy, [Segment(0, 32, 1, "HUD")])

        with patch("subprocess.run", side_effect=segment) as run:
            exec(cells[2], ctx)
            exec(cells[1], ctx)
            exec(cells[2], ctx)
            run.assert_called_once()
        self.assertEqual((session / "actions.jsonl").read_bytes(), original)
        self.assertNotEqual((copy / "actions.jsonl").read_bytes(), original)
        self.assertEqual(ctx["有效录像"], [copy])

        def command():
            report = dict(activation_rates={"left": 0.25}, target_rates={"left": 0.2},
                          decision_frames=2, non_w_macro_f1=0.4)
            with patch("torch.cuda.mem_get_info", return_value=(15 * 2**30, 16 * 2**30)), \
                    patch("scripts.train_bc.visual_snapshot", return_value=report), \
                    patch("subprocess.run") as launch:
                exec(cells[3], ctx)
                cmd = launch.call_args.args[0]
            output = Path(cmd[cmd.index("--output") + 1])
            self.assertEqual(output.parent, work / "checkpoints")
            self.assertIn("25.00%", output.with_suffix(".txt").read_text(encoding="utf-8"))
            return cmd

        full = command()
        self.assertNotIn("--resume", full)
        self.assertEqual(full[full.index("--epochs") + 1], "15")
        for flag in ("--amp", "--pretrained", "--metrics-file", "cuda"):
            self.assertIn(flag, full)
        cfg = load_config()
        cfg["model"].update(pretrained=False, use_prev_action=True)
        parent = inputs / "old.pt"
        torch.save({"model": ActionNet(cfg).state_dict(), "config": cfg}, parent)
        inc = command()
        self.assertEqual(inc[inc.index("--resume") + 1], str(parent))
        self.assertEqual(inc[inc.index("--new-sessions") + 1], str(copy))
        self.assertIn("--replay-ratio", inc)
        os.utime(parent, (10, 10))
        latest = work / "checkpoints" / "latest.pt"
        cfg["model"]["use_prev_action"] = False
        torch.save({"model": ActionNet(cfg).state_dict(), "config": cfg,
                    "trained_sessions": [copy.name]}, latest)
        warm = command()
        self.assertEqual(warm[warm.index("--resume") + 1], str(latest))
        self.assertNotIn("--new-sessions", warm)

    def test_pretrained_strict_hub_and_offline_fallback(self):
        state = ResNet18().state_dict()
        state.update({"fc.weight": torch.empty(1), "fc.bias": torch.empty(1)})
        with patch.dict(sys.modules, {"torchvision.models": None}), \
                patch("torch.hub.load_state_dict_from_url", return_value=state) as fetch:
            encoder, loaded = build_encoder(True)
            self.assertTrue(loaded)
            fetch.assert_called_once_with(RESNET18_URL, map_location="cpu", check_hash=True, weights_only=True)
            for k, v in encoder.state_dict().items():
                self.assertTrue(torch.equal(v, state[k]))
            del state["layer4.1.conv2.weight"]
            with self.assertRaisesRegex(RuntimeError, "layer4.1.conv2.weight"):
                build_encoder(True)
            fetch.side_effect = OSError("offline")
            with self.assertWarnsRegex(RuntimeWarning, "offline"):
                random_encoder, loaded = build_encoder(True)
            self.assertFalse(loaded)
            self.assertIsInstance(random_encoder, ResNet18)

    def test_pretrained_normalization_and_restore(self):
        from scripts.train_bc import build_optimizer

        self.cfg["model"]["pretrained"] = True
        with patch("src.model.policy.build_encoder", return_value=(ResNet18(), True)):
            net = ActionNet(self.cfg).eval()
        optimizer = build_optimizer(net, self.cfg["train"])
        groups = {g["name"]: g for g in optimizer.param_groups}
        self.assertAlmostEqual(groups["backbone"]["lr"], 6e-5)
        self.assertAlmostEqual(groups["heads"]["lr"], 3e-4)
        self.assertEqual(set(groups["backbone"]["params"]), set(net.encoder.parameters()))
        self.assertEqual(set(groups["heads"]["params"]), set(net.parameters()) - set(net.encoder.parameters()))
        rgb = torch.tensor([255, 100, 0], dtype=torch.uint8).view(1, 3, 1, 1)
        expected = (rgb.flatten().float() / 255 - torch.tensor([.485, .456, .406])) / torch.tensor([.229, .224, .225])
        torch.testing.assert_close(net.preprocess(rgb).flatten(), expected)
        checkpoint = self.root / "normalized.pt"
        torch.save({"model": net.state_dict(), "config": self.cfg,
                    "normalization": net.normalization, "pretrained": net.pretrained}, checkpoint)
        session = generate_synthetic_session(self.root, self.cfg, 7)
        sample = next(iter(PartyAnimalsDataset(self.root, self.cfg)))
        with patch("torch.hub.load_state_dict_from_url", side_effect=AssertionError("unexpected download")):
            predictor = SlidingPredictor.from_checkpoint(checkpoint, device="cpu")
            diag = SessionDiagnostics(checkpoint, device="cpu")
            self.addCleanup(diag.close)
        frames = sample["frames"]
        with torch.no_grad():
            expected_features = net.encode(frames)
            expected_logits, _ = net(frames[None], sample["prev_actions"][None])
        for frame in frames:
            predictor.predict(frame.permute(1, 2, 0).numpy()[:, :, ::-1].copy())
        torch.testing.assert_close(torch.cat(list(predictor.history)), expected_features, atol=2e-5, rtol=1e-4)
        pred = diag.inspect_frame(session, sample["frame_idx"])["pred"]
        actual = [*pred["key_probs"].values(), *pred["mouse_button_probs"].values()]
        np.testing.assert_allclose(actual, expected_logits[0, 0].sigmoid().numpy(), atol=1e-5)

    def test_legacy_checkpoint_uses_plain_rgb(self):
        self.cfg["model"]["use_prev_action"] = True
        del self.cfg["model"]["pretrained"]
        path = self.root / "old.pt"
        torch.save({"model": ActionNet(self.cfg).state_dict(), "config": self.cfg}, path)
        predictor = SlidingPredictor.from_checkpoint(path, device="cpu")
        diag = SessionDiagnostics(path, device="cpu")
        self.addCleanup(diag.close)
        rgb = torch.randint(256, (1, 3, 64, 96), dtype=torch.uint8)
        for model in (predictor.model, diag.model):
            self.assertIsNone(model.normalization)
            torch.testing.assert_close(model.preprocess(rgb), rgb.float() / 255)
        session = self._recording("legacy", 4)
        old = diag.inspect_frame(session, 3)
        self.assertEqual(diag._context(3)[2].shape, (1, 3, 11))
        for i in range(3):
            result = predictor.predict(np.zeros((64, 96, 3), dtype=np.uint8))
        self.assertEqual(len(predictor.action_history), 3)
        self.assertEqual(set(result), {"keys", "mouse_buttons", "mouse_dx", "mouse_dy"})
        self.assertIn("attention_summary", old)

    def test_colab_pack_and_notebook(self):
        from scripts.pack_for_colab import ROOT, pack

        notebook = (ROOT / "notebooks/train_colab.ipynb").read_bytes()
        data = json.loads(notebook)
        self.assertEqual((data["nbformat"], len(data["cells"])), (4, 5))
        for cell in data["cells"]:
            self.assertEqual(cell["cell_type"], "code")
            compile("".join(cell["source"]), cell["id"], "exec")
        allowed = {"notebooks/train_colab.ipynb", "scripts/train_bc.py", "src/data/dataset.py",
                   "configs/default.yaml"}
        ignored = {"src/__pycache__/stale.pyc", "src/.venv/site.py", ".venv/model.py",
                   "data/raw/actions.jsonl", "reports/test.html", "checkpoints/bc.pt",
                   "notebooks/.ipynb_checkpoints/temp.ipynb", "src/model/weights.pt"}
        for rel in allowed | ignored:
            f = self.root / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(notebook if rel.endswith("ipynb") else b"test")
        with ZipFile(pack(self.root)) as archive:
            self.assertEqual(set(archive.namelist()), allowed)
            self.assertEqual(archive.read("notebooks/train_colab.ipynb"), notebook)


class SegmentTests(unittest.TestCase):
    def test_round_debounce_and_idle_without_inputs(self):
        off, hud = Cue(False), Cue(True)
        ready, go, result = Cue(True, ready=True), Cue(True, go=True), Cue(True, result=True)
        # Suppress a short false positive, bridge a dropout, ignore a one-frame
        # flash, and do not re-enter when the left card disappears during victory.
        cues = ([hud] * 4 + [off] * 8 + [ready] * 6 + [go] * 3 + [hud] * 6
                + [off] * 3 + [result] + [hud] * 10 + [result] * 4 + [hud] * 12
                + [off] * 7 + [hud] * 20)
        segments = split_rounds(cues, 10)
        self.assertEqual([(s.start, s.stop, s.episode_id) for s in segments],
                         [(0, 18, 0), (18, 41, 1), (41, 64, 0), (64, 84, 2)])
        analysis = Analysis(10, segments, bytearray(84), bytearray(84))
        analysis.moving[33] = 1
        self.assertEqual(analysis.idle(), [(1, 18, 33), (2, 64, 84)])
        self.assertEqual(analysis.idle(False), [(1, 18, 41), (2, 64, 84)])
        self.assertEqual(split_rounds([off] * 40, 10)[0].label, "non_gameplay")

    def test_visual_cues(self):
        frame = np.full((180, 320, 3), 80, dtype=np.uint8)
        self.assertFalse(frame_cue(frame).hud)
        frame[[7, 8, 14, 15], 141:179] = 155
        frame[[7, 15], 143] = 230
        frame[81:98, 140:180] = 250
        self.assertEqual(frame_cue(frame), Cue(True, go=True))
        frame[68:74, 10:52] = [245, 175, 125]
        frame[98:104, 10:52] = [80, 110, 240]
        frame[76:82, 10:52] = 230
        self.assertTrue(frame_cue(frame).result)

    def test_report_and_explicit_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = generate_synthetic_session(tmp, num_frames=55)
            path = session / "actions.jsonl"
            original = path.read_bytes()
            segments = [Segment(0, 5, 0, "menu"), Segment(5, 50, 1, "HUD"),
                        Segment(50, 55, 0, "result")]
            analysis = Analysis(30, segments, bytearray(55), bytearray(55))
            report = Path(tmp) / "report.html"
            write_report(session, analysis, report)
            text = report.read_text(encoding="utf-8")
            self.assertEqual(text.count("data:image/jpeg;base64,"), 11)
            self.assertIn("1.50 秒", text)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(path.with_suffix(".jsonl.bak").exists())
            backup = apply_segments(session, segments)
            self.assertEqual(backup.read_bytes(), original)
            for i, (before, after) in enumerate(zip(iter_actions(backup), iter_actions(path), strict=True)):
                gameplay = 5 <= i < 50
                tag = int(before.quality_tag == 1) if gameplay else -1
                self.assertEqual(after, replace(before, episode_id=int(gameplay), quality_tag=tag))
            with self.assertRaises(FileExistsError):
                apply_segments(session, segments)
            self.assertEqual(backup.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
