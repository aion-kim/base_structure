import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inferencer


class _FakeInput:
    def __init__(self, name="images", shape=(1, 3, 640, 640)):
        self.name = name
        self.shape = list(shape)


class _FakeMeta:
    def __init__(self):
        self.custom_metadata_map = {"names": "{0: 'PET', 1: 'PE'}"}


class _FakeSession:
    def __init__(self, active_providers):
        self._active = active_providers
        self.run_count = 0

    def get_providers(self):
        return list(self._active)

    def get_inputs(self):
        return [_FakeInput()]

    def get_modelmeta(self):
        return _FakeMeta()

    def run(self, _outputs, _feeds):
        self.run_count += 1
        pred = np.zeros((1, 4 + 2 + 32, 1), dtype=np.float32)
        protos = np.zeros((1, 32, 160, 160), dtype=np.float32)
        return [pred, protos]


class TestPyInferencer(unittest.TestCase):
    def test_decode_yolo11_seg_synthetic_tensor(self):
        nc = 1
        nm = 32
        pred = np.zeros((1, 4 + nc + nm, 1), dtype=np.float32)
        pred[0, 0, 0] = 320.0
        pred[0, 1, 0] = 240.0
        pred[0, 2, 0] = 120.0
        pred[0, 3, 0] = 100.0
        pred[0, 4, 0] = 0.92
        pred[0, 5, 0] = 5.0

        protos = np.zeros((1, nm, 160, 160), dtype=np.float32)
        protos[0, 0, 40:80, 60:100] = 2.0

        dets = inferencer.decode_yolo11_seg(
            [pred, protos],
            orig_w=640,
            orig_h=480,
            input_w=640,
            input_h=640,
            ratio=1.0,
            pad=(0.0, 80.0),
            conf_thres=0.25,
            iou_thres=0.45,
            class_names={0: "car"},
        )

        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual(d["class_id"], 0)
        self.assertEqual(d["class"], "car")
        self.assertAlmostEqual(d["score"], 0.92, places=3)
        self.assertEqual(len(d["bbox"]), 4)
        self.assertGreaterEqual(len(d["polygon"]), 4)

    def test_gpu_provider_selection_and_warmup(self):
        fake_sess = _FakeSession(["CUDAExecutionProvider", "CPUExecutionProvider"])
        captured = {}

        def fake_ctor(model_path, providers=None):
            captured["providers"] = providers
            return fake_sess

        with patch.object(
            inferencer.ort,
            "get_available_providers",
            return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
        ), patch.object(inferencer.ort, "InferenceSession", side_effect=fake_ctor):
            inferencer.init({
                "model_path": "dummy.onnx",
                "providers": '["CUDAExecutionProvider", "CPUExecutionProvider"]',
                "gpu_device_id": 0,
                "enable_warmup": True,
                "fallback_on_invalid_model": False,
            })

            self.assertEqual(inferencer._ACTIVE_PROVIDER, "CUDAExecutionProvider")
            self.assertEqual(
                captured["providers"],
                [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"],
            )
            self.assertEqual(fake_sess.run_count, 2)

            w, h, c = 64, 64, 3
            raw = np.zeros((h, w, c), dtype=np.uint8).tobytes()
            out_meta, out_bytes = inferencer.process(
                1, 1000, "image_rgb", {"filename": "a.png", "width": w, "height": h, "channels": c}, raw
            )
            self.assertEqual(out_bytes, raw)
            self.assertEqual(out_meta["active_provider"], "CUDAExecutionProvider")
            inferencer.stop()

    def test_gpu_init_failure_falls_back_to_cpu_without_crash(self):
        cpu_sess = _FakeSession(["CPUExecutionProvider"])
        calls = []

        def flaky_ctor(model_path, providers=None):
            calls.append(providers)
            if len(calls) == 1:
                raise RuntimeError("Simulated CUDA driver init failure")
            return cpu_sess

        with patch.object(
            inferencer.ort,
            "get_available_providers",
            return_value=["CUDAExecutionProvider", "CPUExecutionProvider"],
        ), patch.object(inferencer.ort, "InferenceSession", side_effect=flaky_ctor):
            inferencer.init({
                "model_path": "dummy.onnx",
                "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
                "gpu_device_id": 0,
                "enable_warmup": True,
                "fallback_on_invalid_model": False,
            })

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[1], ["CPUExecutionProvider"])
            self.assertEqual(inferencer._ACTIVE_PROVIDER, "CPUExecutionProvider")
            self.assertEqual(cpu_sess.run_count, 2)
            inferencer.stop()

    def test_process_preserves_raw_bytes_and_adds_detections(self):
        inferencer.init({
            "model_path": "models/non_existent_test.onnx",
            "fallback_on_invalid_model": True,
        })

        w, h, c = 160, 120, 3
        img = np.full((h, w, c), 26, dtype=np.uint8)
        img[30:80, 40:100, :] = (220, 180, 40)
        raw = img.tobytes()

        meta = {"filename": "test.png", "width": w, "height": h, "channels": c}
        out_meta, out_bytes = inferencer.process(1, 1000, "image_rgb", meta, raw)

        self.assertEqual(out_bytes, raw)
        self.assertIn("active_provider", out_meta)
        self.assertIn("detections", out_meta)
        self.assertGreaterEqual(len(out_meta["detections"]), 1)
        det = out_meta["detections"][0]
        self.assertEqual(det["bbox"], [40, 30, 60, 50])
        inferencer.stop()


if __name__ == "__main__":
    unittest.main()
