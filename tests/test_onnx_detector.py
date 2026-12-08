"""
Tests for the onnxruntime-based detector used on serverless hosts (Vercel).
"""
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from api.onnx_detector import _letterbox, _nms, postprocess

ONNX_PATH = Path(__file__).parent.parent / "Yolo_model" / "best.onnx"


def _pred(rows, nc=38):
    """Build a raw model output (4+nc, N) from (cx, cy, w, h, cls, score) rows."""
    out = np.zeros((4 + nc, len(rows)), dtype=np.float32)
    for j, (cx, cy, w, h, c, s) in enumerate(rows):
        out[:4, j] = [cx, cy, w, h]
        out[4 + c, j] = s
    return out


class TestLetterbox:
    def test_rect_pads_only_to_stride_multiple(self):
        arr, gain, (left, top) = _letterbox(Image.new("RGB", (1280, 960)), 640, 32, rect=True)
        assert arr.shape == (480, 640, 3)      # 4:3 photo -> 640x480, like Ultralytics
        assert gain == 0.5 and (left, top) == (0, 0)

    def test_square_mode_pads_to_full_size(self):
        arr, gain, (left, top) = _letterbox(Image.new("RGB", (1280, 960)), 640, 32, rect=False)
        assert arr.shape == (640, 640, 3)
        assert top == 80 and left == 0
        assert arr[0, 0, 0] == 114             # gray padding


class TestPostprocess:
    def test_filters_by_confidence(self):
        pred = _pred([(100, 100, 50, 50, 3, 0.9), (300, 300, 50, 50, 5, 0.1)])
        boxes = postprocess(pred, 0.25, 0.45, 1.0, (0, 0), (640, 640))
        assert len(boxes) == 1
        assert int(boxes[0].cls[0]) == 3
        assert float(boxes[0].conf[0]) == pytest.approx(0.9)

    def test_nms_removes_overlapping_same_class(self):
        pred = _pred([(100, 100, 50, 50, 3, 0.9), (102, 101, 50, 50, 3, 0.8)])
        assert len(postprocess(pred, 0.25, 0.45, 1.0, (0, 0), (640, 640))) == 1

    def test_nms_is_class_aware(self):
        pred = _pred([(100, 100, 50, 50, 3, 0.9), (102, 101, 50, 50, 7, 0.8)])
        assert len(postprocess(pred, 0.25, 0.45, 1.0, (0, 0), (640, 640))) == 2

    def test_boxes_mapped_back_to_original_image(self):
        # model saw a 0.5x image with 10 px top padding
        pred = _pred([(100, 110, 40, 20, 0, 0.9)])
        box = postprocess(pred, 0.25, 0.45, 0.5, (0, 10), (1280, 960))[0]
        assert box.xyxy[0].tolist() == pytest.approx([160, 180, 240, 220])

    def test_no_detections(self):
        assert postprocess(_pred([(1, 1, 1, 1, 0, 0.01)]), 0.25, 0.45, 1.0, (0, 0), (10, 10)) == []

    def test_nms_order_highest_first(self):
        boxes = np.array([[0, 0, 10, 10], [100, 100, 110, 110]], dtype=np.float32)
        assert _nms(boxes, np.array([0.2, 0.9]), 0.45) == [1, 0]


@pytest.mark.skipif(not ONNX_PATH.exists(), reason="Yolo_model/best.onnx not exported")
class TestOnnxModel:
    def test_loads_and_returns_ultralytics_shaped_results(self):
        pytest.importorskip("onnxruntime")
        from api.onnx_detector import OnnxYolo
        model = OnnxYolo(ONNX_PATH)
        assert len(model.names) == 38 and model.rect
        results = model(Image.new("RGB", (400, 300), (30, 120, 40)), conf=0.01, iou=0.45)
        for box in results[0].boxes:           # same access pattern as api.routes
            assert 0 <= int(box.cls[0]) < 38
            assert 0.0 <= float(box.conf[0]) <= 1.0
            assert len(box.xyxy[0].tolist()) == 4

    def test_routes_use_onnx_when_ultralytics_missing(self):
        pytest.importorskip("onnxruntime")
        import api.routes as routes_module
        from api.onnx_detector import OnnxYolo
        original = routes_module._yolo_model
        try:
            routes_module._yolo_model = None
            with patch.dict('sys.modules', {'ultralytics': None}):
                assert isinstance(routes_module.get_yolo_model(), OnnxYolo)
        finally:
            routes_module._yolo_model = original
